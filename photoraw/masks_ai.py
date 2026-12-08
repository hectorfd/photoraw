"""Mascaras IA: segmentacion de sujeto (ONNX + CUDA).

Detecta a las personas y al objeto principal de la foto y devuelve un mapa
de peso 0..1. El "fondo" es simplemente el mapa invertido.

Son DOS modelos que se suman (2026-11-15):
  - IS-Net (uso general, mira la foto a 1024 px): recorta fino, con bordes
    limpios, cualquier sujeto -- personas, animales, objetos.
  - U2-Net entrenado solo con personas: no se deja a nadie fuera aunque
    vaya de oscuro sobre fondo oscuro.
Cada uno falla donde el otro acierta (medido en IMG_4598, cuatro mujeres:
IS-Net dejaba un manton como fondo, el de personas una falda), y juntos
salen las cuatro enteras.

Antes era un solo U2-Net generico a 320 px y ademas miraba el RAW SIN
REVELAR (oscuro, mediana 0,07): en esa misma foto daba por fondo a una de
las cuatro entera y las faldas oscuras de las otras. Ahora la foto se
aclara antes de enseñarsela a los modelos.
"""
import urllib.request

import cv2
import numpy as np

from photoraw.ai import MODEL_DIR, _make_options, _providers, _setup_dll_paths

_REPO = "https://github.com/danielgatis/rembg/releases/download/v0.0.0/"
ISNET_MODEL = MODEL_DIR / "isnet-general-use.onnx"
ISNET_URL = _REPO + "isnet-general-use.onnx"
HUMAN_MODEL = MODEL_DIR / "u2net_human_seg.onnx"
HUMAN_URL = _REPO + "u2net_human_seg.onnx"
# el de antes: si es lo unico que hay, se sigue usando (peor, pero funciona)
U2NET_MODEL = MODEL_DIR / "u2net.onnx"
U2NET_URL = _REPO + "u2net.onnx"

# sesiones por archivo; `ai.release_all_sessions` lo pone a None para soltar
_session = None

_IMAGENET = ([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])


def _ok(path):
    return path.exists() and path.stat().st_size > 10_000_000


def best_available():
    """Estan los dos modelos buenos."""
    return _ok(ISNET_MODEL) and _ok(HUMAN_MODEL)


def model_available():
    return best_available() or _ok(U2NET_MODEL)


def download_model(progress_cb=None):
    """Baja lo que falte de la pareja IS-Net + personas (~340 MB en total)."""
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    faltan = [(p, u) for p, u in ((ISNET_MODEL, ISNET_URL),
                                  (HUMAN_MODEL, HUMAN_URL)) if not _ok(p)]
    for i, (path, url) in enumerate(faltan):
        tmp = path.with_suffix(".onnx.tmp")

        def hook(blocks, block_size, total, i=i):
            if progress_cb and total > 0:
                parte = min(blocks * block_size / total, 1.0)
                progress_cb((i + parte) / len(faltan))

        urllib.request.urlretrieve(url, tmp, hook)
        tmp.replace(path)


def _get_session(path):
    global _session
    if _session is None:
        _session = {}
    ses = _session.get(path.name)
    if ses is None:
        import onnxruntime as ort
        _setup_dll_paths()
        if hasattr(ort, "preload_dlls"):
            try:
                ort.preload_dlls()
            except Exception:
                pass
        ses = ort.InferenceSession(
            str(path), sess_options=_make_options(), providers=_providers())
        # se guarda en el diccionario vigente: si entre tanto alguien solto
        # las sesiones, esta se usa una vez y no queda residente
        if _session is not None:
            _session[path.name] = ses
    return ses


def _run(path, img, lado, mean, std):
    """Pasa la foto por un modelo y devuelve su mapa 0..1 al tamano de ella."""
    ses = _get_session(path)
    h, w = img.shape[:2]
    x = cv2.resize(img, (lado, lado), interpolation=cv2.INTER_AREA)
    x = (x - np.array(mean, np.float32)) / np.array(std, np.float32)
    x = np.ascontiguousarray(x.transpose(2, 0, 1)[None], np.float32)
    out = ses.run(None, {ses.get_inputs()[0].name: x})[0][0, 0]
    out = (out - out.min()) / max(float(out.max() - out.min()), 1e-6)
    return cv2.resize(out.astype(np.float32), (w, h),
                      interpolation=cv2.INTER_LINEAR)


def _para_ver(img):
    """La foto como la veria una persona. A los modelos se les enseno con
    fotos normales; un RAW recien abierto es oscuro y plano y ahi no
    distinguen la ropa oscura del fondo. Si la foto es oscura se le pone la
    curva del perfil Estandar (la misma que usa el revelado)."""
    img = np.clip(img, 0.0, 1.0).astype(np.float32)
    lum = img[::8, ::8] @ np.array([0.2126, 0.7152, 0.0722], np.float32)
    if float(np.median(lum)) < 0.30:
        from photoraw import engine
        lut = engine.pchip_lut(engine.PROFILE_BASE_CURVE,
                               engine.LUT_N).astype(np.float32)
        img = lut[engine._lut_index(img)]
    return img


def subject_mask(img):
    """img: float32 RGB 0..1. Devuelve mapa float32 h x w en 0..1
    (1 = sujeto, 0 = fondo)."""
    h, w = img.shape[:2]
    vista = _para_ver(img)
    if best_available():
        m = _run(ISNET_MODEL, vista, 1024, [0.5] * 3, [1.0] * 3)
        np.maximum(m, _run(HUMAN_MODEL, vista, 320, *_IMAGENET), out=m)
    else:
        m = _run(U2NET_MODEL, vista, 320, *_IMAGENET)
    # los modelos dudan poco: lo que marcan a medias (30-70 %) casi siempre
    # es sujeto visto de refilon. Se decide, y el borde queda fino y suave
    m = np.clip((m - 0.25) / 0.5, 0.0, 1.0)
    m = cv2.GaussianBlur(m, (0, 0), max(max(h, w) / 1400.0, 0.8))
    return np.clip(m, 0.0, 1.0)


# --- Cielo -------------------------------------------------------------------
# Modelo U2-Net entrenado solo para cielo (el que usa VGGT: SkySeg). Mira la
# foto a 320 px, asi que el borde sale grueso; se afina despues con la foto
# a tamano real (`sky_mask`).
SKY_MODEL = MODEL_DIR / "skyseg.onnx"
SKY_URL = "https://huggingface.co/JianyuanWang/skyseg/resolve/main/skyseg.onnx"


def sky_available():
    return _ok(SKY_MODEL)


def download_sky(progress_cb=None):
    """Baja el modelo de cielo (~170 MB) si falta."""
    if sky_available():
        return
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    tmp = SKY_MODEL.with_suffix(".onnx.tmp")

    def hook(blocks, block_size, total):
        if progress_cb and total > 0:
            progress_cb(min(blocks * block_size / total, 1.0))

    urllib.request.urlretrieve(SKY_URL, tmp, hook)
    tmp.replace(SKY_MODEL)


def _guided_gray(guia, mapa, r, eps):
    """Filtro guiado clasico (guia en gris): el mapa toma los bordes de la
    foto. `r` en pixeles."""
    k = (2 * int(r) + 1,) * 2
    media = lambda x: cv2.boxFilter(x, -1, k)  # noqa: E731
    mi, mp = media(guia), media(mapa)
    var = media(guia * guia) - mi * mi
    cov = media(guia * mapa) - mi * mp
    a = cov / (var + eps)
    b = mp - a * mi
    return media(a) * guia + media(b)


def sky_mask(img):
    """img: float32 RGB 0..1. Mapa float32 h x w en 0..1 (1 = cielo).

    El modelo da la zona; el detalle (ramas, cables, el borde de un tejado)
    lo pone la propia foto: en la franja dudosa se decide por parecido con
    el color del cielo de alrededor, y el filtro guiado pega el borde a los
    contornos reales."""
    h, w = img.shape[:2]
    vista = _para_ver(img)
    # se trabaja a <= 1600 px y se sube al final: el borde ya lo da la foto
    f = min(1.0, 1600.0 / max(h, w))
    peq = (cv2.resize(vista, (max(int(w * f), 1), max(int(h * f), 1)),
                      interpolation=cv2.INTER_AREA) if f < 1 else vista)
    ph, pw = peq.shape[:2]
    m = _run(SKY_MODEL, peq, 320, *_IMAGENET)
    if float(m.max()) < 0.5 or float((m > 0.5).mean()) < 0.002:
        return np.zeros((h, w), np.float32)     # no hay cielo

    # color del cielo "de alrededor": media de lo seguro, difuminada lejos
    seguro = (m > 0.85).astype(np.float32)
    sigma = max(ph, pw) * 0.05
    peso = cv2.GaussianBlur(seguro, (0, 0), sigma) + 1e-4
    color = cv2.GaussianBlur(peq * seguro[..., None], (0, 0), sigma) / peso[..., None]
    # dist. a ese color (el cielo es liso: lo que se aleja no es cielo)
    d = np.sqrt(((peq - color) ** 2).sum(-1))
    # un cielo con nubes tiene varios colores (azul, blanco, gris): ademas
    # del de alrededor se mira el mas parecido de una paleta del cielo seguro
    muestras = peq[seguro > 0]
    if len(muestras) >= 50:
        paso = max(1, len(muestras) // 20000)
        muestras = np.ascontiguousarray(muestras[::paso], np.float32)
        k = min(6, len(muestras))
        _c, _l, paleta = cv2.kmeans(
            muestras, k, None,
            (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1e-3),
            2, cv2.KMEANS_PP_CENTERS)
        for c in paleta:
            np.minimum(d, np.sqrt(((peq - c) ** 2).sum(-1)), out=d)
    pinta = np.clip(1.0 - (d - 0.06) / 0.12, 0.0, 1.0)
    # franja dudosa = cerca del borde del modelo; dentro y fuera manda el
    # modelo, en la franja manda el color (dentro de lo que el modelo
    # considera posible)
    duda = np.clip(1.0 - np.abs(m - 0.5) * 2.0, 0.0, 1.0)
    duda = cv2.dilate(duda, np.ones((5, 5), np.uint8),
                      iterations=max(1, int(max(ph, pw) / 160)))
    zona = cv2.dilate((m > 0.2).astype(np.float32), np.ones((3, 3), np.uint8),
                      iterations=max(1, int(max(ph, pw) / 300)))
    s = m * (1.0 - duda) + pinta * zona * duda
    gris = peq @ np.array([0.299, 0.587, 0.114], np.float32)
    s = _guided_gray(gris, s.astype(np.float32), max(2, max(ph, pw) // 500), 1e-4)
    s = np.clip((s - 0.15) / 0.7, 0.0, 1.0).astype(np.float32)
    if f < 1:
        s = cv2.resize(s, (w, h), interpolation=cv2.INTER_LINEAR)
    return s


# ---- Rango de profundidad -------------------------------------------------
# Depth Anything V2 (version pequena, licencia Apache 2.0): estima a que
# distancia esta cada punto de la foto a partir de UNA sola imagen. No da
# metros, da un orden (esto esta mas cerca que aquello), que es justo lo que
# hace falta para elegir "lo cercano" o "lo lejano" como Lightroom.
DEPTH_MODEL = MODEL_DIR / "depth-anything-v2-small.onnx"
DEPTH_URL = ("https://huggingface.co/onnx-community/depth-anything-v2-small"
             "/resolve/main/onnx/model.onnx")


def depth_available():
    return _ok(DEPTH_MODEL)


def download_depth(progress_cb=None):
    """Baja el modelo de profundidad (~100 MB) si falta."""
    if depth_available():
        return
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    tmp = DEPTH_MODEL.with_suffix(".onnx.tmp")

    def hook(blocks, block_size, total):
        if progress_cb and total > 0:
            progress_cb(min(blocks * block_size / total, 1.0))

    urllib.request.urlretrieve(DEPTH_URL, tmp, hook)
    tmp.replace(DEPTH_MODEL)


def depth_map(img):
    """img: float32 RGB 0..1. Mapa float32 h x w en 0..1: 0 = lo mas
    cercano, 1 = lo mas lejano (el cielo, el horizonte).

    El modelo mira la foto a ~518 px (su tamano de trabajo); el mapa sale
    suave y se le pegan los bordes de la foto con el filtro guiado, para
    que la separacion entre una casa y el monte de detras no sea un borron."""
    h, w = img.shape[:2]
    vista = _para_ver(img)
    # lado largo 518 y ambos lados multiplos de 14 (lo pide la red)
    f = 518.0 / max(h, w)
    th = max(14, int(round(h * f / 14.0)) * 14)
    tw = max(14, int(round(w * f / 14.0)) * 14)
    x = cv2.resize(vista, (tw, th), interpolation=cv2.INTER_AREA)
    x = (x - np.array(_IMAGENET[0], np.float32)) / np.array(_IMAGENET[1], np.float32)
    x = np.ascontiguousarray(x.transpose(2, 0, 1)[None], np.float32)
    ses = _get_session(DEPTH_MODEL)
    out = ses.run(None, {ses.get_inputs()[0].name: x})[0]
    inv = np.squeeze(out).astype(np.float32)   # mas alto = mas CERCA
    # a escala 0..1 sin que un punto suelto mande: percentiles
    lo, hi = np.percentile(inv, [1.0, 99.0])
    cerca = np.clip((inv - lo) / max(float(hi - lo), 1e-6), 0.0, 1.0)
    lejos = 1.0 - cerca
    # al tamano de trabajo de las mascaras (<= 1600 px) con el borde de la foto
    g = min(1.0, 1600.0 / max(h, w))
    gw, gh = max(int(w * g), 1), max(int(h * g), 1)
    guia = cv2.cvtColor(cv2.resize(vista, (gw, gh), interpolation=cv2.INTER_AREA),
                        cv2.COLOR_RGB2GRAY)
    mapa = cv2.resize(lejos, (gw, gh), interpolation=cv2.INTER_CUBIC)
    mapa = _guided_gray(guia, mapa, max(2, int(max(gw, gh) / 300)), 1e-3)
    mapa = np.clip(mapa, 0.0, 1.0)
    return cv2.resize(mapa, (w, h), interpolation=cv2.INTER_LINEAR).astype(np.float32)
