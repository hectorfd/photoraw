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
