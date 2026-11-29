"""Correccion de lente: distorsion geometrica, aberracion cromatica y
vineteado, automatica a partir del EXIF de cada foto.

No hay mandos para esto (a proposito): se lee la camara y el objetivo del
EXIF, se busca su perfil en la base de datos de lensfun -viene empaquetada
con lensfunpy, sin descargas aparte- y si aparece se corrige. Sin perfil no
hay nada que hacer y la foto sale tal cual, sin avisar: es lo normal en
moviles y en muchas compactas, que no traen esos datos en el EXIF."""
import functools
from pathlib import Path

import cv2
import numpy as np

_db = None
_available = None
# (fabricante, modelo, fabricante objetivo, modelo objetivo, focal, apertura,
#  ancho, alto) -> Modifier ya inicializado, o None si no hay perfil
_mod_cache = {}


def available():
    """Si la libreria de correccion esta instalada."""
    global _available
    if _available is None:
        try:
            import lensfunpy  # noqa: F401
            _available = True
        except Exception:
            _available = False
    return _available


def _get_db():
    global _db
    if _db is None:
        import lensfunpy
        _db = lensfunpy.Database()
    return _db


def _exif_info(path):
    """(fabricante camara, modelo camara, fabricante objetivo o None, modelo
    objetivo, focal en mm, apertura) o None si falta camara, objetivo o
    focal -- sin esos tres datos no hay con que buscar un perfil."""
    try:
        from PIL import Image
        with Image.open(path) as im:
            ifd0 = im.getexif()
            exif = ifd0.get_ifd(0x8769) or {}
    except Exception:
        return None
    maker = ifd0.get(0x010F)
    model = ifd0.get(0x0110)
    lens_model = exif.get(0xA434)
    lens_maker = exif.get(0xA433)
    focal = exif.get(0x920A)
    aperture = exif.get(0x829D)
    if not maker or not model or not lens_model or not focal:
        return None
    try:
        focal = float(focal)
        aperture = float(aperture) if aperture else 0.0
    except (TypeError, ValueError):
        return None
    if focal <= 0:
        return None
    return (str(maker).strip(), str(model).strip(),
            str(lens_maker).strip() if lens_maker else None,
            str(lens_model).strip(), focal, aperture)


def _find_modifier(info, width, height):
    maker, model, lens_maker, lens_model, focal, aperture = info
    key = (maker, model, lens_maker, lens_model, focal,
           round(aperture, 1), width, height)
    if key in _mod_cache:
        return _mod_cache[key]
    import lensfunpy
    mod = None
    try:
        db = _get_db()
        cams = db.find_cameras(maker, model, loose_search=True)
        if cams:
            cam = cams[0]
            lenses = db.find_lenses(cam, lens_maker, lens_model,
                                    loose_search=True)
            if lenses:
                m = lensfunpy.Modifier(lenses[0], cam.crop_factor,
                                       width, height)
                # aperture a proposito con respaldo (f/2.8): sin ella el
                # vineteado no se puede calcular, pero la distorsion y la
                # aberracion cromatica casi no dependen del diafragma
                m.initialize(focal, aperture or 2.8, pixel_format=np.float32)
                mod = m
    except Exception:
        mod = None
    # cache pequena: cada entrada son solo parametros, no los mapas de
    # remapeo (esos se calculan al vuelo en cada `correct`)
    if len(_mod_cache) > 64:
        _mod_cache.pop(next(iter(_mod_cache)))
    _mod_cache[key] = mod
    return mod


# --- vineteado que trae el propio DNG -----------------------------------
# Los DNG de iPhone (y de muchas apps y camaras) traen dentro la correccion
# de su objetivo como «opcodes» (etiqueta OpcodeList3): instrucciones que el
# revelador debe aplicar despues de interpolar el color. Camera Raw y
# Lightroom las aplican solas; LibRaw las ignora. En los iPhone 16 de Hector
# solo viene FixVignetteRadial, y fuerte: las esquinas reciben x3,98 de luz
# (2 pasos), o sea que sin ella abrian con las esquinas apagadas.

_OPCODE_LIST3 = 0xC74E
_FIX_VIGNETTE_RADIAL = 3


def _tiff_ifds(data):
    """Recorre el TIFF: IFD0, los siguientes y los SubIFD (donde los DNG
    guardan la imagen RAW y sus opcodes). Devuelve (endian, [ifd, ...]) con
    cada ifd como {etiqueta: (tipo, cuenta, offset_o_valor)}."""
    import struct
    if data[:2] == b"II":
        e = "<"
    elif data[:2] == b"MM":
        e = ">"
    else:
        return None, []
    pendientes = [struct.unpack(e + "I", data[4:8])[0]]
    vistos, ifds = set(), []
    while pendientes and len(ifds) < 32:
        off = pendientes.pop()
        if not off or off in vistos or off + 2 > len(data):
            continue
        vistos.add(off)
        n = struct.unpack(e + "H", data[off:off + 2])[0]
        ifd = {}
        for i in range(n):
            p = off + 2 + 12 * i
            tag, typ, cnt = struct.unpack(e + "HHI", data[p:p + 8])
            ifd[tag] = (typ, cnt, data[p + 8:p + 12])
        ifds.append(ifd)
        sig = off + 2 + 12 * n
        pendientes.append(struct.unpack(e + "I", data[sig:sig + 4])[0])
        if 330 in ifd:                     # SubIFDs
            typ, cnt, raw = ifd[330]
            if cnt == 1:
                pendientes.append(struct.unpack(e + "I", raw)[0])
            else:
                p = struct.unpack(e + "I", raw)[0]
                pendientes += list(struct.unpack(e + "%dI" % cnt,
                                                 data[p:p + 4 * cnt]))
    return e, ifds


@functools.lru_cache(maxsize=64)
def _dng_vignette_cached(path, mtime):
    import struct
    try:
        data = Path(path).read_bytes()
    except OSError:
        return None
    e, ifds = _tiff_ifds(data)
    for ifd in ifds:
        if _OPCODE_LIST3 not in ifd:
            continue
        _, cnt, raw = ifd[_OPCODE_LIST3]
        off = struct.unpack(e + "I", raw)[0]
        b = data[off:off + cnt]
        # la lista de opcodes va SIEMPRE en big-endian, sea cual sea el TIFF
        n = struct.unpack(">I", b[:4])[0]
        p = 4
        for _ in range(n):
            oid, _ver, _flags, size = struct.unpack(">IIII", b[p:p + 16])
            if oid == _FIX_VIGNETTE_RADIAL and size >= 56:
                return struct.unpack(">7d", b[p + 16:p + 72])
            p += 16 + size
    return None


def dng_vignette(path):
    """(k0..k4, cx, cy) del FixVignetteRadial del DNG, o None si no lo trae."""
    if Path(path).suffix.lower() != ".dng":
        return None
    try:
        return _dng_vignette_cached(str(path), Path(path).stat().st_mtime)
    except Exception:
        return None


def _vignette_gain(params, h, w):
    """Mapa de ganancia (alto x ancho) segun la especificacion DNG:
    g = 1 + k0 r^2 + k1 r^4 + k2 r^6 + k3 r^8 + k4 r^10, con r la distancia
    al centro optico dividida por la del centro a la esquina mas lejana."""
    k0, k1, k2, k3, k4, cx, cy = params
    x0, y0 = cx * (w - 1), cy * (h - 1)
    m2 = max((x0) ** 2 + (y0) ** 2, (w - 1 - x0) ** 2 + (y0) ** 2,
             (x0) ** 2 + (h - 1 - y0) ** 2, (w - 1 - x0) ** 2 + (h - 1 - y0) ** 2)
    ys = ((np.arange(h, dtype=np.float32) - y0) ** 2 / m2)[:, None]
    xs = ((np.arange(w, dtype=np.float32) - x0) ** 2 / m2)[None, :]
    r2 = ys + xs
    g = k4 * r2 + k3
    for k in (k2, k1, k0):
        g = g * r2 + k
    g = g * r2 + 1.0
    return np.maximum(g, 0.0).astype(np.float32)


def _orient(img, flip):
    """La misma orientacion que da LibRaw a la foto (convencion dcraw)."""
    if flip & 1:
        img = img[:, ::-1]
    if flip & 2:
        img = img[::-1]
    if flip & 4:
        img = img.T
    return np.ascontiguousarray(img)


# ida y vuelta entre la curva BT.709 con que revela LibRaw y luz lineal
_L16 = np.linspace(0.0, 1.0, 65536)
_BT709_A_LINEAL16 = np.where(_L16 < 0.081, _L16 / 4.5,
                             ((_L16 + 0.099) / 1.099) ** (1 / 0.45)).astype(np.float32)
_LINEAL_A_BT709 = np.where(_L16 < 0.018, _L16 * 4.5,
                           1.099 * _L16 ** 0.45 - 0.099).astype(np.float32)


# --- Distorsion que trae el propio DNG ---------------------------------------
# Los RAW del ultra gran angular del iPhone (0,5x) llevan en su lista de
# opcodes un WarpRectilinear2 (DNG 1.6): la distorsion exacta de ESE objetivo,
# calculada por Apple. La camara principal y la frontal no lo traen: casi no
# distorsionan. (Visto el 2026-11-15 en IMG_3410 e IMG_4502.)
_WARP_RECTILINEAR = 1
_WARP_RECTILINEAR2 = 14


@functools.lru_cache(maxsize=64)
def _dng_warp_cached(path, mtime):
    import struct
    try:
        data = Path(path).read_bytes()
    except OSError:
        return None
    e, ifds = _tiff_ifds(data)
    for ifd in ifds:
        if _OPCODE_LIST3 not in ifd:
            continue
        _, cnt, raw = ifd[_OPCODE_LIST3]
        off = struct.unpack(e + "I", raw)[0]
        b = data[off:off + cnt]
        n = struct.unpack(">I", b[:4])[0]
        p = 4
        for _ in range(n):
            oid, _ver, _flags, size = struct.unpack(">IIII", b[p:p + 16])
            d = b[p + 16:p + 16 + size]
            if oid in (_WARP_RECTILINEAR, _WARP_RECTILINEAR2) and size >= 8:
                planos = struct.unpack(">I", d[:4])[0]
                if oid == _WARP_RECTILINEAR:
                    # por plano: kr0..kr3 (potencias pares de r) + kt0, kt1
                    por = 6
                    if size < 4 + planos * por * 8 + 16:
                        return None
                    v = struct.unpack(">%dd" % (planos * por + 2),
                                      d[4:4 + (planos * por + 2) * 8])
                    radial = []
                    for i in range(planos):
                        k = v[i * por:i * por + 4]
                        c = [0.0] * 15
                        c[0], c[2], c[4], c[6] = k
                        radial.append(tuple(c))
                    return {"radial": radial, "cx": v[-2], "cy": v[-1],
                            "reciproco": False, "rmin": 0.0, "rmax": 1.0}
                # WarpRectilinear2, por plano: kr0..kr14 (potencias de r),
                # kt0, kt1, radio minimo y maximo validos; luego el centro
                # y un entero: 1 = la proporcion va invertida (1 / polinomio)
                por = 19
                if size < 4 + planos * por * 8 + 16 + 4:
                    return None
                v = struct.unpack(">%dd" % (planos * por + 2),
                                  d[4:4 + (planos * por + 2) * 8])
                rec = struct.unpack(
                    ">I", d[4 + (planos * por + 2) * 8:][:4])[0]
                return {"radial": [tuple(v[i * por:i * por + 15])
                                   for i in range(planos)],
                        "cx": v[-2], "cy": v[-1], "reciproco": bool(rec),
                        "rmin": v[17], "rmax": v[18]}
            p += 16 + size
    return None


def dng_warp(path):
    """Datos de distorsion del DNG (ver `_dng_warp_cached`) o None."""
    if Path(path).suffix.lower() != ".dng":
        return None
    try:
        return _dng_warp_cached(str(path), Path(path).stat().st_mtime)
    except Exception:
        return None


def apply_dng_warp(rgb, path, flip=0):
    """Endereza la foto con la distorsion que trae el DNG. Sin datos en el
    archivo devuelve `rgb` tal cual.

    Segun la especificacion DNG: cada pixel del resultado sale del punto
    centro + (pixel - centro) * f(r), con r = distancia al centro medida en
    «esquinas» (1 = la esquina mas lejana) y f el polinomio del archivo."""
    import cv2
    w_ = dng_warp(path)
    if w_ is None:
        return rgb
    h, w = rgb.shape[:2]
    # el centro viene en la orientacion del sensor; la foto llega ya girada
    cxn, cyn = w_["cx"], w_["cy"]
    if flip & 4:
        cxn, cyn = cyn, cxn
    if flip & 1:
        cxn = 1.0 - cxn
    if flip & 2:
        cyn = 1.0 - cyn
    cx, cy = cxn * (w - 1), cyn * (h - 1)
    rmax = max(np.hypot(cx, cy), np.hypot(w - 1 - cx, cy),
               np.hypot(cx, h - 1 - cy), np.hypot(w - 1 - cx, h - 1 - cy))
    dx = (np.arange(w, dtype=np.float32) - cx) / rmax
    dy = (np.arange(h, dtype=np.float32) - cy) / rmax
    r = np.sqrt(dy[:, None] ** 2 + dx[None, :] ** 2)
    np.clip(r, w_["rmin"], w_["rmax"], out=r)
    planos = w_["radial"]
    capas = []
    for c in range(3):
        k = planos[c if len(planos) >= 3 else 0]
        f = np.zeros_like(r)
        for coef in reversed(k):            # Horner: k0 + k1 r + k2 r^2 ...
            f *= r
            f += coef
        if w_["reciproco"]:
            f = 1.0 / np.maximum(f, 1e-3)
        mx = (f * dx[None, :] * rmax + cx).astype(np.float32)
        my = (f * dy[:, None] * rmax + cy).astype(np.float32)
        if len(planos) < 3:
            # un solo plano: los tres colores se mueven igual, de una vez
            return cv2.remap(rgb, mx, my, cv2.INTER_CUBIC,
                             borderMode=cv2.BORDER_REPLICATE)
        capas.append(cv2.remap(np.ascontiguousarray(rgb[..., c]), mx, my,
                               cv2.INTER_CUBIC,
                               borderMode=cv2.BORDER_REPLICATE))
    return np.dstack(capas)


def apply_dng_vignette(rgb, path, flip=0, linear=False):
    """Aplica el vineteado del DNG a la foto que salio de LibRaw (uint8 o
    uint16 con la curva BT.709, o float32 0..1 lineal si `linear`). `flip`:
    `raw.sizes.flip`, porque los coeficientes vienen en la orientacion del
    sensor. Sin vineteado en el archivo devuelve `rgb` tal cual."""
    params = dng_vignette(path)
    if params is None:
        return rgb
    h, w = rgb.shape[:2]
    if flip & 4:
        h, w = w, h
    gain = _orient(_vignette_gain(params, h, w), flip)
    if gain.shape != rgb.shape[:2]:
        return rgb
    gain = gain[..., None]
    top = {np.dtype(np.uint16): 65535.0, np.dtype(np.uint8): 255.0}.get(rgb.dtype, 1.0)
    if linear:
        lin = rgb.astype(np.float32) / top
    elif rgb.dtype == np.uint16:
        lin = _BT709_A_LINEAL16[rgb]
    else:
        x = np.clip(rgb.astype(np.float32) / top, 0.0, 1.0)
        lin = _BT709_A_LINEAL16[(x * 65535 + 0.5).astype(np.uint16)]
    lin *= gain
    if linear and rgb.dtype == np.float32:
        # luz lineal en float: lo que pasa de blanco se conserva (el loader
        # lo guarda con hombro, ver `luz`); solo se quita lo negativo
        np.maximum(lin, 0.0, out=lin)
        return lin
    np.clip(lin, 0.0, 1.0, out=lin)
    out = lin if linear else _LINEAL_A_BT709[(lin * 65535 + 0.5).astype(np.uint32)]
    if rgb.dtype == np.uint16:
        return (out * 65535 + 0.5).astype(np.uint16)
    if rgb.dtype == np.uint8:
        return (out * 255 + 0.5).astype(np.uint8)
    return out


def correct(rgb, path, flip=0, linear=False):
    """Corrige distorsion, aberracion cromatica y vineteado sobre `rgb`
    (mismo array que devuelve el resto de `loader`: uint8, uint16 o
    float32). Primero el vineteado que traiga el propio DNG; luego, si la
    camara y el objetivo estan en lensfun, su perfil. Si algo falla devuelve
    `rgb` sin tocar -- nunca por esto se debe quedar una foto sin poder
    abrirse."""
    # en el orden en que los lista el DNG: primero enderezar, luego la luz
    try:
        rgb = apply_dng_warp(rgb, path, flip)
    except Exception:
        pass
    try:
        rgb = apply_dng_vignette(rgb, path, flip, linear)
    except Exception:
        pass
    if not available():
        return rgb
    try:
        info = _exif_info(path)
        if info is None:
            return rgb
        h, w = rgb.shape[:2]
        mod = _find_modifier(info, w, h)
        if mod is None:
            return rgb

        top = (65535.0 if rgb.dtype == np.uint16 else
              255.0 if rgb.dtype == np.uint8 else None)
        img = rgb.astype(np.float32) / top if top else np.array(rgb, np.float32)

        # el vineteado se calcula sobre la geometria ORIGINAL (la caida de
        # luz hacia las esquinas sigue el objetivo tal y como disparo, no
        # la foto ya enderezada); por eso va antes del remapeo
        mod.apply_color_modification(img)

        # distorsion + aberracion cromatica en un solo mapa por canal: cada
        # canal se desplaza un pelo distinto (eso es la aberracion) ademas
        # de corregir el barril/cojin del objetivo
        coords = mod.apply_subpixel_geometry_distortion()
        if coords is not None:
            out = np.empty_like(img)
            for c in range(3):
                out[..., c] = cv2.remap(
                    img[..., c], coords[..., c, :], None,
                    cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_REFLECT101)
            img = out
        else:
            coords = mod.apply_geometry_distortion()
            if coords is not None:
                img = cv2.remap(img, coords, None, cv2.INTER_LANCZOS4,
                                borderMode=cv2.BORDER_REFLECT101)

        img = np.clip(img, 0.0, 1.0)
        if top:
            img = (img * top + 0.5).astype(rgb.dtype)
        return np.ascontiguousarray(img)
    except Exception:
        return rgb
