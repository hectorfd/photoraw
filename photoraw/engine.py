"""Motor de procesamiento de imagen: aplica los ajustes sobre un array RGB."""
import colorsys
import copy
import functools
import math
import os
import threading
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import cv2

# --- Reparto del trabajo entre nucleos -------------------------------------
# Casi todas las cuentas del revelado son «pixel a pixel»: lo que le pasa a
# una fila de la foto no depende de las demas. numpy las hace en UN solo
# nucleo; aqui la foto se parte en franjas horizontales y cada una se
# calcula en un nucleo distinto (numpy suelta el candado de Python mientras
# hace cuentas, asi que los hilos trabajan de verdad a la vez).
# Medido el 2026-11-15 con los ajustes reales de IMG_4595: el revelado de la
# vista previa tardaba 3,7 s, casi todo en estas funciones.
FRANJAS = max(2, min(8, (os.cpu_count() or 4) // 2))
_franjas_pool = None
_en_franja = threading.local()


def _por_franjas(fn):
    """Decorador para funciones `fn(img, ...)` que trabajan fila a fila:
    las ejecuta por franjas en varios hilos. Los argumentos que sean mapas
    del mismo alto que la foto se parten igual; el resto pasa tal cual.
    Si la funcion modifica `img` en el sitio, devuelve `img`; si devuelve
    un array nuevo, junta los trozos."""
    @functools.wraps(fn)
    def envuelta(img, *args, **kw):
        global _franjas_pool
        if (not isinstance(img, np.ndarray) or img.ndim < 2
                or img.shape[0] * img.shape[1] < 400_000
                or getattr(_en_franja, "si", False)):
            return fn(img, *args, **kw)     # pequena, o ya dentro de un hilo
        h = img.shape[0]
        cortes = np.linspace(0, h, FRANJAS + 1).astype(int)

        def trozo(i):
            _en_franja.si = True
            try:
                a, b = int(cortes[i]), int(cortes[i + 1])
                parte = [x[a:b] if (isinstance(x, np.ndarray) and x.ndim >= 2
                                    and x.shape[0] == h) else x for x in args]
                return fn(img[a:b], *parte, **kw)
            finally:
                _en_franja.si = False

        if _franjas_pool is None:
            _franjas_pool = ThreadPoolExecutor(FRANJAS,
                                               thread_name_prefix="franja")
        try:
            res = list(_franjas_pool.map(trozo, range(FRANJAS)))
        except RuntimeError:
            # el programa se esta cerrando y el grupo de hilos ya no admite
            # trabajo: este ultimo revelado se termina en un solo nucleo
            return fn(img, *args, **kw)
        if not isinstance(res[0], np.ndarray) or res[0].ndim == 0:
            return res[0]                   # un numero: igual en todas
        if np.shares_memory(res[0], img):
            return img                      # trabajo en el sitio
        return np.concatenate(res, axis=0)
    return envuelta


@_por_franjas
def _leer_lut(img, lut):
    """`lut[indice de img]`: pasa la foto por una tabla, por franjas."""
    return lut[_lut_index(img)]


def auto_levels(img, shadow_clip=0.5, highlight_clip=0.5):
    """Auto-niveles profesional basado en histograma.
    
    Analiza la distribucion tonal y ajusta automaticamente los puntos
    de negro y blanco para maximizar el rango dinamico.
    
    Args:
        img: float32 RGB 0..1
        shadow_clip: porcentaje de sombras a recortar (0.5 = 0.5% mas oscuro -> negro)
        highlight_clip: porcentaje de altas luces a recortar (0.5 = 0.5% mas claro -> blanco)
    
    Returns:
        float32 RGB 0..1 con rango optimizado
    """
    flat = img.reshape(-1, 3).mean(axis=1)  # luminancia promedio
    
    # Calcular puntos de corte basados en percentiles
    black_point = np.percentile(flat, shadow_clip) 
    white_point = np.percentile(flat, 100.0 - highlight_clip)
    
    # Seguridad: evitar division por cero
    if white_point - black_point < 0.05:
        return img
    
    # Estirar al rango completo
    img = (img - black_point) / (white_point - black_point)
    return np.clip(img, 0.0, 1.0)


def _luminance(img):
    """Luminancia BT.709."""
    return (img * np.array([0.2126, 0.7152, 0.0722], np.float32)).sum(axis=-1)


def auto_exposure(img, target=0.42):
    """Calcula el EV para que la mediana de luminancia llegue a `target`.

    `img` ya viene con la curva de gama aplicada (igual que se ve en
    pantalla), asi que el objetivo tiene que estar en ese mismo espacio:
    0.42 es el equivalente perceptual al 18% gris fotografico, NO 0.18
    directo (eso asumiria luz lineal y da resultados oscuros/erroneos).
    Usa la mediana en vez de la media geometrica: no se deja enganar por
    fotos con mucho cielo o mucha sombra en el encuadre.

    Returns:
        float EV optimo, rango -3.0 .. +3.0
    """
    lum = _luminance(img)
    med = float(np.median(lum))
    if med <= 1e-6:
        return 0.0
    ev = float(np.clip(np.log2(target / med), -3.0, 3.0))
    return round(ev, 2)


def smart_exposure(img, ev):
    """Exposicion inteligente: protege highlights al subir, sombras al bajar.
    
    Rapido: calcula luminancia a 1/8 res, genera mapa de factor, lo aplica.
    
    Args:
        img: float32 RGB 0..1
        ev: valor EV (-3.0 .. +3.0)
    
    Returns:
        float32 RGB 0..1
    """
    if ev == 0.0:
        return img
    
    h, w = img.shape[:2]
    sf = 2.0 ** ev
    sw, sh = max(w // 8, 1), max(h // 8, 1)
    
    # Luminancia a baja res (muy rapido)
    small = cv2.resize(img, (sw, sh), interpolation=cv2.INTER_AREA)
    lum = small[..., 0] * 0.2126 + small[..., 1] * 0.7152 + small[..., 2] * 0.0722
    
    # Mapa de factor: 0.4 (protege) a 1.0 (ajusta completo)
    if ev > 0:
        mask = np.clip(1.0 - lum * 1.667, 0.0, 1.0)  # 1/0.6 = 1.667
    else:
        mask = np.clip(lum * 2.5, 0.0, 1.0)  # 1/0.4 = 2.5
    mask *= mask
    factor_small = (0.4 + 0.6 * mask).astype(np.float32)
    
    # Escalar factor y aplicar
    factor = cv2.resize(factor_small, (w, h), interpolation=cv2.INTER_LINEAR)
    return np.clip(img * (1.0 + (sf - 1.0) * factor)[..., None], 0.0, 1.0)


AUTO_TARGET = 0.42

# Cuantiles con que se compara el RAW con la vista previa de la camara
CAMERA_QS = np.linspace(0.005, 0.995, 41)
# Pendiente maxima de la curva de camara: mas que esto, en las sombras mas
# hondas, solo sacaria ruido a la luz
CAMERA_MAX_SLOPE = 8.0


def camera_base_lut(base, camera):
    """Curva base para que el RAW abra con el reparto de tonos con que lo
    revelo la camara (`camera` = `loader.camera_tones`).

    Se empareja cuantil a cuantil el brillo del RAW con el de la vista previa
    incrustada: el tono que en el RAW deja por debajo al 30 % de la foto va
    al tono que deja por debajo al 30 % en la vista previa. Eso reproduce el
    brillo y el contraste de la camara foto a foto (la noche sigue siendo
    noche, la toma quemada sale quemada), cosa que ninguna curva fija
    conseguia: el iPhone aclara cada foto distinto. Se mide sobre la foto
    ENTERA y sin recortar, para que recortar no cambie los tonos."""
    small = np.ascontiguousarray(base[::8, ::8])
    lum = _luminance(small)
    a = np.quantile(lum, CAMERA_QS).astype(np.float64)
    b = np.asarray(camera, np.float64)
    # puntos de control estrictamente crecientes, anclados en 0 y 1
    xs, ys = [0.0], [0.0]
    for x, y in zip(a, b):
        if x > xs[-1] + 0.004:
            xs.append(x)
            ys.append(max(y, ys[-1]))
    if xs[-1] < 0.999:
        xs.append(1.0)
        ys.append(max(1.0, ys[-1]))
    xs, ys = np.array(xs), np.array(ys)
    # sin escalones: se limita la pendiente de cada tramo
    for i in range(1, len(xs)):
        ys[i] = min(ys[i], ys[i - 1] + (xs[i] - xs[i - 1]) * CAMERA_MAX_SLOPE)
    ys = np.minimum(ys, 1.0)
    # se aclara un poco la nube de puntos (cuantiles vecinos meten dientes)
    keep = np.unique(np.round(np.linspace(0, len(xs) - 1, 12)).astype(int))
    return pchip_lut(np.stack([xs[keep], ys[keep]], 1).tolist(),
                     LUT_N).astype(np.float32)


def auto_tone_weight(img, target=AUTO_TARGET):
    """Cuanto hay que levantar esta foto, de 0 (nada) a 1 (todo).

    Va aparte de `auto_tone` porque la medida tiene que salir de la foto
    ENTERA: la vista de detalle revela solo el trozo que estas mirando, y si
    cada trozo se midiera a si mismo, un recorte de una pared clara y otro de
    una sombra saldrian con exposiciones distintas."""
    h, w = img.shape[:2]
    small = cv2.resize(img, (max(w // 8, 1), max(h // 8, 1)),
                       interpolation=cv2.INTER_AREA)
    med = float(np.median(_luminance(small)))
    if med >= target:
        return 0.0
    # `float(...)` a proposito: np.clip devuelve un np.float64 y multiplicar
    # la foto (float32) por un escalar float64 la asciende ENTERA a float64.
    # Asi salia de aqui, y el resto del revelado seguia en float64: el doble
    # de memoria y unas 3,5 veces mas lento por operacion, sin ninguna
    # ganancia de calidad visible (la foto acaba en 8 bits por canal)
    deficit = float(np.clip((target - med) / target, 0.0, 1.0))
    weight = deficit ** 1.5
    return weight if weight >= 0.01 else 0.0


def auto_tone(img, target=AUTO_TARGET, weight=None, log_avg=None):
    """Correccion automatica de exposicion al abrir un RAW (como hacen
    Lightroom / Windows Fotos): solo entra cuando la foto esta realmente
    oscura (contraluces, interiores), y no toca las que ya estan bien
    expuestas. Mide la mediana de luminancia (en espacio gamma, igual que
    ve el ojo) y mezcla mapeo tonal adaptativo en proporcion a cuanto le
    falta a esa mediana para llegar a `target`.

    Args:
        img: float32 RGB 0..1 (salida del revelado RAW, ya con gamma)
        target: mediana de luminancia deseada para una foto "bien expuesta"
        weight: fuerza ya medida sobre la foto entera (vista de detalle);
                si no se pasa, se mide aqui sobre `img`
    Returns:
        float32 RGB 0..1
    """
    if weight is None:
        weight = auto_tone_weight(img, target)
    if weight <= 0.0:
        return img
    mapped = tone_mapping(img, key=0.35, log_avg=log_avg)
    mapped *= weight                    # mapped es nuestro: se puede pisar
    mapped += img * (1.0 - weight)
    return mapped


def log_avg_luminance(img):
    """Luminancia media geometrica: el brillo "de referencia" de una foto.

    Se mide sobre la foto ENTERA. La vista de detalle revela trozos sueltos y
    cada trozo tiene su propio brillo medio; si cada uno se midiera a si
    mismo, el trozo de una sombra saldria aclarado y el de una pared clara
    oscurecido, y no pegarian ni entre ellos ni con la foto."""
    lum = img * np.array([0.2126, 0.7152, 0.0722], np.float32)
    lum = lum.sum(axis=-1)
    return float(np.exp(np.log(lum + 1e-6).mean()))


def tone_mapping(img, key=0.18, saturation=1.0, log_avg=None):
    """Mapeo tonal adaptativo (Reinhard modificado).
    
    Convierte datos lineales del RAW a una imagen con apariencia natural,
    preservando contraste local mientras comprime el rango dinamico.
    
    Args:
        img: float32 RGB 0..1 (lineal del RAW)
        key: punto medio del mapeo (0.18 = 18% gris, estandar fotografico)
        saturation: control de saturacion (1.0 = normal, >1 = mas saturado)
    
    Returns:
        float32 RGB 0..1 con tonos mapeados
    """
    # Luminancia promedio geometrico (mas preciso que aritmetico). Se calcula
    # tal cual (una copia de la foto entera y luego sumar el eje del color) a
    # proposito: hacerlo con _luminance suma los tres canales en otro orden y
    # en float32 eso mueve el ultimo bit — movia 1/255 en un pixel de cada
    # 100.000, invisible pero distinto
    if log_avg is None:
        log_avg = log_avg_luminance(img)

    # Factor de escala basado en el key value
    scale = key / (log_avg + 1e-6)

    # Aplicar escala
    img_scaled = img * scale

    # Mapeo tonal: division con compresion suave
    # Formula: L_out = L_in / (1 + L_in) - comparte highlights
    den = img_scaled + 1.0
    img_mapped = np.divide(img_scaled, den, out=img_scaled)
    del den
    
    # Control de saturacion: mezclar con luminancia
    if saturation != 1.0:
        lum_new = img_mapped * np.array([0.2126, 0.7152, 0.0722], np.float32)
        lum_new = lum_new.sum(axis=-1, keepdims=True)
        img_mapped = lum_new + (img_mapped - lum_new) * saturation
    
    return np.clip(img_mapped, 0.0, 1.0, out=img_mapped)


def adaptive_contrast(img, clip_limit=2.0, grid_size=8):
    """Contraste adaptativo local (CLAHE - Contrast Limited Adaptive Histogram Equalization).
    
    Mejora el contraste local preservando el contraste global.
    Util para revelar detalle en sombras e iluminaciones sin lavar la imagen.
    
    Args:
        img: float32 RGB 0..1
        clip_limit: limite de contraste (2.0 = moderado, 4.0 = fuerte)
        grid_size: tamano de la grilla local (8 = 8x8 bloques)
    
    Returns:
        float32 RGB 0..1 con contraste mejorado
    """
    # Convertir a LAB (luminancia + crominancia)
    lab = cv2.cvtColor(np.clip(img, 0.0, 1.0).astype(np.float32), cv2.COLOR_RGB2LAB)
    
    # Aplicar CLAHE solo al canal de luminancia (L)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(grid_size, grid_size))
    lab[..., 0] = clahe.apply((lab[..., 0] * 255).astype(np.uint8)).astype(np.float32) / 255.0
    
    # Volver a RGB
    return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)


DEFAULT_CURVE = [[0.0, 0.0], [1.0, 1.0]]

DEFAULT_EDITS = {
    "exposure": 0.0,     # EV, -3.0 .. +3.0
    "contrast": 0.0,     # -100 .. 100
    "highlights": 0.0,   # -100 .. 100
    "shadows": 0.0,      # -100 .. 100
    "whites": 0.0,       # -100 .. 100
    "blacks": 0.0,       # -100 .. 100
    "temperature": 0.0,  # -100 (frio) .. 100 (calido)  (JPG y mascaras)
    # Balance de blancos real de los RAW (ver wb.py): Kelvin y matiz como en
    # Lightroom. wb_temp 0 = "como se disparo" (los dos a la vez)
    "wb_temp": 0.0,      # 2000 .. 50000 K
    "wb_tint": 0.0,      # -150 (verde) .. 150 (magenta)
    # Mapeo tonal adaptativo (Reinhard modificado)
    "tone_map": 0.0,     # 0..100 (0 = desactivado, 100 = maximo efecto)
    # Contraste adaptativo local (CLAHE)
    "adaptive_contrast": 0.0,  # 0..100 (0 = desactivado, 100 = maximo efecto)
    "depth_light": 0.0,  # -100 .. 100 Profundidad (caida de luz hacia los bordes)
    "tint": 0.0,         # -100 (verde) .. 100 (magenta)
    "saturation": 0.0,   # -100 .. 100
    "vibrance": 0.0,     # -100 .. 100
    "texture": 0.0,      # -100 .. 100
    "clarity": 0.0,      # -100 .. 100 (contraste local en medios tonos)
    "dehaze": 0.0,       # -100 .. 100 (borrar neblina)
    # Enfoque (panel Detalle)
    "sharp_amount": 0.0,   # 0 .. 300
    "sharp_radius": 1.0,   # 0.5 .. 3.0
    "sharp_detail": 25.0,  # 0 .. 100
    "sharp_masking": 0.0,  # 0 .. 100
    # Reduccion de ruido manual
    "nr_luminance": 0.0,   # 0 .. 100
    # 1 de fabrica: se probo 25 (como Lightroom) y a Hector le quitaba
    # demasiada calidad; lo sube a mano cuando la foto lo pide
    "nr_color": 1.0,       # 0 .. 100
    # Reduccion de ruido IA (intensidad de mezcla; se aplica fuera del motor)
    "ai_denoise": 0.0,     # 0 .. 100
    # Retoque de rostros IA (intensidad de mezcla; se aplica fuera del motor)
    "ai_face": 0.0,        # 0 .. 100
    # --- Efectos creativos (panel Efectos) -----------------------------
    # Todos van al final del revelado, sobre la foto ya ajustada, y en este
    # mismo orden: primero los que cambian el contraste y el color, luego los
    # que anaden luz difusa, y el grano el ultimo (como en el laboratorio)
    "dramatic_amount": 0.0,      # 0 .. 100  fuerza del look dramatico
    "dramatic_contrast": 0.0,    # 0 .. 100  contraste local extra
    "dramatic_brightness": 0.0,  # -100 .. 100
    "dramatic_saturation": 0.0,  # -100 .. 100
    "mood_preset": "none",       # clave de MOOD_RECIPES
    "mood_amount": 50.0,         # 0 .. 100  mezcla del virado de color
    "tone_hi_hue": 45.0,         # 0 .. 360  virado de las luces
    "tone_hi_sat": 0.0,          # 0 .. 100
    "tone_sh_hue": 220.0,        # 0 .. 360  virado de las sombras
    "tone_sh_sat": 0.0,          # 0 .. 100
    "tone_balance": 0.0,         # -100 (mas sombra) .. 100 (mas luz)
    "matte_amount": 0.0,         # 0 .. 100  negros levantados, look mate
    "matte_fade": 50.0,          # 0 .. 100  cuanto se levanta el negro
    "matte_contrast": 0.0,       # -100 .. 100  contraste de compensacion
    "mystical_amount": 0.0,      # 0 .. 100  luz difusa de ensueno
    "mystical_shadows": 25.0,    # 0 .. 100  cuanto entra en las sombras
    "mystical_smooth": 0.0,      # -100 .. 100  suavizado del detalle fino
    "glow_mode": "orton",        # clave de GLOW_MODES
    "glow_amount": 0.0,          # 0 .. 100
    "glow_smooth": 50.0,         # 0 .. 100  radio del difuminado
    # Luz (como el "Brillo" nuevo de Lightroom): nace de lo claro de la foto
    "light_style": "bloom",      # clave de LIGHT_STYLES
    "light_amount": 0.0,         # 0 .. 100
    "light_range": 50.0,         # 0 .. 100  cuanto de lo claro emite luz
    "light_spread": 50.0,        # 0 .. 100  hasta donde llega
    "light_warmth": 0.0,         # -100 .. 100  fria / calida
    "light_direction": 0.0,      # -90 .. 90  grados (rayos): 0 = cae vertical
    "light_smooth": 50.0,        # 0 .. 100
    # Grano de pelicula
    "grain_amount": 0.0,   # 0 .. 100
    "grain_size": 25.0,    # 0 .. 100
    "grain_rough": 50.0,   # 0 .. 100
    # Pincel corrector: trazos [[radio, [[x, y], ...]], ...] normalizados 0..1
    # (se aplican con LaMa fuera del motor; propios de cada foto, no se copian)
    "heal_strokes": [],
    # Borrado generativo: [{"map": png_base64, "seed": n}, ...] en orden
    # (se aplican con difusion fuera del motor; propios de cada foto)
    "erase_ops": [],
    # Curva de tonos parametrica
    "p_highlights": 0.0,  # iluminaciones, -100 .. 100
    "p_lights": 0.0,      # claros
    "p_darks": 0.0,       # oscuros
    "p_shadows": 0.0,     # sombras
    # Curvas de puntos (lista de [x, y] en 0..1)
    "curve_rgb": DEFAULT_CURVE,
    "curve_r": DEFAULT_CURVE,
    "curve_g": DEFAULT_CURVE,
    "curve_b": DEFAULT_CURVE,
    # Curva de luminosidad: mueve la luz sin tocar el color (ver _lum_curve)
    "curve_lum": DEFAULT_CURVE,
}

# Mezclador HSL: 8 bandas de color, cada una con matiz/saturacion/luminancia
HSL_BANDS = ["red", "orange", "yellow", "green", "aqua", "blue", "purple", "magenta"]
# Amarillo en 55 y no en 60 (2026-12-08): los amarillos de verdad (bolsas,
# carteles, flores) caen en 45-55 grados de matiz; a 60 se quedaban a medio
# camino del naranja y Amarillo -100 solo les quitaba un 40 % del color
# Azul en 218 (no 240): como en Lightroom, «Azul» es el del cielo y el de
# un plastico celeste; en 240 ese tono caia a medias en Aguamarina y bajar
# Azul a -100 lo dejaba azul (IMG_4780, 2026-12-08)
HSL_CENTERS = [0.0, 30.0, 55.0, 120.0, 180.0, 218.0, 280.0, 320.0]


def _hsl_band_weights():
    """Peso de cada banda para cada grado de matiz (361 x 8). Como en
    Lightroom, cada banda tiene un NUCLEO donde actua al 100 % y el paso a
    la vecina solo ocupa el tramo central entre las dos (del 20 al 80 %).
    Antes el reparto era lineal de centro a centro: un color a medio camino
    (un amarillo anaranjado, un rojo rosado) solo recibia la mitad de cada
    banda y ninguna lo movia del todo."""
    n = len(HSL_CENTERS)
    pesos = np.zeros((361, n), np.float32)
    for g in range(361):
        for i in range(n):
            a = HSL_CENTERS[i]
            b = HSL_CENTERS[(i + 1) % n] + (360.0 if i == n - 1 else 0.0)
            gg = g if g >= a else g + 360.0
            if a <= gg <= b:
                t = (gg - a) / (b - a)
                t = min(max((t - 0.2) / 0.6, 0.0), 1.0)
                t = t * t * (3.0 - 2.0 * t)
                pesos[g, i] += 1.0 - t
                pesos[g, (i + 1) % n] += t
                break
    return pesos


HSL_BAND_WEIGHTS = _hsl_band_weights()
DEFAULT_EDITS.update({f"hsl_{b}_{c}": 0.0 for b in HSL_BANDS for c in "hsl"})


def color_clip(rgb):
    """Que colores se estan PASANDO: zonas de color intenso donde un canal
    quedo plano en el tope (255) y el color perdio su textura — una falda
    rosa que se vuelve una mancha lisa, el terciopelo azul sin pliegues.

    Inteligente en dos sentidos, para no avisar de lo que no importa:
      - un pixel suelto en el limite es normal en un color vivo: solo
        cuenta si todo su entorno 3x3 tambien lo esta (textura perdida);
      - lo casi gris (blancos azulados, brillos) no es un problema de
        color: solo cuentan pixeles con color de verdad.
    `rgb`: uint8 RGB. Devuelve (informe, mapa): informe = {banda: (% de lo
    de ese color que se pasa, % de la foto)}; mapa = bool a ~700 px."""
    h, w = rgb.shape[:2]
    f = min(1.0, 700.0 / max(h, w))
    a = (cv2.resize(rgb, (max(int(w * f), 1), max(int(h * f), 1)),
                    interpolation=cv2.INTER_AREA) if f < 1 else rgb)
    a = np.ascontiguousarray(a[..., :3])
    mx = a.max(-1).astype(np.int16)
    mn = a.min(-1).astype(np.int16)
    color = ((mx - mn) > 0.35 * mx) & (mx > 50)
    k = np.ones((3, 3), np.uint8)
    plano = np.zeros(a.shape[:2], bool)
    for c in range(3):
        plano |= cv2.erode((a[..., c] >= 254).astype(np.uint8), k).astype(bool)
    malo = plano & color
    # banda de cada matiz por tabla (256 tonos de HSV_FULL -> banda)
    grados = np.arange(256) * 360.0 / 256.0
    d = np.abs((grados[:, None] - np.array(HSL_CENTERS) + 180.0) % 360.0 - 180.0)
    tabla = d.argmin(1).astype(np.uint8)
    banda = tabla[cv2.cvtColor(a, cv2.COLOR_RGB2HSV_FULL)[..., 0]]
    informe = {}
    total = malo.size
    for i, nombre in enumerate(HSL_BANDS):
        zona = color & (banda == i)
        n = int(zona.sum())
        if not n:
            continue
        m = int((malo & zona).sum())
        informe[nombre] = (100.0 * m / n, 100.0 * m / total)
    return informe, malo


def color_clip_warns(informe):
    """Bandas que merecen aviso: que se pase al menos un 2 % de lo que hay
    de ese color Y que sea una zona que se vea (0,1 % de la foto)."""
    return {b: v for b, v in informe.items() if v[0] >= 2.0 and v[1] >= 0.1}

# Color de punto: se muestrea un color de la foto y se ajusta solo ese color
DEFAULT_EDITS.update({
    "pc_sample": [],   # color muestreado [matiz 0..360, sat 0..1, valor 0..1]
    "pc_hue": 0.0,     # -100 .. 100 (rotacion de matiz hasta +-180 grados)
    "pc_sat": 0.0,     # -100 .. 100
    "pc_lum": 0.0,     # -100 .. 100
    "pc_range": 30.0,  # 5 .. 100 (amplitud en grados alrededor de la muestra)
})

# Perfil: interpretacion base del RAW antes de cualquier ajuste del usuario
# (como Adobe Color / Vivido / Retrato... en Lightroom)
DEFAULT_EDITS.update({"profile": "standard"})

# Curva base comun a TODOS los perfiles: es la interpretacion "Estandar",
# la que saca el RAW de su penumbra y lo deja con el brillo de una foto
# terminada. Va de lo que abre el perfil RAW a lo que ensena la camara.
# CALIBRADA CON 26 FOTOS (2026-11-15), no con una: la mediana, tono a tono,
# de lo que hace el iPhone con cada RAW de la biblioteca (interior, noche,
# sol, retrato). La anterior salia de UNA sola foto oscura (IMG_4210) y
# levantaba todo x4: un gris medio de 0,25 acababa en 0,78 y cualquier foto
# bien expuesta salia quemada. Esta lo deja en 0,48, y no toca ni el negro
# ni el blanco: lo que no esta quemado en el RAW no se quema aqui.
PROFILE_BASE_CURVE = [
    [0.0, 0.0], [0.02, 0.02], [0.06, 0.12], [0.115, 0.23], [0.2, 0.385],
    [0.3, 0.54], [0.4, 0.66], [0.5, 0.755], [0.6, 0.835], [0.75, 0.925],
    [0.9, 0.98], [1.0, 1.0]]

# Caracter de cada perfil, ENCIMA de la base (no la reemplaza): asi todos
# son variaciones del Estandar y cambiar de perfil nunca es un salto de
# brillo. Cada receta:
#   curva   contraste propio (pivota en el gris medio: no aclara ni oscurece)
#   sat     saturacion tipo vitalidad (refuerza menos lo ya saturado)
#   matices saturacion extra por color [(grado, cuanto), ...] sobre la rueda
# La base aclara canal a canal y eso apaga el color (medido: la camara trae
# x1,3 mas croma que el RAW); por eso hasta el Estandar lleva sat > 1.
PROFILE_RECIPES = {
    "standard":  (None, 1.22, None),
    # contraste marcado y color fuerte en todo
    "vivid":     ([[0.0, 0.0], [0.22, 0.17], [0.5, 0.5], [0.78, 0.84], [1.0, 1.0]],
                  1.50, None),
    # suave: sombras abiertas, luces sin dureza, y la piel (rojo-naranja)
    # se queda sin el empujon de color para que no salga anaranjada
    "portrait":  ([[0.0, 0.0], [0.22, 0.24], [0.5, 0.505], [0.78, 0.775], [1.0, 1.0]],
                  1.18, [(20.0, -0.10)]),
    # contraste medio, verdes y azules (hojas, cielo, agua) mas vivos
    "landscape": ([[0.0, 0.0], [0.22, 0.19], [0.5, 0.5], [0.78, 0.82], [1.0, 1.0]],
                  1.28, [(110.0, 0.22), (215.0, 0.25)]),
    "bw":        ([[0.0, 0.0], [0.22, 0.19], [0.5, 0.5], [0.78, 0.82], [1.0, 1.0]],
                  0.0, None),
    # "RAW autentico" (la idea del perfil Authentic de Evoto 8.1): color
    # natural, suave y armonioso. Contraste algo mas bajo que el Estandar y
    # luces que llegan al blanco en curva suave; color moderado; los
    # amarillo-verdosos (lo que deja la piel palida o verdosa) se calman y
    # la piel recibe un poco de color. El cuarto valor es calidez: tine un
    # pelin hacia el calido los medios tonos, sin tocar negros ni blancos.
    # Autentico v2 (2026-12-08): el de arriba era «natural» pero plano y
    # Hector lo veia gris, peor que Retrato. Ahora parte de lo que el mismo
    # repite en casi todas sus fotos RAW (exposicion +0,4, sombras abiertas,
    # mas golpe, color mas rico, piel clara y rosada, azules intensos) y lo
    # deja hecho al abrir, con todos los deslizadores en 0. La curva aclara
    # los medios y abre la luz; lo que no cabe en una curva (sombras por
    # zonas, relieve, color por tonos, densidad) va en `_look_autentico`.
    # (2026-12-08) la curva ya no aclara tanto: eso lo hace la exposicion
    # automatica, que respeta las luces; la curva vieja (0,75 -> 0,84)
    # empujaba ventanas y cielos contra el blanco y Luces no los recuperaba
    # saturacion de base como el Estandar (1,22): con 1,0 la curva canal a
    # canal metia verde en los rojos y la pared salia ladrillo apagado
    "authentic": ([[0.0, 0.0], [0.06, 0.075], [0.25, 0.30], [0.5, 0.55],
                   [0.75, 0.78], [1.0, 1.0]],
                  1.22, None, 0.015),
}

# Lo que hace el Autentico ademas de su curva (ver `_look_autentico`)
AUTENTICO = {
    # con la exposicion automatica (PROFILE_AUTO_EV) la foto ya llega clara:
    # las sombras se abren poco (si no, se lava y queda «sin vida», HDR) y
    # las luces se recogen mucho
    "sombras": 0.60,     # abre las sombras por zonas: caras y ropa oscura se ven
    "luces": -0.30,      # recoge las luces por zonas (techos, ventanas, pantallas)
    "neblina": 0.14,     # Borrar neblina suave: golpe y color limpio
    "relieve": 0.18,     # contraste local suave: el «golpe» sin halos
    "sat": 0.10,         # saturacion pareja
    "vib": 0.15,         # vitalidad: mas a lo apagado, cuidando la piel
    # (2026-12-08, frente a Evoto en IMG_3210) lo que da la «vida":
    "contraste": 0.15,   # S global: negros hondos, luces limpias
    "caida": 0.10,       # la luz cae hacia los bordes: profundidad
    "densidad": 0.0,     # oscurecer lo intenso apagaba los rojos (pared)
    # tonos por color, en la escala del mezclador (-100..100)
    "hsl": {"hsl_red_h": -6.0, "hsl_red_s": 25.0, "hsl_red_l": 25.0,
            "hsl_orange_h": -22.0, "hsl_orange_s": 8.0, "hsl_orange_l": -5.0,
            # marron de madera rojizo y rico, no beige amarillento (Evoto)
            "hsl_yellow_h": -8.0, "hsl_yellow_s": -6.0,
            "hsl_green_s": 6.0, "hsl_aqua_s": 14.0,
            "hsl_blue_s": 22.0, "hsl_blue_l": -8.0},
}


def _hsl_a_media(img, e, region):
    """El mezclador del perfil calculado a media resolucion y aplicado como
    DIFERENCIA a la foto entera (2026-12-08: era 1,7 s de cada revelado del
    Autentico; asi ~0,4). Sus ajustes son suaves y el propio mezclador ya
    decide sobre el color alisado, asi que el cambio no tiene detalle fino
    que perder; el detalle de la foto si se conserva entero."""
    h, w = img.shape[:2]
    # la vista 1:1 (region) revela un trozo pequeno: ahi se hace entero
    if h * w < 300_000 or region is not None:
        return _apply_hsl(img, e, region)
    small = cv2.resize(img, (w // 2, h // 2), interpolation=cv2.INTER_AREA)
    delta = _apply_hsl(small.copy(), e, region)
    delta -= small
    # se sube a tamano completo siguiendo los contornos de la foto (filtro
    # guiado): en el borde de un chaleco rojo con la pared blanca el cambio
    # corta en seco, sin dejar un filo de color
    guia = np.ascontiguousarray(_luminance(img))
    for c in range(3):
        img[..., c] += _guided(guia, np.ascontiguousarray(delta[..., c]), 4.0, 1e-4)
    np.clip(img, 0.0, 1.0, out=img)
    return img


def _look_contraste(img, c):
    """Contraste global en S sobre la luz (no por canal: no tuerce el
    color). Negros mas hondos y luces mas limpias; el gris medio queda."""
    # claridad PERCIBIDA, no la luminancia de siempre: con esa un rojo
    # intenso vale 0,2 ("casi negro") y la S lo hundia hasta granate
    # (pared roja de IMG_3210: de 175 a 151 en el rojo)
    y = np.clip(_luz_percibida(img), 0.0, 1.0).astype(np.float32)
    piv = np.float32(0.40)
    g = 1.0 + 1.6 * c
    bajo = cv2.pow(y / piv, g)
    bajo *= piv
    alto = cv2.pow((1.0 - y) / (1.0 - piv), g)
    alto = 1.0 - (1.0 - piv) * alto
    y2 = np.where(y < piv, bajo, alto).astype(np.float32)
    # lo mas hondo no se hunde del todo: el pelo negro y la ropa oscura
    # conservan textura (Evoto deja el primer plano oscuro, no negro)
    pie = np.clip(1.0 - y / 0.12, 0.0, 1.0) * 0.6
    y2 += (y - y2) * pie
    return _set_lum(img, y, y2)


def _look_caida(img, k, region=None):
    """Caida de luz natural: los bordes y sobre todo el primer plano de
    abajo bajan un poco, como cuando la luz de una sala cae sobre el centro
    de la escena. Es lo que da profundidad (Evoto, IMG_3210). Va en luz:
    multiplica, asi que lo negro sigue negro y lo blanco apenas se mueve."""
    h, w = img.shape[:2]
    if region is None:
        H, W, y0, x0 = h, w, 0, 0
    else:
        H, W, y0, x0 = region
    yy = (np.arange(h, dtype=np.float32) + y0) / max(H - 1, 1)
    xx = (np.arange(w, dtype=np.float32) + x0) / max(W - 1, 1)
    # elipse algo desplazada hacia arriba: el centro de interes suele estar
    # por encima del centro y el primer plano es lo que mas sobra
    dy = (yy - 0.55)[:, None] / 0.62
    dx = (xx - 0.5)[None, :] / 0.70
    r2 = dx * dx + dy * dy
    f = 1.0 - k * np.clip(r2 - 0.25, 0.0, None) ** 1.2
    lo, hi = sorted((1.0 - 1.5 * k, 1.0))      # k < 0: aclara los bordes
    f = np.clip(f, lo, hi).astype(np.float32)
    # las luces se protegen (una ventana en el borde no se apaga)
    y = np.clip(_luminance(img), 0.0, 1.0)
    proteger = np.clip((y - 0.70) / 0.25, 0.0, 1.0)
    f = f + (1.0 - f) * proteger
    img *= f[..., None]
    return img


def _look_autentico(img, region=None, p=None):
    """El caracter del perfil Autentico: lo que un fotografo hace casi
    siempre al abrir un RAW, ya hecho y con los deslizadores en 0.

    1. Sombras abiertas y luces recogidas POR ZONAS (no con la curva: asi
       no se lava el contraste).
    2. Relieve: un poco de claridad, el golpe que da vida sin halos.
    3. Color: vitalidad (lo apagado sube mas que lo intenso, la piel menos).
    4. Tonos por color: piel mas clara y rosada, menos naranja; azules y
       aguamarinas mas intensos, el azul un poco mas profundo.
    5. Densidad: el color muy intenso se oscurece un poco, como en la
       pelicula. Sin esto, saturar deja el color «fluorescente» y plano;
       con esto, un terciopelo azul o una falda roja tienen cuerpo. La piel
       queda fuera."""
    p = p or AUTENTICO
    img, _lev = _local_tones(img, p["sombras"], p["luces"], region)
    np.clip(img, 0.0, 1.0, out=img)
    if p.get("neblina"):
        img = _dehaze(img, p["neblina"], region, None)
    if p["relieve"]:
        lum = np.ascontiguousarray(_luminance(img))
        img = _add_lum(img, lum, _clarity_delta(lum, p["relieve"],
                                                _lado(img, region)))
    img = _saturate(img, _sat_factor(img, p["sat"], p["vib"]))
    np.clip(img, 0.0, 1.0, out=img)
    if p["hsl"]:
        e = {k: v for k, v in DEFAULT_EDITS.items()
             if k.startswith(("hsl_", "pc_"))}
        e.update(p["hsl"])
        img = _hsl_a_media(img, e, region)
    if p.get("contraste"):
        img = _look_contraste(img, p["contraste"])
    if p.get("caida"):
        img = _look_caida(img, p["caida"], region)
    if p["densidad"]:
        mx = img.max(-1)
        s = (mx - img.min(-1)) / np.maximum(mx, 1e-3)
        rr, gg, bb = img[..., 0], img[..., 1], img[..., 2]
        piel = (np.clip((rr - gg) * 6.0, 0.0, 1.0)
                * np.clip((gg - bb) * 6.0, 0.0, 1.0))
        d = p["densidad"] * s * s * (1.0 - piel)
        img *= (1.0 - d)[..., None]
    np.clip(img, 0.0, 1.0, out=img)
    return img


PROFILE_LOOKS = {"authentic": _look_autentico}

# El caracter del perfil (sobre todo su mezclador de color) cuesta ~1 s y
# solo depende de la foto que le llega: balance, exposicion y lo anterior.
# Al mover Contraste, Sombras, Saturacion... le llega la MISMA foto, asi que
# se guarda la ultima y no se rehace (IMG_3210: de 3,2 s a ~0,5 s por cambio).
_LOOK_CACHE = []
_LOOK_LOCK = threading.Lock()


def _look_con_cache(profile, img, region):
    import hashlib
    h = hashlib.blake2b(np.ascontiguousarray(img).data, digest_size=16)
    clave = (profile, h.hexdigest(), img.shape, img.dtype.str,
             None if region is None else tuple(region))
    with _LOOK_LOCK:
        for k, out in _LOOK_CACHE:
            if k == clave:
                return out.copy()
    out = PROFILE_LOOKS[profile](img, region)
    with _LOOK_LOCK:
        _LOOK_CACHE.append((clave, out.copy()))
        del _LOOK_CACHE[:-3]
    return out

# Exposicion automatica del perfil (2026-12-08, IMG_3210 frente a Evoto).
# Un interior oscuro abria oscuro y habia que pelear con Sombras, que
# levanta lo mas hondo y deja la foto lavada y sin fondo. Evoto hace lo de
# un fotografo: sube la luz de TODA la foto (los medios tonos, la cara de la
# persona) y deja que la curva recoja las luces; los negros siguen negros.
# Se mide en luz real (antes de la curva), sin contar tu Exposicion, asi
# que el deslizador sigue sumando encima. Solo aclara: lo que ya esta bien
# expuesto no se toca. (objetivo de la mediana en luz, fuerza, tope en EV)
PROFILE_AUTO_EV = {"authentic": (0.060, 0.85, 1.8)}


def auto_ev_perfil(img, profile):
    """Pasos de luz que el perfil sube a esta foto (0 si no le hace falta).
    `img`: la foto como sale del RAW, antes de exposicion y curva."""
    objetivo, fuerza, tope = PROFILE_AUTO_EV[profile]
    from photoraw import luz
    small = np.ascontiguousarray(img[::8, ::8])
    med = float(np.median(_luminance(luz.a_luz(small))))
    if med <= 1e-5:
        return 0.0
    ev = fuerza * np.log2(objetivo / med)
    return round(float(np.clip(ev, 0.0, tope)), 3)

# El perfil "RAW" no tiene receta a proposito: es la AUSENCIA de todas. Con
# el puesto, el revelado se salta la interpretacion base del archivo -- ni
# arreglo automatico de exposicion ni curva base -- y te ensena lo que hay
# en el archivo, sin lectura previa de nadie. Es el punto de partida honesto
# para revelar desde cero (ver apply_edits).
RAW_PROFILE = "raw"
# El viejo "Plano" ocupaba esta misma casilla en el menu
PROFILE_ALIASES = {"flat": RAW_PROFILE}

# Correccion de lente a mano (ver `_lens_manual`)
LENS_KEYS = ("lens_distortion", "lens_vignette", "lens_ca_red", "lens_ca_blue")
DEFAULT_EDITS.update({
    "lens_distortion": 0.0,  # -100 (corrige cojin) .. 100 (corrige barril)
    "lens_vignette": 0.0,    # -100 (oscurece esquinas) .. 100 (las aclara)
    "lens_ca_red": 0.0,      # -100 .. 100  franja rojo / cian
    "lens_ca_blue": 0.0,     # -100 .. 100  franja azul / amarillo
})

# Calibracion de camara (como en Lightroom): redefine los primarios y
# tine las sombras. Actua sobre la mezcla de canales, antes que todo lo demas
DEFAULT_EDITS.update({
    "cal_shadow_tint": 0.0,  # -100 (verde) .. 100 (magenta)
    "cal_red_hue": 0.0,      # -100 .. 100 (rotacion del primario, +-30 grados)
    "cal_red_sat": 0.0,      # -100 .. 100
    "cal_green_hue": 0.0,
    "cal_green_sat": 0.0,
    "cal_blue_hue": 0.0,
    "cal_blue_sat": 0.0,
})

# Mascaras con ajustes locales: lista de diccionarios
#   {"type": "linear"|"radial"|"brush"|"subject"|"background",
#    geometria normalizada 0..1 segun el tipo, "invert": 0/1,
#    "adjust": {"exposure": ..., "contrast": ..., ...}}
# Las coordenadas son relativas a la foto YA recortada/girada (lo que se ve)
DEFAULT_EDITS.update({"masks": []})

# Logo / marca de agua de la foto: None, o
#   {"path": ruta del PNG, "x", "y": centro 0..1 sobre la foto final (ya
#    recortada), "size": ancho del logo en fraccion del ancho de la foto,
#    "opacity": 0..100, "anchor": [col, fila] 0..2 si esta pegado a una
#    esquina o borde (None si lo pusiste a mano), "margin": fraccion}
DEFAULT_EDITS.update({"watermark": None})

# La curva de la mascara va aparte de los demas ajustes: todos ellos son un
# numero (y valen 0 cuando no se tocan), mientras que esto es una lista de
# puntos. Por eso no entra en MASK_ADJUST_KEYS, que es lo que la interfaz
# recorre para fabricar deslizadores.
MASK_CURVE_KEY = "curve"

MASK_ADJUST_KEYS = (("exposure", "contrast", "highlights", "shadows",
                    "whites", "blacks", "temperature", "tint",
                    "saturation", "vibrance", "clarity", "texture",
                    "dehaze", "sharp_amount", "blur",
                    "tone_map", "adaptive_contrast",
                    "light_amount", "light_range", "light_spread",
                    "light_warmth", "light_direction", "light_smooth",
                    # curva parametrica y mezclador de color, como en Revelar
                    "p_shadows", "p_darks", "p_lights", "p_highlights")
                    + tuple(f"hsl_{b}_{c}" for b in HSL_BANDS for c in "hsl"))
# Curvas por canal de la mascara (la RGB es MASK_CURVE_KEY): van en `adjust`
MASK_CURVE_CHANNELS = ("curve_r", "curve_g", "curve_b", "curve_lum")
MASK_HSL_KEYS = tuple(f"hsl_{b}_{c}" for b in HSL_BANDS for c in "hsl")
# Luz dentro de la mascara. En la mascara todo deslizador vale 0 sin tocar,
# asi que Rango, Extender y Suavizado van de -100 a 100 alrededor del valor
# normal del efecto (50). El estilo es texto: va aparte, como la curva.
MASK_LIGHT_STYLE_KEY = "light_style"
MASK_LIGHT_CENTERED = ("light_range", "light_spread", "light_smooth")


def mask_light_edits(a):
    """Ajustes de mascara -> parametros del efecto Luz (`_light`)."""
    p = {"light_style": a.get(MASK_LIGHT_STYLE_KEY) or "bloom",
         "light_amount": float(a.get("light_amount", 0.0) or 0.0),
         "light_warmth": float(a.get("light_warmth", 0.0) or 0.0),
         "light_direction": float(a.get("light_direction", 0.0) or 0.0)}
    for k in MASK_LIGHT_CENTERED:
        p[k] = 50.0 + float(a.get(k, 0.0) or 0.0) / 2.0
    return p
# IA local por mascara: se mezcla el resultado IA solo en la zona de la mascara
MASK_AI_KEYS = ("ai_denoise", "ai_face")

# Mascaras de retrato: que numeros de zona (CelebAMask-HQ, ver face_parse.py)
# forman cada mascara que se le ofrece al usuario
FACE_PART_IDS = {
    "skin":  (1, 7, 8, 10, 14),  # cara, orejas, nariz y cuello
    "brows": (2, 3),
    "eyes":  (4, 5),
    "lips":  (12, 13),
    "teeth": (11,),
    "hair":  (17,),
}

# Recorte y transformacion (se aplican antes que el resto de ajustes)
DEFAULT_EDITS.update({
    "crop": [],          # [x0, y0, x1, y1] normalizado sobre la foto ya girada
    "straighten": 0.0,   # enderezar, grados -45 .. 45
    "rot90": 0,          # cuartos de vuelta en sentido horario (0..3)
    "flip_h": 0,         # volteo horizontal (0/1)
    "flip_v": 0,         # volteo vertical (0/1)
})


def full_edits(partial=None):
    """Copia completa de los ajustes por defecto, actualizada con `partial`."""
    edits = copy.deepcopy(DEFAULT_EDITS)
    if partial:
        edits.update(copy.deepcopy(dict(partial)))
    return edits


def pchip_lut(points, n=256):
    """Tabla de mapeo suave y monotona (interpolacion PCHIP) para una curva
    de puntos [[x, y], ...] en 0..1."""
    pts = sorted((float(x), float(y)) for x, y in points)
    xs = np.array([p[0] for p in pts])
    ys = np.array([p[1] for p in pts])
    grid = np.linspace(0.0, 1.0, n)
    if len(xs) < 2:
        return np.clip(np.full(n, ys[0] if len(ys) else 0.0), 0.0, 1.0)

    h = np.maximum(np.diff(xs), 1e-9)
    d = np.diff(ys) / h
    m = np.zeros(len(xs))
    m[0], m[-1] = d[0], d[-1]
    for i in range(1, len(xs) - 1):
        if d[i - 1] * d[i] <= 0:
            m[i] = 0.0
        else:
            w1 = 2 * h[i] + h[i - 1]
            w2 = h[i] + 2 * h[i - 1]
            m[i] = (w1 + w2) / (w1 / d[i - 1] + w2 / d[i])

    idx = np.clip(np.searchsorted(xs, grid) - 1, 0, len(h) - 1)
    t = np.clip((grid - xs[idx]) / h[idx], 0.0, 1.0)
    h00 = 2 * t**3 - 3 * t**2 + 1
    h10 = t**3 - 2 * t**2 + t
    h01 = -2 * t**3 + 3 * t**2
    h11 = t**3 - t**2
    y = h00 * ys[idx] + h10 * h[idx] * m[idx] + h01 * ys[idx + 1] + h11 * h[idx] * m[idx + 1]
    y = np.where(grid <= xs[0], ys[0], y)
    y = np.where(grid >= xs[-1], ys[-1], y)
    return np.clip(y, 0.0, 1.0)


def _parametric_lut(shadows, darks, lights, highlights, n=256):
    """Curva parametrica: cuatro regiones con transicion suave, como la de
    Lightroom.

    Antes se sumaban cuatro campanas sin mas, y medido: Sombras +100 subia
    el negro puro a 34/255 y Iluminaciones -100 bajaba el blanco a 221 (foto
    lavada); Iluminaciones +100 quemaba de golpe el 14 % de los tonos, y
    Claros +100 con Iluminaciones -100 hacia que un 11 % de la curva BAJARA
    (tonos invertidos: manchas en cielos y pieles). Ahora el negro y el blanco
    quedan clavados, cada campana se apaga al llegar a su extremo y la curva
    nunca baja ni se aplana del todo."""
    x = np.linspace(0.0, 1.0, n)

    def bump(center, width=0.25):
        t = np.clip((x - center) / width, -1.0, 1.0)
        return (np.cos(t * np.pi) + 1.0) / 2.0

    # se apaga en los extremos: el negro y el blanco no se mueven. La rampa
    # mide lo mismo que la amplitud (0,16): asi una campana sola nunca se pasa
    # del blanco ni baja del negro, y el re-escalado de abajo casi no actua
    # (con una rampa mas corta Iluminaciones +100 oscurecia los medios tonos)
    ancla = np.clip(np.minimum(x, 1.0 - x) / 0.16, 0.0, 1.0)
    y = x + 0.16 * ancla * (shadows * bump(0.14) + darks * bump(0.37)
                            + lights * bump(0.63) + highlights * bump(0.86))
    # Nunca se queda plana. Con la pendiente minima de antes (0,12) Oscuros
    # +100 e Iluminaciones +100 juntos dejaban una meseta entre las dos
    # campanas: de 112 a 176 salia 132..146, los medios tonos (la piel) casi
    # de un solo gris — medido en IMG_4205, cara plana y sin color. Ahora la
    # pendiente no baja de 0,45 (con un minimo suave, sin esquinas) y la luz
    # que eso anade se descuenta de los tramos que suben mas de la cuenta, no
    # de toda la curva: asi el ajuste conserva su fuerza donde la tiene
    pend = np.diff(y) * (n - 1)
    suelo, k = 0.45, 0.06
    nueva = suelo + k * np.logaddexp(0.0, (pend - suelo) / k)
    sobra = np.maximum(nueva - 1.0, 0.0)
    falta = nueva.sum() - pend.sum()
    if falta > 0 and sobra.sum() > 0:
        nueva -= sobra * min(falta / sobra.sum(), 1.0)
    y = np.concatenate([[0.0], np.cumsum(nueva)])
    return y / y[-1]


def _compose(base, lut):
    """Compone dos tablas: resultado(x) = lut(base(x))."""
    grid = np.linspace(0.0, 1.0, len(lut))
    return np.interp(base, grid, lut)


# Resolucion de las tablas de curvas: 4096 niveles evita el bandeado y
# permite aplicarlas por indexado directo (mucho mas rapido que interpolar)
LUT_N = 4096

# La exposicion multiplica valores que ya llevan gamma (~2,2): para que +1 en
# el deslizador sea un paso de luz de verdad (el doble de luz) se multiplica
# por 2^(1/2,2). Con el /3 de antes +1 daba 0,8 pasos (medido en IMG_4188).
EXPOSURE_GAMMA = 2.2


def _tone_curve_lut(exposure, contrast, shadows, highlights, whites, blacks,
                    n=LUT_N):
    """Curva unificada tipo Lightroom PV2012.

    Los 6 sliders modifiban una sola curva que se aplica como LUT.
    Orden de operaciones (como Lightroom):
      1. Blancos / Negros (mueven los extremos del histograma)
      2. Sombras / Luces (modifican sus zonas con curva suave)
      3. Exposicion (multiplica en lineal, ancla negros)
      4. Contraste (S-curve desde 0.5)

    Args:
        exposure: -3.0 .. +3.0 (EV)
        contrast: -1.0 .. +1.0
        shadows: -1.0 .. +1.0
        highlights: -1.0 .. +1.0
        whites: -1.0 .. +1.0
        blacks: -1.0 .. +1.0
    Returns:
        LUT float32 de n valores en 0..1
    """
    x = np.linspace(0.0, 1.0, n, dtype=np.float32)

    # 1. Blancos y negros: mueven los extremos del histograma
    #    Whites: estira/comprime el extremo blanco
    #    Blacks: estira/comprime el extremo negro
    #    Funcion: soft clip en los extremos
    #    Antes se reescalaba la foto entera entre dos puntos nuevos: Negros
    #    -100 oscurecia tambien las luces y Blancos +100 quemaba el 5 % de un
    #    golpe (medido en IMG_4188). Ahora cada uno empuja su extremo y se
    #    apaga hacia el otro: el blanco mueve sobre todo el cuarto de arriba,
    #    el negro el de abajo, y los medios tonos casi no se enteran.
    if whites or blacks:
        x0 = x
        x = x0 + whites * 0.22 * x0 ** 3
        if blacks < 0:
            x = x + blacks * 0.22 * (1.0 - x0) ** 3
        elif blacks > 0:
            # Subir Negros ABRE lo casi negro, pero el negro puro se queda
            # en 0. Antes se sumaba 0,22 * (1-x)^3: con +100 el negro pasaba
            # a gris al 22 % y la foto entera se veia lavada, como con un
            # velo mate (2026-12-08, IMG_3210). Ahora la subida empieza en
            # cero, es maxima hacia 0,15 y se apaga antes de los medios.
            zona = np.clip(1.0 - 2.0 * x0, 0.0, 1.0)
            x = x + blacks * 1.4 * x0 * zona * zona
        x = np.clip(x, 0.0, 1.0)

    # 2. Sombras y luces: se ESTIRA la zona, no se le suma luz.
    #
    #    Antes se sumaba una campana de luz a los tonos oscuros. Sumar sube el
    #    nivel pero deja los tonos igual de juntos: dos sombras que se
    #    diferenciaban en 0,03 se siguen diferenciando en 0,03, solo que ahora
    #    son grises claros. No aparece ni un detalle nuevo — es exactamente el
    #    aspecto de "sombra pintada de gris". Y peor: la bajada de la campana
    #    apretaba todo lo que habia entre 0,15 y 0,40 en una franja estrecha
    #    (medido: los tonos salian con el 39 % de su separacion original), que
    #    es la meseta gris que se veia.
    #
    #    Estirar con una gamma hace lo contrario: separa los tonos oscuros
    #    entre si, que es lo que hace visible el detalle que ya estaba en el
    #    archivo. Ademas el negro puro se queda clavado en 0 solo (cero
    #    elevado a lo que sea es cero), sin necesidad de rampas de proteccion.
    if shadows:
        # +1 -> gamma 0,57 (estira las sombras); -1 -> 4,0 (las hunde)
        g = 1.0 / (1.0 + shadows * 0.75)
        estirada = np.power(x, g, dtype=np.float32)
        # solo la zona oscura, desvaneciendose hacia los medios tonos
        m = np.clip(1.0 - x / 0.60, 0.0, 1.0) ** 1.4
        x = x + (estirada - x) * m
    if highlights:
        # lo mismo visto desde el blanco: se trabaja sobre 1-x, asi que el
        # blanco puro queda clavado en 1 por la misma razon
        inv = 1.0 - x
        g = 1.0 / (1.0 - highlights * 0.75)
        recogida = 1.0 - np.power(inv, g, dtype=np.float32)
        m = np.clip((x - 0.40) / 0.60, 0.0, 1.0) ** 1.4
        x = x + (recogida - x) * m
    if shadows or highlights:
        x = np.clip(x, 0.0, 1.0)

    # 3. Exposicion: multiplica en escala lineal (como Lightroom)
    #    Ancla negros: pixel 0 sigue siendo 0
    if exposure:
        scale = 2.0 ** exposure
        x = x * scale
        if exposure > 0:
            x = _soft_shoulder(x)
        x = np.clip(x, 0.0, 1.0)

    # 4. Contraste: S-curve suave desde el punto medio 0.5
    #    Positivo = mas contraste (curva mas pronunciada); negativo = menos
    #    contraste (acerca todo al gris medio, como bajar el contraste real)
    if contrast:
        if contrast > 0:
            # S normalizada cuya pendiente crece de forma pareja con el
            # deslizador: +100 = los medios tonos con ~1,9 veces su
            # contraste. Antes se mezclaba ADEMAS una S que se endurecia (k
            # hasta 10): los dos efectos se multiplicaban, de 0 a +50 casi no
            # pasaba nada y de +50 a +100 las sombras se iban a negro
            k = contrast * 7.0
            sigmoid = 1.0 / (1.0 + np.exp(-k * (x - 0.5)))
            # normalizar para que siga tocando 0 y 1 en los extremos
            s0 = 1.0 / (1.0 + np.exp(k * 0.5))
            s1 = 1.0 / (1.0 + np.exp(-k * 0.5))
            x = (sigmoid - s0) / max(s1 - s0, 1e-6)
        else:
            # S invertida: aplana los medios tonos pero deja el negro en 0 y
            # el blanco en 1. Antes se apretaba todo hacia 0,5 en linea recta
            # y a -100 la foto entera quedaba de un solo gris.
            c = -contrast
            k = 1.0 + c * 6.0
            s0 = 1.0 / (1.0 + np.exp(k * 0.5))
            s1 = 1.0 / (1.0 + np.exp(-k * 0.5))
            s = np.clip(x * (s1 - s0) + s0, 1e-6, 1.0 - 1e-6)
            inversa = 0.5 + np.log(s / (1.0 - s)) / k
            x = x * (1.0 - c) + inversa * c
        x = np.clip(x, 0.0, 1.0)

    return np.clip(x, 0.0, 1.0).astype(np.float32)


def _guided_self(lum, r, eps):
    """Filtro guiado de la luminancia sobre si misma: la suaviza como un
    desenfoque de radio `r` pero respeta los bordes que contrastan mas que
    ~sqrt(eps). Se calcula a resolucion reducida y se amplia (la version
    "rapida" del filtro): el resultado es suave de por si."""
    h, w = lum.shape
    s = max(1, int(r // 4))
    small = lum if s == 1 else cv2.resize(
        lum, (max(w // s, 1), max(h // s, 1)), interpolation=cv2.INTER_AREA)
    k = 2 * max(1, int(round(r / s))) + 1
    box = lambda m: cv2.boxFilter(m, -1, (k, k), borderType=cv2.BORDER_REFLECT)
    media = box(small)
    var = box(small * small) - media * media
    a = var / (var + eps)
    b = media - a * media
    a, b = box(a), box(b)
    if s > 1:
        a = cv2.resize(a, (w, h), interpolation=cv2.INTER_LINEAR)
        b = cv2.resize(b, (w, h), interpolation=cv2.INTER_LINEAR)
    return a * lum + b


def _lado(img, region):
    """Lado mayor de la foto ENTERA: los radios de los filtros van en
    proporcion a el, para que la vista previa, el zoom y la exportacion
    hagan lo mismo (un radio fijo en pixeles hace la mitad al exportar)."""
    return max(region[0], region[1]) if region else max(img.shape[:2])


@_por_franjas
def _add_lum(img, lum, delta):
    """Suma `delta` a la luminancia SIN tocar el color: cada pixel se
    multiplica por lo que su luz cambia. Sumar lo mismo a los tres canales
    (lo de antes) lavaba el color al aclarar y lo ensuciaba al oscurecer."""
    gain = (lum + delta) / np.maximum(lum, 0.02)
    np.clip(gain, 0.0, 4.0, out=gain)
    img *= gain[..., None]
    np.clip(img, 0.0, 1.0, out=img)
    return img


def _clarity_delta(lum, amount, lado):
    """Claridad: contraste local en los medios tonos, respetando bordes.

    Antes se restaba un desenfoque gaussiano de 30 px: alrededor de cada
    borde fuerte (un edificio contra el cielo) dejaba un halo, y en negativo
    era un desenfoque a secas que emborronaba la foto entera. Ahora la foto
    se separa en zonas y relieve con el filtro guiado (no cruza los bordes):
    en positivo crece el relieve sin halos; en negativo se alisa DENTRO de
    cada zona y los contornos siguen nitidos (el «glow» suave de Lightroom).
    Devuelve cuanto sumar a la luminancia."""
    zonas = _guided_self(lum, max(3.0, 0.016 * lado), 0.006)
    relieve = lum - zonas
    # solo medios tonos: ni ensucia los negros ni quema los blancos
    protege = np.clip(1.0 - (2.0 * lum - 1.0) ** 2, 0.0, 1.0)
    # el relieve ya grande (un borde duro) se refuerza menos: sin sierra
    relieve /= 1.0 + (np.abs(relieve) / 0.12) ** 2
    relieve *= protege
    relieve *= amount * (1.1 if amount > 0 else 0.75)
    return relieve


def _texture_delta(lum, amount, lado):
    """Textura: el detalle de tamano medio (poros, tela, hojas, piedra).

    Antes era la foto menos un desenfoque de 4 px sobre los tres canales:
    incluia lo mas fino (el grano, que crecia como ruido) y los bordes (que
    ganaban halo); y en negativo era un desenfoque fuerte. Ahora es una
    BANDA: lo que hay entre el detalle fino y las formas grandes. El grano
    queda fuera por abajo y los bordes fuertes se frenan, asi +100 saca
    textura sin ruido y -100 suaviza la piel sin emborronar ojos ni pelo."""
    s = lado / 2200.0
    fino = cv2.GaussianBlur(lum, (0, 0), max(0.8 * s, 0.5))
    grueso = cv2.GaussianBlur(lum, (0, 0), max(4.0 * s, 1.5))
    banda = fino - grueso
    banda /= 1.0 + (np.abs(banda) / 0.06) ** 2
    banda *= amount * (1.5 if amount > 0 else 0.9)
    return banda


def _local_contrast_delta(lum, amount, lado):
    """Contraste adaptativo: da contraste donde falta y deja en paz donde
    ya lo hay (una fachada plana gana volumen; un borde duro no se pasa).

    Antes era CLAHE (ecualizar el histograma por baldosas) y ademas estaba
    ROTO: OpenCV da la luz en 0..100 y se trataba como 0..1, asi que la foto
    salia casi negra. CLAHE, aun arreglado, deja manchas por baldosa y cambia
    segun el trozo que se mire. Esto mide el contraste de cada zona y
    refuerza en proporcion inversa."""
    r = max(4.0, 0.03 * lado)
    zonas = _guided_self(lum, r, 0.02)
    relieve = lum - zonas
    fuerza = np.sqrt(np.maximum(_guided_self(relieve * relieve, r, 1.0), 0.0))
    # zona plana (poca fuerza) -> casi x2,2 de relieve; zona ya contrastada -> casi nada
    gana = 0.05 / (fuerza + 0.05)
    relieve *= gana
    relieve *= amount * 1.6
    protege = np.clip(1.0 - (2.0 * lum - 1.0) ** 4, 0.0, 1.0)
    relieve *= protege
    return relieve


def airlight(img):
    """Color de la neblina de una foto: el de sus zonas mas veladas (las
    mas claras del «canal oscuro»). Se mide sobre la foto ENTERA."""
    h, w = img.shape[:2]
    f = max(1, max(h, w) // 500)
    small = img[::f, ::f]
    oscuro = cv2.erode(small.min(-1), np.ones((7, 7), np.uint8))
    n = max(int(oscuro.size * 0.002), 8)
    idx = np.argpartition(oscuro.ravel(), -n)[-n:]
    a = small.reshape(-1, 3)[idx].mean(0)
    return [float(v) for v in np.clip(a, 0.5, 1.0)]


def _dehaze(img, amount, region=None, air=None):
    """Borrar neblina de verdad (modelo de «canal oscuro»).

    La neblina es luz blanca-azulada que se SUMA entre la camara y lo
    lejano, mas cuanto mas lejos. Antes se restaba un gris a toda la foto y
    se estiraba: oscurecia todo y tenia de azul el cielo, sin distinguir lo
    cercano de lo lejano. Ahora se calcula el color de la neblina (`air`),
    cuanta hay en cada zona (transmision, afinada con el filtro guiado para
    que siga los contornos) y se quita solo esa: lo lejano recupera
    contraste y color, lo cercano casi no cambia.

    En negativo anade neblina con la misma logica: mas en lo que ya esta
    velado (el fondo) que en el primer plano, no un velo plano."""
    if air is None:
        air = airlight(img)
    a = np.asarray(air, np.float32)
    lado = _lado(img, region)
    h, w = img.shape[:2]
    f = max(1, int(lado // 700))
    small = img if f == 1 else cv2.resize(
        img, (max(w // f, 1), max(h // f, 1)), interpolation=cv2.INTER_AREA)
    # pixel a pixel, sin agrandar las zonas oscuras: agrandarlas (lo que
    # dice el metodo original) dejaba un halo claro pegado a cada arbol
    # contra el cielo; del suavizado se encarga el filtro de abajo
    oscuro = np.ascontiguousarray((small / a).min(-1))
    np.clip(oscuro, 0.0, 1.0, out=oscuro)
    # que el mapa siga los contornos de la foto y no deje halo
    guia = _luminance(small)
    r = max(2.0, 0.02 * lado / f)
    caja = (int(2 * r) | 1, int(2 * r) | 1)
    media_g = cv2.blur(guia, caja)
    media_o = cv2.blur(oscuro, caja)
    cov = cv2.blur(guia * oscuro, caja) - media_g * media_o
    var = cv2.blur(guia * guia, caja) - media_g * media_g
    ka = cov / (var + 1e-3)
    kb = media_o - ka * media_g
    ka = cv2.blur(ka, caja)
    kb = cv2.blur(kb, caja)
    velo = np.clip(ka * guia + kb, 0.0, 1.0)
    if f > 1:
        velo = cv2.resize(velo, (w, h), interpolation=cv2.INTER_LINEAR)
    if amount > 0:
        t = np.clip(1.0 - amount * 0.80 * velo, 0.35, 1.0)
        # (2026-12-08) se quita sobre la LUZ, no canal a canal. Canal a canal
        # cada pixel claro se separaba del color de la neblina 1/t veces: una
        # pared blanca algo calida (o un techo) salia naranja-roja y toda la
        # foto con un tinte fuerte (IMG_3210 a 100). Ahora el contraste se
        # recupera en la luz y el color sube aparte, con medida
        ya = float(np.dot(a, [0.2126, 0.7152, 0.0722]))
        y = np.clip(_luminance(img), 0.0, 1.0)
        # lo que es MAS claro que la neblina (el cielo junto al sol, una
        # farola) no es velo: no se estira, o se quemaria
        y2 = np.where(y < ya, (y - ya) / t + ya, y)
        # quitar el velo oscurece (se resta luz): se devuelve parte
        y2 *= 1.0 + 0.10 * amount
        np.clip(y2, 0.0, 1.0, out=y2)
        img = _set_lum(img, y, y2.astype(np.float32))
        # la neblina tambien apaga el color: vuelve donde habia velo
        img = _saturate(img, (1.0 + 0.6 * amount * velo).astype(np.float32))
    else:
        t = (-amount * (0.25 + 0.45 * velo))[..., None]
        img *= 1.0 - t
        img += t * (0.5 * a + 0.5)
    np.clip(img, 0.0, 1.0, out=img)
    return img


@_por_franjas
def _saturate(img, factor):
    """Saturacion que no se sale de gama. `factor`: 1 = igual; numero o mapa.

    Antes se estiraba el color y lo que pasaba de 0 o de 255 se cortaba:
    al cortarse un canal y los otros no, el tono cambiaba (el cielo se iba
    a cian, la piel a naranja fosforito) y se perdia el detalle. Ahora cada
    pixel sabe cuanto le cabe antes de tocar el limite y se acerca a el sin
    cruzarlo: el color sube, el tono y la luz se quedan."""
    lum = _luminance(img)[..., None]
    img -= lum
    if np.ndim(factor) == 0 and factor <= 1.0:
        img *= factor
    else:
        y = lum[..., 0]
        # cuanto se puede estirar el color de cada pixel antes de que un
        # canal toque el blanco (por arriba) o el negro (por abajo)
        # (maximo y minimo canal a canal: `img.max(-1)` es 5 veces mas lento)
        r, g, b = img[..., 0], img[..., 1], img[..., 2]
        arriba = np.maximum(np.maximum(r, g), b)
        abajo = np.minimum(np.minimum(r, g), b)
        np.maximum(arriba, 1e-5, out=arriba)
        np.minimum(abajo, -1e-5, out=abajo)
        cabe = (1.0 - y) / arriba
        np.minimum(cabe, y / -abajo, out=cabe)
        np.maximum(cabe, 1.0, out=cabe)
        f = np.array(np.broadcast_to(np.asarray(factor, np.float32), cabe.shape))
        # hasta el 70 % de lo que cabe, tal cual; de ahi en adelante se
        # acerca al limite cada vez mas despacio y nunca lo cruza. La cuenta
        # cara solo se hace en los pixeles que llegan a ese tramo
        m = f > 0.7 * cabe
        if m.any():
            c = cabe[m]
            resto = 0.3 * c
            f[m] = 0.7 * c + resto * (1.0 - np.exp(-(f[m] - 0.7 * c) / resto))
        img *= f[..., None]
    img += lum
    np.clip(img, 0.0, 1.0, out=img)
    return img


@_por_franjas
def _sat_factor(img, sat, vib):
    """Cuanto estirar el color de cada pixel con Saturacion (`sat`) y
    Vitalidad (`vib`), las dos en -1..1. Numero o mapa, para `_saturate`."""
    factor = 1.0 + sat
    if vib:
        # vitalidad: empuja mas lo apagado que lo ya intenso...
        current = img.max(-1) - img.min(-1)
        v = vib * (1.0 - np.clip(current * 2.0, 0.0, 1.0))
        if vib > 0:
            # ...y cuida la piel: en los tonos carne (naranja-rojizo)
            # sube la mitad, para que una cara no acabe anaranjada
            rr, gg, bb = img[..., 0], img[..., 1], img[..., 2]
            piel = (np.clip((rr - gg) * 6.0, 0.0, 1.0)
                    * np.clip((gg - bb) * 6.0, 0.0, 1.0))
            v *= 1.0 - 0.5 * piel
        factor = np.maximum(factor + v, 0.0)
    return factor


_DISCOS = {}


def _disco(r):
    """Nucleo en forma de disco (la abertura de un objetivo), de radio `r`
    pixeles, con el borde suavizado."""
    r = round(float(r), 1)
    k = _DISCOS.get(r)
    if k is None:
        n = int(np.ceil(r))
        yy, xx = np.mgrid[-n:n + 1, -n:n + 1].astype(np.float32)
        k = np.clip(r + 0.5 - np.sqrt(xx * xx + yy * yy), 0.0, 1.0)
        k /= k.sum()
        if len(_DISCOS) > 64:
            _DISCOS.clear()
        _DISCOS[r] = k
    return k


def _lens_blur(img, wmap, amount, lado):
    """Desenfoque de objetivo dentro de una mascara. Devuelve la foto
    desenfocada (la mezcla con el peso la hace quien llama).

    No es un gaussiano: es el disco de una abertura, y se hace en luz
    lineal, que es lo que pasa en un objetivo de verdad -- los puntos de
    luz se abren en circulos brillantes en vez de apagarse en una mancha
    gris. Y solo se mezclan entre si los pixeles DE LA MASCARA: al
    desenfocar un fondo, el color de la persona no se derrama alrededor
    de su silueta (el halo tipico de un desenfoque hecho a lo bruto).

    `amount` 0..1; a 1 el circulo mide un 1,6 % del lado de la foto."""
    r = amount * 0.016 * lado
    if r < 0.4:
        return img.copy()
    h, w = img.shape[:2]
    # con radios grandes se trabaja en pequeno: el resultado es borroso de
    # por si y un disco de 40 px sobre la foto entera tardaria segundos
    f = max(1, int(r // 3))
    lin = np.power(np.clip(img, 0.0, 1.0), 2.2)
    peso = np.maximum(wmap, 1e-3).astype(np.float32)
    lin *= peso[..., None]
    if f > 1:
        tam = (max(w // f, 1), max(h // f, 1))
        lin = cv2.resize(lin, tam, interpolation=cv2.INTER_AREA)
        peso = cv2.resize(peso, tam, interpolation=cv2.INTER_AREA)
    k = _disco(r / f)
    lin = cv2.filter2D(lin, -1, k, borderType=cv2.BORDER_REFLECT)
    peso = cv2.filter2D(peso, -1, k, borderType=cv2.BORDER_REFLECT)
    lin /= np.maximum(peso, 1e-4)[..., None]
    if f > 1:
        lin = cv2.resize(lin, (w, h), interpolation=cv2.INTER_LINEAR)
    np.clip(lin, 0.0, 1.0, out=lin)
    return np.power(lin, 1.0 / 2.2).astype(np.float32)


@_por_franjas
def _enfocar(img, blur, mask, amount, thr):
    """Suma a la foto su detalle fino (foto menos `blur`), en el sitio.
    `thr`: umbral que se resta al detalle (frena el ruido); `mask`: mapa de
    bordes 0..1 o None. Aparte y por franjas: a resolucion completa estas
    cuentas eran un segundo entero en un solo nucleo."""
    high = img - blur
    if thr > 0:
        mag = np.abs(high)
        mag -= thr
        np.maximum(mag, 0.0, out=mag)
        np.copysign(mag, high, out=high)
    if mask is not None:
        high *= mask[..., None]
    high *= amount
    img += high
    np.clip(img, 0.0, 1.0, out=img)
    return img


@_por_franjas
def _soft_shoulder(x, codo=0.80):
    """Hombro de las luces: lo que al subir la exposicion pasaria de blanco
    se va acercando a el en curva, en vez de cortarse en seco (que deja
    manchas blancas planas con el borde duro)."""
    alto = 1.0 - codo
    return np.where(x > codo, 1.0 - alto * np.exp(-(x - codo) / alto), x)


def _guided(guia, mapa, r, eps):
    """Suaviza `mapa` siguiendo los contornos de `guia` (filtro guiado
    cruzado): dentro de una cara o de un cielo lo deja parejo, y en el
    borde con otra cosa corta en seco.

    `mapa` puede venir ya a menor tamano que `guia` (se calcula mas rapido
    y no pierde nada, es suave): las cuentas se hacen a ese tamano y el
    resultado sale al de la guia, con los bordes de ella. `r` va en pixeles
    de la guia."""
    h, w = guia.shape
    if mapa.shape == guia.shape:
        f = max(1, int(r // 4))
        if f > 1:
            tam = (max(w // f, 1), max(h // f, 1))
            g = cv2.resize(guia, tam, interpolation=cv2.INTER_AREA)
            m = cv2.resize(mapa, tam, interpolation=cv2.INTER_AREA)
        else:
            g, m = guia, mapa
    else:
        f = w / mapa.shape[1]
        g = cv2.resize(guia, (mapa.shape[1], mapa.shape[0]),
                       interpolation=cv2.INTER_AREA)
        m = mapa
    k = 2 * max(1, int(round(r / f))) + 1
    box = lambda x: cv2.boxFilter(x, -1, (k, k), borderType=cv2.BORDER_REFLECT)
    mg, mm = box(g), box(m)
    a = (box(g * m) - mg * mm) / (box(g * g) - mg * mg + eps)
    b = mm - a * mg
    a, b = box(a), box(b)
    if a.shape != guia.shape:
        a = cv2.resize(a, (w, h), interpolation=cv2.INTER_LINEAR)
        b = cv2.resize(b, (w, h), interpolation=cv2.INTER_LINEAR)
    return a * guia + b


def _chroma_nr(ycc, amount, region=None):
    """Reduccion de ruido de color, in place sobre los canales Cr/Cb.

    Antes era un desenfoque gaussiano del color: limpiaba, pero corria el
    rojo de los labios o el azul del sillon por encima de la piel. Ahora es
    un bilateral conjunto (brillo + color): promedia los puntitos morados y
    verdes del ruido, que se desvian poco, pero no cruza un cambio de color
    o de brillo de verdad. El radio va en proporcion a la foto ENTERA, asi
    limpia lo mismo en pantalla, con zoom y al exportar (antes, a resolucion
    completa, el mismo valor limpiaba la mitad)."""
    h, w = ycc.shape[:2]
    lado = max(region[0], region[1]) if region else max(h, w)
    sigma = (1.0 + amount * 6.0) * lado / 2200.0
    # el ruido de color es de grano grueso y el ojo no ve detalle fino en
    # color: se puede calcular a menor resolucion y ampliar
    f = int(np.clip(sigma // 3, 1, 4))
    small = ycc if f == 1 else cv2.resize(
        ycc, (max(w // f, 1), max(h // f, 1)), interpolation=cv2.INTER_AREA)
    # COPIA: con f == 1 `small` es la propia foto, y bajar aqui el brillo
    # de la guia la oscurecia a la mitad
    guia = np.array(small, dtype=np.float32, copy=True)
    guia[..., 0] *= 0.5            # el grano de luz no debe frenar el promedio
    s = max(sigma / f, 0.8)
    # Un primer suavizado corto: el ruido de color de un movil se desvia
    # ~0,03 por canal, y el bilateral lo tomaba por "borde" y no lo tocaba
    # (a 25 solo quitaba el 30 %). Suavizado, el ruido ya no parece borde y
    # los cambios de color de verdad (labio/piel, gafas) siguen siendolo
    guia = cv2.GaussianBlur(guia, (0, 0), max(s * 0.5, 0.7))
    d = int(min(2 * int(np.ceil(2.0 * s)) + 1, 25))
    out = cv2.bilateralFilter(guia, d, 0.04 + 0.08 * amount, s)
    for c in (1, 2):
        ch = out[..., c]
        if f > 1:
            ch = cv2.resize(ch, (w, h), interpolation=cv2.INTER_LINEAR)
        ycc[..., c] = ch


def _local_tones(img, shadows, highlights, region=None):
    """Luces y Sombras por zonas, como Lightroom.

    Antes eran parte de la curva unica: una curva que sube las sombras tiene
    que apretar lo que hay encima, y ademas trata igual un pixel oscuro de la
    textura de un jersey claro que una sombra de verdad. Medido en IMG_4188:
    Sombras +100 dejaba el 73 % del detalle de las sombras y Luces -100 el
    70 % del de las luces — el "gris lavado".

    Ahora se separa la foto en ZONAS (la luminancia suavizada respetando
    bordes, `_guided_self`) y DETALLE (lo que queda). La curva de luces y
    sombras mueve solo las zonas; el detalle se vuelve a poner encima intacto
    (y en sombras levantadas, crecido en la misma proporcion que la zona,
    para que no se aplane). Asi bajar Luces recupera las nubes en vez de
    volverlas gris, y subir Sombras abre la sombra sin lavarla.
    Trabaja con proporciones entre canales, asi que el color no se pierde.

    Devuelve (foto, levante): `levante` es cuanto se aclaro cada zona (1 =
    nada), para que `apply_edits` limpie el ruido de color donde se levanto.

    La «luz» de cada pixel NO es la luminancia a secas: en ella el azul pesa
    un 7 %, y un azul intenso parecia casi negro. Sombras lo trataba como
    sombra profunda y lo aclaraba de mas: medido en IMG_4212 (sillon azul),
    Sombras +100 subia el sillon x3,3 y las caras x1,2, y el azul salia
    fosforescente y con el triple de grano. Mezclando la luminancia con el
    canal mas brillante, un color intenso cuenta como lo luminoso que es."""
    lum = np.maximum(_luminance(img), 0.0).astype(np.float32)
    luz = lum * 0.5
    luz += img.max(-1) * 0.5
    lado = max(region[0], region[1]) if region else max(img.shape[:2])
    # radio relativo al tamano de la foto ENTERA: la vista de detalle y la
    # exportacion ven las mismas zonas que la vista previa (y 2r cabe en el
    # margen de DETAIL_MARGIN a resolucion completa)
    zonas = _guided_self(luz, max(2.0, 0.007 * lado), 0.01)
    np.clip(zonas, 0.0, 1.0, out=zonas)
    curva = _tone_curve_lut(0.0, 0.0, shadows, highlights, 0.0, 0.0)
    nuevas = curva[_lut_index(zonas)]
    levante = np.clip(nuevas / np.maximum(zonas, 1e-3), 1.0, 3.0)
    crece = levante.copy()
    if shadows > 0:
        # en una sombra profunda el «detalle» es casi todo grano del sensor:
        # crecerlo al ritmo de la zona triplicaba el ruido. Ahi crece solo
        # en parte; desde un 20 % de luz hay textura de verdad y crece entero
        hondo = np.clip((zonas - 0.03) / 0.17, 0.0, 1.0)
        crece = 1.0 + (crece - 1.0) * (0.4 + 0.6 * hondo)
    if highlights < 0:
        # en textura muy marcada el filtro se lleva parte del detalle a la
        # zona y al bajarla se aplanaba algo (medido: 86-92 %). Bajar Luces
        # es para RECUPERAR, asi que en las luces el detalle se refuerza
        crece += (-highlights * 0.35) * np.clip((zonas - 0.4) / 0.6, 0.0, 1.0)
    luz_nueva = nuevas + (luz - zonas) * crece
    ganancia = np.maximum(luz_nueva, 0.0) / np.maximum(luz, 1e-4)
    img *= ganancia[..., None]
    return img, levante


def _shadow_chroma_nr(img, levante, region=None):
    """Limpia el ruido de color solo donde Sombras levanto la foto, y en
    proporcion a cuanto: lo que Lightroom consigue con su reduccion de color
    de fabrica (25) en los RAW. Una zona aclarada x2,5 o mas recibe la
    limpieza entera; lo que no se toco (caras bien iluminadas) queda igual."""
    peso = np.clip((levante - 1.0) / 1.5, 0.0, 1.0)
    if float(peso.max()) < 0.05:
        return img
    ycc = cv2.cvtColor(img, cv2.COLOR_RGB2YCrCb)
    limpio = ycc.copy()
    _chroma_nr(limpio, 0.25, region)
    peso = peso[..., None]
    ycc[..., 1:] += (limpio[..., 1:] - ycc[..., 1:]) * peso
    return np.clip(cv2.cvtColor(ycc, cv2.COLOR_YCrCb2RGB), 0.0, 1.0)


def _build_channel_luts(e):
    """Devuelve (lut_r, lut_g, lut_b) combinadas, o None si no hay curvas activas."""
    par = (e["p_shadows"], e["p_darks"], e["p_lights"], e["p_highlights"])
    has_par = any(par)
    has_rgb = e["curve_rgb"] != DEFAULT_CURVE
    has_chan = any(e[k] != DEFAULT_CURVE for k in ("curve_r", "curve_g", "curve_b"))
    if not (has_par or has_rgb or has_chan):
        return None

    base = np.linspace(0.0, 1.0, LUT_N)
    if has_par:
        base = _parametric_lut(par[0] / 100.0, par[1] / 100.0,
                               par[2] / 100.0, par[3] / 100.0, n=LUT_N)
    if has_rgb:
        base = _compose(base, pchip_lut(e["curve_rgb"], LUT_N))

    luts = []
    for key in ("curve_r", "curve_g", "curve_b"):
        if e[key] != DEFAULT_CURVE:
            luts.append(_compose(base, pchip_lut(e[key], LUT_N)))
        else:
            luts.append(base)
    return [lut.astype(np.float32) for lut in luts]


def _lum_curve(img, points):
    """Curva de LUMINOSIDAD: cambia cuanta luz tiene cada pixel y deja su
    color como estaba. La curva RGB actua canal a canal, y una S de contraste
    ahi tambien sube la saturacion (la piel se pone naranja); esta no.

    Cada pixel se multiplica por lo que su luminancia sube o baja, asi la
    proporcion entre rojo, verde y azul (el color) no cambia. Si al aclarar
    algun canal se sale del blanco, el pixel se acerca a su gris lo justo
    para caber: pierde un poco de color en vez de torcer el tono."""
    lut = pchip_lut(points, LUT_N).astype(np.float32)
    y = np.clip(_luminance(img), 0.0, 1.0)
    return _set_lum(img, y, _leer_lut(y, lut))


@_por_franjas
def _set_lum(img, y, y2):
    """Lleva la luminancia de cada pixel de `y` a `y2` conservando su color
    (la proporcion entre canales). Si al aclarar algun canal se saldria del
    blanco, el pixel se acerca a su gris lo justo para caber."""
    gain = y2 / np.maximum(y, 1e-4)
    # en el negro casi puro no hay proporcion fiable (es ruido): ahi se suma
    np.minimum(gain, 8.0, out=gain)
    resto = np.maximum(y2 - y * gain, 0.0)
    img *= gain[..., None]
    img += resto[..., None]
    mx = img.max(-1)
    pasa = mx > 1.0
    if pasa.any():
        k = np.ones_like(mx)
        k[pasa] = (1.0 - y2[pasa]) / np.maximum(mx[pasa] - y2[pasa], 1e-6)
        img -= y2[..., None]
        img *= np.clip(k, 0.0, 1.0)[..., None]
        img += y2[..., None]
    np.clip(img, 0.0, 1.0, out=img)
    return img


def curve_input_at(edits, key, rgb):
    """En que punto del eje horizontal de la curva `key` cae un pixel de la
    foto YA revelada (`rgb`, tres valores 0..1). Sirve para «apuntar en la
    foto»: haces clic en una zona y el punto nace en su sitio de la curva.

    Es aproximado a proposito: deshace las curvas (lo que mas mueve el
    tono) y da por buenos los pasos de despues (saturacion, HSL, efectos)."""
    e = {**DEFAULT_EDITS, **edits}
    rgb = np.clip(np.asarray(rgb, np.float64), 0.0, 1.0)
    grid = np.linspace(0.0, 1.0, LUT_N)

    def inv(lut, v):
        lut = np.maximum.accumulate(np.asarray(lut, np.float64))
        return float(np.interp(v, lut, grid))

    lumw = np.array([0.2126, 0.7152, 0.0722])
    y_out = float(rgb @ lumw)
    lum_lut = pchip_lut(e["curve_lum"], LUT_N)
    if key == "curve_lum":
        return inv(lum_lut, y_out)
    # antes de la curva de luminosidad, el pixel tenia otra luz
    if e["curve_lum"] != DEFAULT_CURVE and y_out > 1e-4:
        rgb = np.clip(rgb * (inv(lum_lut, y_out) / y_out), 0.0, 1.0)
    rgb_lut = pchip_lut(e["curve_rgb"], LUT_N)
    chan = {"curve_r": 0, "curve_g": 1, "curve_b": 2}
    # entrada de la curva de cada canal = salida de la curva RGB
    antes = [inv(pchip_lut(e[k], LUT_N), rgb[i]) for k, i in chan.items()]
    if key in chan:
        return antes[chan[key]]
    # curva RGB: se deshace tambien ella; el tono es la luz del pixel
    return float(np.array([inv(rgb_lut, v) for v in antes]) @ lumw)


@_por_franjas
def _luminance(img):
    return img[..., 0] * 0.2126 + img[..., 1] * 0.7152 + img[..., 2] * 0.0722


def _lut_index(img):
    """Indices uint16 para leer una tabla (LUT) de LUT_N entradas.

    Escrito paso a paso y reutilizando el mismo array en vez de
    `(np.clip(img, 0, 1) * (LUT_N - 1) + 0.5).astype(np.uint16)`: esa version
    en una linea deja cuatro copias intermedias de la foto entera por el
    camino, y en una vista previa de 3 megapixeles cada copia son 37 MB que
    hay que reservar, llenar y tirar. El resultado es el mismo numero.
    """
    x = np.clip(img, 0.0, 1.0)
    x *= (LUT_N - 1)
    x += 0.5
    return x.astype(np.uint16)


def _sharpen_mask(img, masking):
    """Mascara de bordes para el enfoque: 1 = se enfoca, 0 = protegido.
    Se calcula a media resolucion: la mascara es suave y asi cuesta 1/4."""
    h, w = img.shape[:2]
    small = cv2.resize(img, (max(w // 2, 8), max(h // 2, 8)),
                       interpolation=cv2.INTER_AREA)
    lum = np.ascontiguousarray(_luminance(small), dtype=np.float32)
    soft = cv2.GaussianBlur(lum, (0, 0), 1.0)
    gx = cv2.Sobel(soft, cv2.CV_32F, 1, 0)
    gy = cv2.Sobel(soft, cv2.CV_32F, 0, 1)
    grad = np.sqrt(gx * gx + gy * gy)
    edge = np.clip(grad / (np.percentile(grad, 95.0) + 1e-6), 0.0, 1.0)
    edge = cv2.GaussianBlur(edge, (0, 0), 1.0)
    mask = np.clip(edge / max(masking, 1e-6), 0.0, 1.0)
    return cv2.resize(mask, (w, h), interpolation=cv2.INTER_LINEAR)


def _inscribed_rect(w, h, angle_rad):
    """Mayor rectangulo con la proporcion original inscrito en la imagen
    girada `angle_rad`: evita que aparezcan bordes vacios al enderezar."""
    if w <= 0 or h <= 0:
        return w, h
    sin_a, cos_a = abs(math.sin(angle_rad)), abs(math.cos(angle_rad))
    width_longer = w >= h
    side_long, side_short = (w, h) if width_longer else (h, w)
    if side_short <= 2.0 * sin_a * cos_a * side_long or abs(sin_a - cos_a) < 1e-10:
        x = 0.5 * side_short
        wr, hr = (x / sin_a, x / cos_a) if width_longer else (x / cos_a, x / sin_a)
    else:
        cos_2a = cos_a * cos_a - sin_a * sin_a
        wr = (w * cos_a - h * sin_a) / cos_2a
        hr = (h * cos_a - w * sin_a) / cos_2a
    return wr, hr


def _lens_manual(img, e):
    """Correccion de lente a mano, sobre el fotograma entero (antes de
    girar o recortar: los defectos de un objetivo van desde el CENTRO de la
    toma). Devuelve `img` tal cual si no hay nada que corregir.

    - Distorsion: las lineas rectas que el objetivo curva. En positivo
      endereza el «barril» (lineas abombadas hacia fuera, tipico de un gran
      angular); en negativo, el «cojin» (hundidas hacia dentro, tipico de un
      tele). El encuadre siempre queda lleno, sin esquinas vacias.
    - Vinetado: aclara (o oscurece) las esquinas, en luz de verdad.
    - Aberracion cromatica: las franjas de color en los bordes con mucho
      contraste, que salen porque el objetivo amplia un pelo mas un color
      que otro. Se corrige reescalando el canal rojo y el azul.

    Sirve tambien para los mapas de las mascaras IA (una sola capa): a esos
    solo les toca la distorsion, para que sigan casando con la foto."""
    dist = float(e.get("lens_distortion", 0.0)) / 100.0
    es_foto = img.ndim == 3 and img.shape[2] == 3
    vig = float(e.get("lens_vignette", 0.0)) / 100.0 if es_foto else 0.0
    car = float(e.get("lens_ca_red", 0.0)) / 100.0 if es_foto else 0.0
    cab = float(e.get("lens_ca_blue", 0.0)) / 100.0 if es_foto else 0.0
    if not (dist or vig or car or cab):
        return img
    h, w = img.shape[:2]
    cx, cy = (w - 1) / 2.0, (h - 1) / 2.0
    diag = math.hypot(cx, cy)
    xs = (np.arange(w, dtype=np.float32) - cx) / diag
    ys = (np.arange(h, dtype=np.float32) - cy) / diag
    r2 = ys[:, None] ** 2 + xs[None, :] ** 2      # 0 en el centro, 1 en la esquina

    if dist or car or cab:
        # de que punto de la toma sale cada pixel del resultado
        a = -0.22 * dist
        factor = (1.0 + a * r2) / max(1.0 + a, 1.0)
        interp = (cv2.INTER_LINEAR if img.dtype.kind == "f"
                  else cv2.INTER_NEAREST)

        def traer(capa, escala):
            f = factor * escala if escala != 1.0 else factor
            mx = (f * xs[None, :] * diag + cx).astype(np.float32)
            my = (f * ys[:, None] * diag + cy).astype(np.float32)
            return cv2.remap(capa, mx, my, interp,
                             borderMode=cv2.BORDER_REPLICATE)

        src = np.ascontiguousarray(img)
        if car or cab:
            # +-100 = el canal se reescala un 0,4 % (unos 8 px en la
            # esquina de una foto de 12 MP)
            img = np.dstack([traer(src[..., 0], 1.0 + 0.004 * car),
                             traer(src[..., 1], 1.0),
                             traer(src[..., 2], 1.0 + 0.004 * cab)])
        else:
            img = traer(src, 1.0)

    if vig:
        # +100 aclara la esquina x2,5 en luz lineal (1,3 pasos); en negativo
        # la oscurece lo mismo. La foto ya lleva gamma: se eleva a 1/2,2
        g = 1.0 + 1.5 * abs(vig) * r2 * (0.4 + 0.6 * r2)
        g = np.power(g, (1.0 if vig > 0 else -1.0) / 2.2).astype(np.float32)
        img = img * g[..., None]
        np.clip(img, 0.0, 1.0, out=img)
    return img


def _apply_geometry(base, e):
    """Correccion de lente, giros de 90, volteos, enderezado y recorte.
    Devuelve siempre una copia."""
    if e.get("_skip_geometry"):
        return base.copy()
    img = _lens_manual(base, e)
    k = int(e.get("rot90", 0)) % 4
    if k:
        img = np.rot90(img, -k)  # sentido horario
    if e.get("flip_h"):
        img = img[:, ::-1]
    if e.get("flip_v"):
        img = img[::-1]
    ang = float(e.get("straighten", 0.0))
    if ang:
        img = np.ascontiguousarray(img)
        h, w = img.shape[:2]
        m = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), ang, 1.0)
        img = cv2.warpAffine(img, m, (w, h), flags=cv2.INTER_LINEAR,
                             borderMode=cv2.BORDER_REPLICATE)
        wr, hr = _inscribed_rect(w, h, math.radians(ang))
        x0 = max(int((w - wr) / 2.0), 0)
        y0 = max(int((h - hr) / 2.0), 0)
        img = img[y0:y0 + max(int(hr), 1), x0:x0 + max(int(wr), 1)]
    crop = e.get("crop")
    if crop and not e.get("_skip_crop"):
        h, w = img.shape[:2]
        xa, ya = int(crop[0] * w), int(crop[1] * h)
        xb, yb = int(crop[2] * w), int(crop[3] * h)
        if xb - xa >= 8 and yb - ya >= 8:
            img = img[ya:yb, xa:xb]
    # nunca devolver memoria compartida con la base: los ajustes se aplican
    # in place y corromperian la cache (p. ej. un recorte a lo ancho completo
    # es una vista contigua que ascontiguousarray NO copia)
    out = np.ascontiguousarray(img)
    if np.may_share_memory(out, base):
        out = out.copy()
    return out


def _paint_strokes(m, strokes, h, w):
    """Pinta trazos de pincel sobre el mapa de peso `m` (float 0..1, se
    modifica y se devuelve), en el orden en que se dieron.

    Cada trazo es [radio, puntos, signo, dureza, flujo]; los tres ultimos
    son opcionales (los trazos guardados antes de 2026-11-15 no los traen
    y se pintan como entonces: borde casi duro, a tope).
      signo   +1 anade, -1 quita
      dureza  0..1  1 = borde nitido; 0 = se desvanece desde el centro
      flujo   0..1  cuanto pone (o quita) cada pasada; por debajo de 1 las
                    pasadas se ACUMULAN, como un pincel de verdad
    Cada trazo se pinta solo en su recuadro, asi que una mascara con muchos
    trazos no cuesta un desenfoque de la foto entera por cada uno."""
    scale = max(h, w)
    for stroke in strokes:
        radius, points = stroke[0], stroke[1]
        quita = len(stroke) > 2 and stroke[2] < 0
        dureza = float(stroke[3]) if len(stroke) > 3 else None
        flujo = float(np.clip(stroke[4], 0.0, 1.0)) if len(stroke) > 4 else 1.0
        r = max(radius * scale, 1.0)
        if dureza is None:
            nucleo, sigma = r, max(scale * 0.003, 2.0)
        else:
            blando = 1.0 - float(np.clip(dureza, 0.0, 1.0))
            # a dureza 0 el centro sigue llegando al 100 % (medido: 0,95)
            # y el borde se va apagando hasta un poco mas alla del circulo
            nucleo = r * (1.0 - 0.5 * blando)
            sigma = max(r * 0.25 * blando, 0.6)
        pts = np.array([[int(x * w), int(y * h)] for x, y in points], np.int32)
        if len(pts) == 0:
            continue
        mar = int(np.ceil(r + 3.0 * sigma)) + 2
        x0 = max(int(pts[:, 0].min()) - mar, 0)
        y0 = max(int(pts[:, 1].min()) - mar, 0)
        x1 = min(int(pts[:, 0].max()) + mar + 1, w)
        y1 = min(int(pts[:, 1].max()) + mar + 1, h)
        if x1 <= x0 or y1 <= y0:
            continue
        # un borde blando no tiene detalle fino: se pinta en pequeno y se
        # amplia (un trazo largo y blando costaba un desenfoque enorme)
        f = max(1, int(sigma // 2))
        rw, rh = max((x1 - x0) // f, 1), max((y1 - y0) // f, 1)
        roi = np.zeros((rh, rw), np.uint8)
        loc = ((pts - np.array([x0, y0], np.int32)) / f).astype(np.int32)
        grosor = max(int(round(nucleo * 2 / f)), 1)
        if len(loc) == 1:
            cv2.circle(roi, (int(loc[0][0]), int(loc[0][1])),
                       max(grosor // 2, 1), 255, -1, lineType=cv2.LINE_AA)
        else:
            cv2.polylines(roi, [loc], False, 255, thickness=grosor,
                          lineType=cv2.LINE_AA)
        s = cv2.GaussianBlur(roi.astype(np.float32) / 255.0, (0, 0), sigma / f)
        if f > 1:
            s = cv2.resize(s, (x1 - x0, y1 - y0), interpolation=cv2.INTER_LINEAR)
        s *= flujo
        zona = m[y0:y1, x0:x1]
        if quita:
            zona *= 1.0 - s
        else:
            zona += (1.0 - zona) * s
    return np.clip(m, 0.0, 1.0, out=m)


def _rasterize_mask_strokes(strokes, h, w):
    """Trazos normalizados -> mapa de peso 0..1 (ver `_paint_strokes`)."""
    return _paint_strokes(np.zeros((h, w), np.float32), strokes, h, w)


def _apply_refine(wmap, strokes, h, w):
    """Refinado a mano de una mascara: trazos de pincel que ANADEN (+1) o
    QUITAN (-1) zonas sobre el mapa ya calculado, en el orden pintado."""
    if not strokes:
        return wmap
    return _paint_strokes(np.array(wmap, np.float32), strokes, h, w)


def _poly_weight(mask, h, w):
    """Mapa de peso de una mascara de puntos (cuadrado, rectangulo o libre).

    `points` son las esquinas en coordenadas 0..1, en orden. Cuatro para el
    rectangulo de siempre, pero valen las que sean: moviendo las esquinas por
    separado sale un trapecio, que es lo que hace falta para agarrar una
    ventana o una puerta vistas en perspectiva —rectangulos en la pared, pero
    nunca rectangulos en la foto.

    El desvanecido se mide en FRACCION del tamano de la mascara, no en
    pixeles. Asi el borde se ve igual de suave en la pantalla y en la foto
    exportada al doble de resolucion; con pixeles fijos, lo que en pantalla
    era una transicion amable salia como un corte al exportar.
    """
    pts = mask.get("points") or []
    if len(pts) < 3:
        return None
    poly = np.array([[float(x) * w, float(y) * h] for x, y in pts], np.float32)
    relleno = np.zeros((h, w), np.uint8)
    cv2.fillPoly(relleno, [np.round(poly).astype(np.int32)], 255)

    f = max(float(mask.get("feather", 50.0)) / 100.0, 0.0)
    if f <= 1e-3:
        return (relleno > 0).astype(np.float32)
    # tamano de referencia: el lado corto del rectangulo que la envuelve
    lado = max(min(np.ptp(poly[:, 0]), np.ptp(poly[:, 1])), 4.0)
    radio = max(lado * f * 0.5, 1.0)
    # Distancia con signo al borde: positiva dentro, negativa fuera.
    # DIST_MASK_PRECISE y no la mascara de 3x3: esa aproxima la distancia a
    # saltos de rey y deja rayos visibles saliendo de cada esquina cuando el
    # desvanecido es amplio.
    dentro = cv2.distanceTransform(relleno, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    fuera = cv2.distanceTransform(255 - relleno, cv2.DIST_L2,
                                  cv2.DIST_MASK_PRECISE)
    firmada = dentro - fuera
    return _smoothstep(firmada / (2.0 * radio) + 0.5).astype(np.float32)


# --- Mascaras de rango: eligen por lo que hay en la foto, no por donde ------
RANGE_TYPES = ("lum_range", "color_range")


def mask_source(img, is_raw):
    """La foto tal como se ve sin ajustes (perfil Estandar por defecto), que
    es sobre lo que eligen las mascaras de rango. Asi la mascara no se mueve
    al tocar Exposicion o la propia receta de la mascara."""
    if not is_raw:
        return np.clip(img, 0.0, 1.0).astype(np.float32)
    from photoraw import luz
    x = _por_franjas(luz.revelar)(np.ascontiguousarray(img, np.float32))
    lut = pchip_lut(PROFILE_BASE_CURVE, LUT_N).astype(np.float32)
    return _leer_lut(x, lut)


def source_lab(src):
    """Lab (L 0..100) de la foto fuente, con un suavizado minimo para que el
    grano no deje la mascara a puntos."""
    lab = cv2.cvtColor(np.ascontiguousarray(src, np.float32), cv2.COLOR_RGB2Lab)
    sigma = max(src.shape[:2]) * 0.0008
    if sigma > 0.4:
        lab = cv2.GaussianBlur(lab, (0, 0), sigma)
    return lab


def sample_lab(src, x, y, radio=0.004):
    """Color Lab medio alrededor del punto (x, y) en 0..1 de la foto fuente."""
    h, w = src.shape[:2]
    r = max(1, int(radio * max(h, w)))
    cx, cy = int(x * (w - 1)), int(y * (h - 1))
    trozo = src[max(cy - r, 0):cy + r + 1, max(cx - r, 0):cx + r + 1]
    lab = cv2.cvtColor(np.ascontiguousarray(trozo, np.float32), cv2.COLOR_RGB2Lab)
    return [float(v) for v in lab.reshape(-1, 3).mean(0)]


def range_weight(mask, lab):
    """Peso 0..1 de una mascara de rango sobre `lab` (de `source_lab`).

    lum_range: luz entre `lo` y `hi` (0..100), con `soft` de transicion.
    color_range: parecido a alguno de los colores muestreados `samples`
    ([L, a, b]); `amount` 0..100 = cuanto se aleja del color sin dejar de
    entrar. Pesa sobre todo el color (a, b); la luz cuenta la mitad, para
    que el mismo color en sombra y al sol entre igual."""
    L = lab[..., 0]
    if mask.get("type") == "lum_range":
        lo = float(mask.get("lo", 70.0))
        hi = float(mask.get("hi", 100.0))
        soft = max(float(mask.get("soft", 15.0)), 0.5)
        sube = (_smoothstep((L - lo + soft) / soft) if lo > 0.0
                else np.ones_like(L))
        baja = (_smoothstep((hi + soft - L) / soft) if hi < 100.0
                else np.ones_like(L))
        return (sube * baja).astype(np.float32)
    muestras = mask.get("samples") or []
    if not muestras:
        return np.zeros(L.shape, np.float32)
    tol = 3.0 + 0.30 * float(mask.get("amount", 50.0))
    wmap = np.zeros(L.shape, np.float32)
    a, b = lab[..., 1], lab[..., 2]
    for Ls, As, Bs in muestras:
        # en un color vivo manda el color; en uno casi gris (blanco de nube,
        # cemento) solo la luz lo distingue del resto de grises
        kL = 0.5 + 1.0 * float(1.0 - _smoothstep(np.hypot(As, Bs) / 15.0))
        d = np.sqrt((a - As) ** 2 + (b - Bs) ** 2 + (kL * (L - Ls)) ** 2)
        wmap = np.maximum(wmap, _smoothstep((1.5 * tol - d) / tol))
    # un color con poca croma (casi gris) se confunde con todos los grises:
    # si la muestra tiene color, lo gris queda fuera aunque este cerca
    cs = max(float(np.hypot(m[1], m[2])) for m in muestras)
    if cs > 8.0:
        wmap *= _smoothstep(np.sqrt(a * a + b * b) / (0.35 * cs))
    # bordes limpios: sigue los contornos de la foto
    r = max(L.shape) * 0.006
    wmap = _guided(np.ascontiguousarray(L / 100.0, np.float32),
                   np.ascontiguousarray(wmap, np.float32), r, 1e-3)
    return np.clip(wmap, 0.0, 1.0).astype(np.float32)


def range_getter(src, gh, gw, region=None):
    """`get_rango` para `mask_weight`: calcula sobre `src` (la foto fuente,
    o el trozo de ella si hay `region`) y lo coloca en un mapa gh x gw."""
    cache = {}

    def get(mask):
        if "lab" not in cache:
            cache["lab"] = source_lab(src)
        wm = range_weight(mask, cache["lab"])
        if region is None:
            return wm if wm.shape == (gh, gw) else cv2.resize(wm, (gw, gh))
        _gh, _gw, oy, ox = region
        full = np.zeros((gh, gw), np.float32)
        hh = max(min(wm.shape[0], gh - oy), 0)
        ww = max(min(wm.shape[1], gw - ox), 0)
        full[oy:oy + hh, ox:ox + ww] = wm[:hh, :ww]
        return full
    return get


DEPTH_DEFAULT_RANGE = [0.0, 0.0, 0.25, 0.45]   # lo cercano


def depth_range_at(v, ancho=0.08, fundido=0.15):
    """Rango [a, b, c, d] centrado en la profundidad `v` (0 cerca, 1 lejos):
    entero de b a c, y fundiendose hasta a y d. Lo usa el cuentagotas."""
    b = max(0.0, v - ancho)
    c = min(1.0, v + ancho)
    return [round(max(0.0, b - fundido), 3), round(b, 3),
            round(c, 3), round(min(1.0, c + fundido), 3)]


def depth_weight(prof, rango):
    """Peso de la mascara de profundidad: 1 entre b y c, sube de a a b y
    baja de c a d (con curva suave, sin escalon)."""
    a, b, c, d = [float(x) for x in (rango or DEPTH_DEFAULT_RANGE)]
    sube = (np.ones_like(prof) if b <= 0.0 and a <= 0.0 else
            _smoothstep((prof - a) / max(b - a, 1e-3)))
    baja = (np.ones_like(prof) if c >= 1.0 and d >= 1.0 else
            1.0 - _smoothstep((prof - c) / max(d - c, 1e-3)))
    return np.minimum(sube, baja).astype(np.float32)


def mask_kinds(mask):
    """Tipos de una mascara y de sus componentes de interseccion: para saber
    que mapas IA o de rango hacen falta."""
    return {mask.get("type")} | {s.get("type") for s in mask.get("intersect") or []}


def masks_need_range(masks):
    return any(mask_kinds(m) & set(RANGE_TYPES) for m in masks or [])


def mask_weight(mask, h, w, get_ai=None, get_rango=None):
    """Mapa de peso 0..1 de una mascara para una imagen de h x w.
    `get_ai(tipo)` provee el mapa de la segmentacion IA (o None).
    `get_rango(mascara)` provee el de las mascaras de rango de color/luz
    (ver `range_weight`), que necesitan mirar la foto."""
    kind = mask.get("type")
    if kind in RANGE_TYPES:
        wmap = get_rango(mask) if get_rango else None
        if wmap is None:
            return None
    elif kind == "linear":
        x0, y0 = mask["x0"] * w, mask["y0"] * h
        x1, y1 = mask["x1"] * w, mask["y1"] * h
        dx, dy = x1 - x0, y1 - y0
        norm = dx * dx + dy * dy
        if norm < 1e-6:
            wmap = np.ones((h, w), np.float32)
        else:
            xs = np.arange(w, dtype=np.float32)[None, :]
            ys = np.arange(h, dtype=np.float32)[:, None]
            t = ((xs - x0) * dx + (ys - y0) * dy) / norm
            wmap = 1.0 - _smoothstep(t)  # 1 donde empiezas, 0 donde sueltas
    elif kind == "radial":
        cx, cy = mask["cx"] * w, mask["cy"] * h
        rx = max(mask["rx"] * w, 2.0)
        ry = max(mask["ry"] * h, 2.0)
        f = max(mask.get("feather", 50.0) / 100.0, 0.02)
        xs = np.arange(w, dtype=np.float32)[None, :]
        ys = np.arange(h, dtype=np.float32)[:, None]
        dx, dy = xs - cx, ys - cy
        ang = math.radians(float(mask.get("angle", 0.0)))
        if ang:
            # elipse girada: se miden las distancias en sus propios ejes
            c, s_ = math.cos(ang), math.sin(ang)
            dx, dy = dx * c + dy * s_, -dx * s_ + dy * c
        nd = np.sqrt((dx / rx) ** 2 + (dy / ry) ** 2)
        wmap = _smoothstep((1.0 + f - nd) / (2.0 * f))
    elif kind == "poly":
        wmap = _poly_weight(mask, h, w)
        if wmap is None:
            return None
    elif kind == "brush":
        wmap = _rasterize_mask_strokes(mask.get("strokes") or [], h, w)
    elif kind in ("subject", "background"):
        base_map = get_ai("subject") if get_ai else None
        if base_map is None:
            return None
        wmap = base_map if kind == "subject" else 1.0 - base_map
    elif kind == "sky":
        wmap = get_ai("sky") if get_ai else None
        if wmap is None:
            return None
    elif kind == "depth":
        prof = get_ai("depth") if get_ai else None
        if prof is None:
            return None
        wmap = depth_weight(prof, mask.get("range"))
    elif kind == "face_part":
        base_map = (get_ai("face_" + mask.get("part", "skin"))
                    if get_ai else None)
        if base_map is None:
            return None
        wmap = base_map
    else:
        return None
    if mask.get("invert"):
        wmap = 1.0 - wmap
    # Componentes (como Lightroom), en orden, cada uno con su "op":
    #   intersect: solo queda lo que esta en las dos (se multiplican)
    #   subtract:  se quita lo que cubre el componente
    #   add:       se suma lo que cubre (se queda el mayor de los dos)
    # La lista se llama "intersect" por historia: al principio solo habia
    # interseccion y asi siguen valiendo las fotos ya editadas.
    for sub in mask.get("intersect") or []:
        sw = mask_weight(sub, h, w, get_ai, get_rango)
        if sw is None:
            return None      # su mapa IA aun se esta calculando
        op = sub.get("op", "intersect")
        if op == "subtract":
            wmap = wmap * (1.0 - sw)
        elif op == "add":
            wmap = np.maximum(wmap, sw)
        else:
            wmap = wmap * sw
    # el refinado va al final: el usuario pinta sobre lo que esta viendo
    wmap = _apply_refine(wmap, mask.get("refine"), h, w)
    return wmap.astype(np.float32)


def mask_weight_base(mask, e, h, w, ai_masks=None):
    """Mapa de peso de una mascara pero en el marco de la foto BASE (h x w,
    antes de la geometria): calcula el mapa en el marco visible y deshace
    recorte -> enderezado -> volteos -> giros. Las zonas que quedaron fuera
    del encuadre no son seleccionables (valen 0). Para el borrado generativo,
    que trabaja sobre la foto original como el corrector."""
    k = int(e.get("rot90", 0)) % 4
    h1, w1 = (w, h) if k % 2 else (h, w)
    ang = float(e.get("straighten", 0.0))
    if ang:
        wr, hr = _inscribed_rect(w1, h1, math.radians(ang))
        hs, ws = max(int(hr), 1), max(int(wr), 1)
        ys = max(int((h1 - hr) / 2.0), 0)
        xs = max(int((w1 - wr) / 2.0), 0)
    else:
        hs, ws = h1, w1
    crop = e.get("crop")
    if crop:
        xa, ya = int(crop[0] * ws), int(crop[1] * hs)
        xb, yb = int(crop[2] * ws), int(crop[3] * hs)
        if xb - xa < 8 or yb - ya < 8:
            crop = None
    hc, wc = (yb - ya, xb - xa) if crop else (hs, ws)

    def get_ai(kind):
        m0 = ai_source_map(ai_masks, kind)
        return None if m0 is None else transform_ai_map(m0, e, hc, wc)

    wmap = mask_weight(mask, hc, wc, get_ai)
    if wmap is None:
        return None
    if crop:
        full = np.zeros((hs, ws), np.float32)
        full[ya:yb, xa:xb] = wmap
        wmap = full
    if ang:
        full = np.zeros((h1, w1), np.float32)
        full[ys:ys + hs, xs:xs + ws] = wmap
        m = cv2.getRotationMatrix2D((w1 / 2.0, h1 / 2.0), -ang, 1.0)
        wmap = cv2.warpAffine(full, m, (w1, h1), flags=cv2.INTER_LINEAR,
                              borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)
    if e.get("flip_v"):
        wmap = wmap[::-1]
    if e.get("flip_h"):
        wmap = wmap[:, ::-1]
    if k:
        wmap = np.rot90(wmap, k)
    return np.ascontiguousarray(wmap, dtype=np.float32)


def transform_ai_map(map2d, e, h, w):
    """Aplica la misma geometria de la foto al mapa IA y lo escala a h x w."""
    m = _apply_geometry(map2d, e)
    if m.shape[:2] != (h, w):
        m = cv2.resize(m, (w, h), interpolation=cv2.INTER_LINEAR)
    return np.clip(m, 0.0, 1.0)


def ai_source_map(ai_masks, kind):
    """Mapa pre-geometria 0..1 para una mascara IA: "subject" tal cual, y
    "face_<zona>" se construye desde el mapa de etiquetas del retrato."""
    if not ai_masks:
        return None
    if kind.startswith("face_"):
        labels = ai_masks.get("face_labels")
        ids = FACE_PART_IDS.get(kind[5:])
        if labels is None or ids is None:
            return None
        m = np.isin(labels, np.array(ids, np.uint8)).astype(np.float32)
        # borde ligeramente suavizado para fusiones naturales
        m = cv2.GaussianBlur(m, (0, 0), max(max(labels.shape) / 800.0, 1.0))
        return np.clip(m, 0.0, 1.0)
    return ai_masks.get(kind)


def _blend_ai_masked(img, e, ai_masks, denoised, faced, base, is_raw=False):
    """IA local por mascara: mezcla el resultado de la IA (ruido / rostros)
    solo en la zona de cada mascara. Va justo despues de la geometria, sobre
    la imagen base, igual que la mezcla global que hace RenderJob."""
    todo = [m for m in (e.get("masks") or [])
            if any((m.get("adjust") or {}).get(k) for k in MASK_AI_KEYS)]
    if not todo:
        return img
    h, w = img.shape[:2]

    def get_ai(kind):
        m0 = ai_source_map(ai_masks, kind)
        return None if m0 is None else transform_ai_map(m0, e, h, w)

    orig = img       # base tras geometria, antes de cualquier mezcla IA
    get_rango = None
    if masks_need_range(todo):
        get_rango = range_getter(mask_source(img, is_raw), h, w)
    den_geo = fac_geo = None
    for m in todo:
        a = m.get("adjust") or {}
        a_den = a.get("ai_denoise", 0.0) / 100.0
        a_fac = a.get("ai_face", 0.0) / 100.0
        if a_den <= 0 and a_fac <= 0:
            continue
        wmap = mask_weight(m, h, w, get_ai, get_rango)
        if wmap is None:
            continue  # mascara IA sin su mapa calculado todavia
        if a_den > 0 and denoised is not None and denoised.shape == base.shape:
            if den_geo is None:
                den_geo = _apply_geometry(denoised, e)
            wc = (wmap * a_den)[..., None]
            img = img * (1.0 - wc) + den_geo * wc
        if a_fac > 0 and faced is not None and faced.shape == base.shape:
            if fac_geo is None:
                fac_geo = _apply_geometry(faced, e)
            # rostros: se suma solo la diferencia, para no deshacer el denoise
            img = np.clip(img + (fac_geo - orig) * (wmap * a_fac)[..., None],
                          0.0, 1.0)
    return img


def _mask_box(wmap, margin=8):
    """Rectangulo donde la mascara pesa algo (con un margen, para que los
    filtros de radio no se noten cortados en el borde).

    Es lo que hace que ajustar una mascara no cueste lo mismo que revelar la
    foto entera: fuera de ese rectangulo el peso es cero y aplicar la receta
    ahi seria calcular para multiplicar por 0. Devuelve None si la mascara
    esta vacia."""
    hit = wmap > 1e-4
    rows = np.flatnonzero(hit.any(axis=1))
    if not rows.size:
        return None
    cols = np.flatnonzero(hit.any(axis=0))
    h, w = wmap.shape
    return (max(int(rows[0]) - margin, 0), min(int(rows[-1]) + 1 + margin, h),
            max(int(cols[0]) - margin, 0), min(int(cols[-1]) + 1 + margin, w))


def mask_has_curve(mask):
    """Si esta mascara trae una curva que de verdad cambia algo.

    Una curva "sin tocar" es la diagonal: entra un tono y sale el mismo. Se
    compara convirtiendo a listas porque los puntos vienen del JSON y podrian
    llegar como tuplas o con enteros donde habia decimales.
    """
    a = mask.get("adjust") or {}
    for k in (MASK_CURVE_KEY,) + MASK_CURVE_CHANNELS:
        puntos = a.get(k)
        if (puntos and len(puntos) >= 2
                and [[float(x), float(y)] for x, y in puntos] != DEFAULT_CURVE):
            return True
    return False


def _mask_curve_edits(a):
    """La curva de una mascara con los nombres del panel general, para
    usar exactamente el mismo calculo (`_build_channel_luts`)."""
    e = {k: float(a.get(k, 0.0) or 0.0)
         for k in ("p_shadows", "p_darks", "p_lights", "p_highlights")}
    e["curve_rgb"] = [list(map(float, q)) for q in
                      (a.get(MASK_CURVE_KEY) or DEFAULT_CURVE)]
    for k in MASK_CURVE_CHANNELS:
        e[k] = [list(map(float, q)) for q in (a.get(k) or DEFAULT_CURVE)]
    return e


def _mask_recipe(sub, wmap, a, region=None, draft=False):
    """Aplica la receta de UNA mascara sobre `sub` (vista de la foto, se
    modifica en el sitio), pesada por `wmap`.

    Mismas formulas que el panel general, para que un ajuste valga lo mismo
    dentro que fuera de una mascara, y cada efecto se mezcla con el peso:
    resultado = foto + (foto_con_el_efecto - foto) * peso.
    `region`: (alto, ancho) de la foto ENTERA, para que Luces y Sombras midan
    sus zonas con el mismo radio que en el panel general.
    `draft`: borrador al arrastrar (se omite la limpieza de ruido)."""
    wc = wmap[..., None]

    # 0. Desenfoque de objetivo: lo primero, sobre la foto tal cual, para
    # que el resto de ajustes de la mascara actuen ya sobre lo desenfocado
    blur = a.get("blur", 0.0) / 100.0
    if blur > 0:
        borroso = _lens_blur(sub, wmap, blur, _lado(sub, region))
        borroso -= sub
        borroso *= wc
        sub += borroso

    # 1. Tono: exposicion, contraste, blancos y negros forman UNA curva, y
    # Luces y Sombras van por zonas (`_local_tones`), igual que arriba. Antes
    # Luces y Sombras de la mascara iban dentro de la curva, canal a canal:
    # el metodo viejo del panel general, el del «gris lavado». Medido en
    # IMG_4212, Sombras +100 en mascara dejaba el sillon azul con la mitad
    # de color (27 frente a 50) y agrisaba la cara.
    tone = {k: a.get(k, 0.0) for k in ("exposure", "contrast", "highlights",
                                       "shadows", "whites", "blacks")}
    # Mapeo tonal: como en el panel general, se suma a Sombras y Luces
    tm = a.get("tone_map", 0.0) / 100.0
    sombras = float(np.clip(tone["shadows"] / 100.0 + 0.65 * tm, -1.0, 1.0))
    luces = float(np.clip(tone["highlights"] / 100.0 - 0.65 * tm, -1.0, 1.0))
    zonas = sombras or luces
    if any(tone.values()) or tm:
        curva = any(tone[k] for k in ("exposure", "contrast", "whites", "blacks"))
        if curva:
            lut = _tone_curve_lut(exposure=tone["exposure"] / EXPOSURE_GAMMA,
                                  contrast=tone["contrast"] / 100.0,
                                  shadows=0.0, highlights=0.0,
                                  whites=tone["whites"] / 100.0,
                                  blacks=tone["blacks"] / 100.0)
            toned = lut[_lut_index(sub)]
        else:
            toned = sub.copy()
        if zonas:
            toned, levante = _local_tones(toned, sombras, luces, region)
            np.clip(toned, 0.0, 1.0, out=toned)
            if sombras > 0 and not draft:
                toned = _shadow_chroma_nr(toned, levante, region)
        toned -= sub
        toned *= wc
        sub += toned

    # 1b. Curva de tonos de la mascara. Va detras de los seis mandos, igual
    # que en el panel general: primero se coloca el tono y despues la curva
    # dibuja sobre lo ya colocado.
    # Completa como la de Revelar: parametrica, RGB, por canal y Luminosidad
    ce = _mask_curve_edits(a)
    luts = _build_channel_luts(ce)
    if luts is not None or ce["curve_lum"] != DEFAULT_CURVE:
        np.clip(sub, 0.0, 1.0, out=sub)
        curved = sub.copy()
        if luts is not None:
            idx = _lut_index(curved)
            for c in range(3):
                curved[..., c] = luts[c][idx[..., c]]
            del idx
        if ce["curve_lum"] != DEFAULT_CURVE:
            curved = _lum_curve(curved, ce["curve_lum"])
        curved -= sub
        curved *= wc
        sub += curved

    # 2. Balance de blancos
    temp = a.get("temperature", 0.0) / 100.0
    tint = a.get("tint", 0.0) / 100.0
    if temp:
        sub[..., 0] *= 1.0 + 0.30 * temp * wmap
        sub[..., 2] *= 1.0 - 0.30 * temp * wmap
    if tint:
        sub[..., 1] *= 1.0 - 0.20 * tint * wmap

    # 3. Neblina: la misma herramienta del panel general, en la zona
    dh = a.get("dehaze", 0.0) / 100.0
    if dh:
        np.clip(sub, 0.0, 1.0, out=sub)
        out = _dehaze(sub.copy(), dh, region)
        out -= sub
        out *= wc
        sub += out

    # 4. Color: saturacion y vitalidad sin salirse de gama, como arriba
    s = a.get("saturation", 0.0) / 100.0
    vib = a.get("vibrance", 0.0) / 100.0
    if s or vib:
        np.clip(sub, 0.0, 1.0, out=sub)
        factor = _sat_factor(sub, s, vib)
        _saturate(sub, np.maximum(1.0 + (factor - 1.0) * wmap, 0.0))

    # 4a. Mezclador de color de la mascara: el mismo del panel general
    hsl = {k: float(a.get(k, 0.0) or 0.0) for k in MASK_HSL_KEYS}
    if any(hsl.values()):
        np.clip(sub, 0.0, 1.0, out=sub)
        e = {"pc_sample": None, "pc_hue": 0.0, "pc_sat": 0.0, "pc_lum": 0.0}
        e.update(hsl)
        mezcla = _apply_hsl(sub.copy(), e, region)
        mezcla -= sub
        mezcla *= wc
        sub += mezcla

    # 4b. Contraste adaptativo: volumen donde la zona esta plana
    ac = a.get("adaptive_contrast", 0.0) / 100.0
    if ac > 0:
        np.clip(sub, 0.0, 1.0, out=sub)
        lum = np.ascontiguousarray(_luminance(sub))
        _add_lum(sub, lum,
                 _local_contrast_delta(lum, ac, _lado(sub, region)) * wmap)

    # 5. Detalle (los mismos filtros del panel Detalle, en la zona)
    clarity = a.get("clarity", 0.0) / 100.0
    if clarity:
        lum = np.ascontiguousarray(_luminance(sub))
        _add_lum(sub, lum, _clarity_delta(lum, clarity, _lado(sub, region)) * wmap)
    tex = a.get("texture", 0.0) / 100.0
    if tex:
        lum = np.ascontiguousarray(_luminance(sub))
        _add_lum(sub, lum, _texture_delta(lum, tex, _lado(sub, region)) * wmap)
    sharp = a.get("sharp_amount", 0.0) / 100.0
    if sharp:
        high = sub - cv2.GaussianBlur(sub, (0, 0), 1.0)
        high *= sharp * 1.2
        high *= wc
        sub += high

    np.clip(sub, 0.0, 1.0, out=sub)


def _apply_masks(img, e, ai_masks=None, region=None, fuente=None):
    """Ajustes locales: cada mascara aplica su receta pesada por su mapa.
    `fuente`: la foto sin ajustes (ver `mask_source`), para las de rango."""
    todo = [m for m in (e.get("masks") or [])
            if any((m.get("adjust") or {}).get(k) for k in MASK_ADJUST_KEYS)
            or mask_has_curve(m)]
    if not todo:
        return img
    h, w = img.shape[:2]
    img = np.ascontiguousarray(img)
    # Sin region, el trozo ES la foto entera. Con ella, las mascaras se
    # calculan al tamano de la foto completa y se recorta el pedazo que
    # toca: sus coordenadas van de 0 a 1 sobre la foto, no sobre el trozo
    gh, gw, oy, ox = region if region else (h, w, 0, 0)

    def get_ai(kind):
        m0 = ai_source_map(ai_masks, kind)
        return None if m0 is None else transform_ai_map(m0, e, gh, gw)

    get_rango = (range_getter(fuente, gh, gw, region) if fuente is not None
                 and masks_need_range(todo) else None)
    for m in todo:
        wmap = mask_weight(m, gh, gw, get_ai, get_rango)
        if wmap is None:
            continue  # mascara IA sin su mapa calculado todavia
        if region:
            wmap = np.ascontiguousarray(wmap[oy:oy + h, ox:ox + w])
        box = _mask_box(wmap)
        if box is None:
            continue  # mascara vacia (invertida sobre si misma, sin trazos...)
        y0, y1, x0, x1 = box
        _mask_recipe(img[y0:y1, x0:x1], wmap[y0:y1, x0:x1],
                     m.get("adjust") or {}, region=(gh, gw),
                     draft=bool(e.get("_draft_skip_detail")))
        a = m.get("adjust") or {}
        if a.get("light_amount"):
            # la luz solo se ve dentro de la mascara (con su degradado)
            img = _light(img, mask_light_edits(a), region, peso=wmap)
    return img


def _profile_hue_gain(img, matices):
    """Saturacion extra por matiz: cuanto se refuerza (o frena) cada pixel
    segun su color. Campanas de 35 grados alrededor de cada matiz pedido;
    los grises y lo casi negro no tienen matiz fiable y se quedan fuera."""
    mx, mn = img.max(-1), img.min(-1)
    hue = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)[..., 0]
    grados = np.arange(361, dtype=np.float32)
    tabla = np.zeros(361, np.float32)
    for centro, cuanto in matices:
        d = np.abs((grados - centro + 180.0) % 360.0 - 180.0)
        tabla += cuanto * np.exp(-(d / 35.0) ** 2)
    gain = tabla[np.clip(hue, 0.0, 360.0).astype(np.int16)]
    gain *= _smoothstep((mx - mn) / 0.10)
    gain *= _smoothstep(mx / 0.08)
    return gain


@_por_franjas
def _apply_profile(img, name, base_lut=None):
    """Interpretacion base del RAW. Todos los perfiles parten de la misma
    curva base (la del Estandar) y le suman su caracter encima, para que
    cambiar de perfil sea una variacion y no un salto de brillo.
    `base_lut`: curva base propia de esta foto (`camera_base_lut`); sin
    ella se usa la fija `PROFILE_BASE_CURVE`."""
    if name == "":
        return img
    recipe = PROFILE_RECIPES.get(name)
    if recipe is None:
        return img
    style, sat, matices = recipe[:3]
    calidez = recipe[3] if len(recipe) > 3 else 0.0

    # base y estilo se componen en una sola tabla: estilo(base(x))
    if base_lut is not None:
        lut = base_lut
    else:
        lut = pchip_lut(PROFILE_BASE_CURVE, LUT_N).astype(np.float32)
    if style is not None:
        slut = pchip_lut(style, LUT_N).astype(np.float32)
        lut = slut[(lut * (LUT_N - 1) + 0.5).astype(np.uint16)]
    # canal a canal, como Camera Raw: no tuerce el tono de la piel.
    # Conservar la proporcion entre canales se probo y la dejaba naranja
    img = lut[_lut_index(img)]

    if name == "bw":
        # mezcla de canales tipo pelicula pancromatica con filtro amarillo
        # suave: el cielo baja un poco y la piel queda luminosa
        lum = img @ np.array([0.34, 0.56, 0.10], np.float32)
        np.clip(lum, 0.0, 1.0, out=lum)
        return np.repeat(lum[..., None], 3, axis=2)

    if sat != 1.0 or matices:
        # al estilo vitalidad: refuerza menos lo ya saturado (cuida la piel
        # y evita que un color intenso se salga de gama)
        lum = _luminance(img)[..., None]
        rango = np.clip((img.max(-1) - img.min(-1)) * 1.5, 0.0, 1.0)
        factor = 1.0 + (sat - 1.0) * (1.0 - rango)
        if matices:
            factor += _profile_hue_gain(img, matices) * (1.0 - 0.5 * rango)
        # img viene de leer la tabla, asi que es nuestro y se puede pisar
        img -= lum
        img *= factor[..., None]
        img += lum
        np.clip(img, 0.0, 1.0, out=img)
    if calidez:
        # mas en los medios que en los extremos: el blanco sigue blanco
        medio = _luminance(img)
        medio = (4.0 * medio * (1.0 - medio))[..., None]
        img *= 1.0 + calidez * medio * np.array([1.0, 0.15, -1.0], np.float32)
        np.clip(img, 0.0, 1.0, out=img)
    return img


def _apply_calibration(img, e):
    """Calibracion de camara: rota/satura los primarios RGB con una matriz
    de mezcla de canales que conserva los blancos, y tine las sombras."""
    prim = [e["cal_red_hue"], e["cal_red_sat"], e["cal_green_hue"],
            e["cal_green_sat"], e["cal_blue_hue"], e["cal_blue_sat"]]
    tint = e["cal_shadow_tint"] / 100.0
    if not (any(prim) or tint):
        return img

    if any(prim):
        cols = []
        for base_hue, hue, sat in ((0.0, prim[0], prim[1]),
                                   (120.0, prim[2], prim[3]),
                                   (240.0, prim[4], prim[5])):
            h = ((base_hue + hue / 100.0 * 30.0) % 360.0) / 360.0
            p = np.array(colorsys.hsv_to_rgb(h, 1.0, 1.0), np.float32)
            # saturacion del primario: -100 casi gris, +100 reforzado
            scale = 1.0 + sat / 100.0 * 0.8
            p = p.mean() + (p - p.mean()) * scale
            cols.append(p)
        m = np.stack(cols, axis=1)  # columnas = primarios nuevos
        rows = m.sum(axis=1, keepdims=True)
        m = m / np.where(np.abs(rows) < 1e-3, 1e-3, rows)  # blanco intacto
        img = np.clip(img @ m.T.astype(np.float32), 0.0, 1.0)

    if tint:
        # matiz de sombras: verde (-) / magenta (+), solo en zonas oscuras
        lum = np.clip(_luminance(img), 0.0, 1.0)
        mask = (1.0 - lum) ** 2 * tint
        img[..., 1] = np.clip(img[..., 1] * (1.0 - 0.25 * mask), 0.0, 1.0)
    return img


def _smoothstep(x):
    t = np.clip(x, 0.0, 1.0)
    # (t*t) * (3 - 2t), en ese orden y reusando arrays: la cuenta es la misma
    out = t * t
    t *= -2.0
    t += 3.0
    out *= t
    return out


def _luz_percibida(img):
    """Claridad como la ve el ojo, en la misma escala que la foto.

    La luminancia de siempre (0,21 R + 0,72 G + 0,07 B) hecha sobre los
    valores de la foto, que ya llevan la curva de pantalla, da a un rojo
    intenso una luz de 0,21: al quitarle el color salia un gris casi negro.
    Hecha en luz lineal y devuelta a la curva, ese rojo vale ~0,5, que es
    el gris que espera el ojo (y el que da Lightroom)."""
    # con OpenCV (2026-12-08): np.power y el producto por la matriz eran el
    # cuello de botella del perfil Autentico (~0,25 s por llamada, 4 por
    # revelado); cv2.pow y cv2.transform hacen lo mismo ~5 veces mas rapido
    x = np.ascontiguousarray(np.clip(img, 0.0, 1.0), dtype=np.float32)
    lin = cv2.pow(x, 2.2)
    y = cv2.transform(lin, np.array([[0.2126, 0.7152, 0.0722]], np.float32))
    np.maximum(y, 0.0, out=y)
    return cv2.pow(y, 1.0 / 2.2)


def _poner_luz(img, antes):
    """Devuelve a cada pixel la claridad percibida que tenia `antes`,
    sin cambiarle el tono ni el color."""
    ahora = _luz_percibida(img)
    g = antes / np.maximum(ahora, 1e-4)
    out = img * np.minimum(g, 4.0)[..., None]
    # lo que se pasa de blanco no se corta canal a canal (torceria el tono):
    # se acerca al gris de su misma luz
    exceso = out.max(-1)
    m = exceso > 1.0
    if m.any():
        y = np.minimum(antes[m], 1.0)[..., None]
        o = out[m]
        t = ((1.0 - y) / np.maximum(o.max(-1, keepdims=True) - y, 1e-4))
        out[m] = y + (o - y) * np.clip(t, 0.0, 1.0)
    return np.clip(out, 0.0, 1.0)


def _apply_hsl(img, e, region=None):
    """Mezclador de color por bandas + color de punto.

    Rehecho (2026-11-15) porque Luminancia era inservible: se hacia subiendo
    o bajando el «valor» HSV pixel a pixel, y
      - el matiz de cada pixel lleva ruido, asi que unos pixeles del cielo
        entraban en «azul» y sus vecinos no: bajar Azul lo llenaba de grano;
      - cualquier piel entraba entera en «naranja»: +100 dejaba las caras
        como mascaras blancas y -100 negras, con el borde recortado;
      - un color ya intenso no podia aclararse (su valor ya era 1) y uno
        palido se quemaba.
    Ahora son tres pasos separados:
      1. QUE pixeles toca cada banda se decide sobre el color SUAVIZADO de
         la foto (sin el ruido), y cuenta cuanto color tiene cada pixel: lo
         palido se mueve poco, lo intenso entero. Sale un mapa continuo.
      2. Matiz gira el color y le devuelve su luz (girar a amarillo ya no
         aclara, ni a azul oscurece).
      3. Saturacion sin salirse de gama y Luminancia como luz de verdad
         (multiplica, con hombro: no quema ni empasta), las dos conservando
         el tono."""
    band_vals = [(e[f"hsl_{b}_h"], e[f"hsl_{b}_s"], e[f"hsl_{b}_l"])
                 for b in HSL_BANDS]
    has_mix = any(v for triple in band_vals for v in triple)
    sample = e.get("pc_sample")
    has_pc = bool(sample) and any((e["pc_hue"], e["pc_sat"], e["pc_lum"]))
    if not (has_mix or has_pc):
        return img

    np.clip(img, 0.0, 1.0, out=img)
    # 1. el mapa: matiz y cantidad de color de la foto sin su ruido
    lado = _lado(img, region)
    # a tamano reducido (la foto entera a ~500 px de lado): reducir ya
    # promedia el ruido, y los mapas son suaves, no necesitan mas
    h, w = img.shape[:2]
    # a ~1000 px y no a 500 (2026-12-08): a 500 un objeto fino de color
    # (tiras de bolsas entre plastico blanco) se mezclaba con lo de al lado,
    # parecia gris y el mezclador apenas lo tocaba
    f = max(1, int(round(lado / 1000.0)))
    small = img if f == 1 else cv2.resize(
        img, (max(w // f, 1), max(h // f, 1)), interpolation=cv2.INTER_AREA)
    guia = cv2.cvtColor(cv2.GaussianBlur(small, (0, 0), 0.7), cv2.COLOR_RGB2HSV)
    hg, sg, vg = guia[..., 0], guia[..., 1], guia[..., 2]
    # grises y casi negros no tienen matiz fiable; y cuanto mas color, mas
    # efecto (una pared crema no es «naranja» igual que una naranja)
    # Medido 2026-12-08 en IMG_3210: con la rampa hasta 0,33 un color
    # medio (sat 0,2) solo recibia el 40 % del efecto, y Rojo -100 quitaba
    # el 64 % del color (Lightroom, casi todo). Ahora lo palido aun se mueve
    # menos que lo intenso, pero desde poco color ya recibe casi todo.
    w_base = _smoothstep((sg - 0.02) / 0.14) * _smoothstep(vg / 0.05)
    lum_guia = np.ascontiguousarray(_luminance(img))

    def parejo(mapa):
        # Una cara no tiene UN color: va del rojizo de la mejilla al
        # amarillento de la frente, y cada pixel caia en una mezcla distinta
        # de bandas -> la piel salia a manchas. El mapa se alisa dentro de
        # cada zona (siguiendo los contornos de la foto, sin derramarse).
        # Antes el radio era el triple y el alisado se comia los objetos de
        # color pequenos (Azul -100 en una prenda: solo -18 %): radio menor
        # y, donde el mapa propio del pixel pide MAS que el alisado, se
        # queda con la media de los dos.
        liso = _guided(lum_guia, mapa, max(2.0, 0.004 * lado), 0.002)
        if liso.shape != mapa.shape:
            return liso
        mas = np.abs(mapa) > np.abs(liso)
        # (2026-12-08) antes era la media de los dos: un objeto pequeno de
        # color (bolsas amarillas entre plastico blanco) se quedaba con la
        # mitad del efecto. Ahora manda su propio mapa
        liso[mas] = 0.2 * liso[mas] + 0.8 * mapa[mas]
        return liso

    dh = np.zeros_like(hg)     # giro de matiz, en grados
    ds = np.zeros_like(hg)     # saturacion, -1..1
    dl = np.zeros_like(hg)     # luminancia, -1..1
    if has_mix:
        # interpolacion alrededor de la rueda: cada pixel mezcla las dos
        # bandas vecinas segun su matiz. Tabla de 361 grados + indexado
        # directo (interpolar por pixel es ~30x mas lento)
        h_idx = np.clip(hg, 0.0, 360.0).astype(np.int16)

        def band_lut(i):
            vals = np.array([bv[i] for bv in band_vals], np.float32) / 100.0
            table = (HSL_BAND_WEIGHTS @ vals).astype(np.float32)
            return table[h_idx]

        if any(bv[0] for bv in band_vals):
            dh += band_lut(0) * 30.0
        if any(bv[1] for bv in band_vals):
            ds += band_lut(1)
        if any(bv[2] for bv in band_vals):
            dl += band_lut(2)

    if has_pc:
        h0 = float(sample[0])
        rng = max(float(e["pc_range"]), 5.0)
        dist = np.abs((hg - h0 + 180.0) % 360.0 - 180.0)
        w = np.exp(-(dist / rng) ** 2)
        dh += (e["pc_hue"] / 100.0 * 180.0) * w
        ds += (e["pc_sat"] / 100.0) * w
        dl += (e["pc_lum"] / 100.0) * w

    # 2. matiz: girar el color y devolverle la luz que tenia
    if dh.any():
        dh *= w_base
        dh = parejo(dh)
        y0 = _luminance(img)
        yp0 = _luz_percibida(img)
        hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
        hsv[..., 0] += dh
        hsv[..., 0] %= 360.0
        img = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)
        img = _set_lum(img, np.clip(_luminance(img), 0.0, 1.0), y0)
        img = _poner_luz(img, yp0)

    # 3. saturacion (sin salirse de gama) y luminancia (luz de verdad)
    if ds.any():
        ds *= w_base
        yp0 = _luz_percibida(img)
        img = _saturate(img, np.maximum(1.0 + parejo(ds), 0.0))
        # quitar color a un rojo o un azul ya no lo oscurece: queda el gris
        # de la claridad que tenia
        img = _poner_luz(img, yp0)
    if dl.any():
        dl *= w_base
        dl = np.clip(parejo(dl), -1.0, 1.0)
        y = np.clip(_luminance(img), 0.0, 1.0)
        # +-100 = cerca de un paso de luz; al aclarar, hombro suave.
        # Se suma solo el CAMBIO del hombro (2026-12-08): antes se pasaba la
        # foto entera por el hombro, y mover cualquier Luminancia bajaba el
        # blanco puro a 89 % y aplastaba todas las luces (ventanas, cielos)
        # aunque no tuvieran ese color. Con dl = 0 ahora no cambia nada
        y2 = (y + _soft_shoulder(y * np.exp(dl * 0.42), 0.70)
              - _soft_shoulder(y, 0.70)).astype(np.float32)
        np.clip(y2, 0.0, 1.0, out=y2)
        img = _set_lum(img, y, y2)
    return img


def detail_geometry(full, edits):
    """La foto entera a resolucion completa, ya recortada y girada."""
    return _apply_geometry(full, {**DEFAULT_EDITS, **edits})


def detail_stats(geo, edits, is_raw=False, camera=None, base=None):
    """Medidas que solo tienen sentido mirando la foto ENTERA.

    Dos pasos del revelado no son locales: el arreglo automatico de
    exposicion y el mapeo tonal miran el brillo medio de toda la foto para
    decidir cuanto levantarla. Si cada trozo se midiera a si mismo, no
    pegarian entre ellos. Se calcula una vez, sobre la foto reducida (son
    promedios: no hace falta la resolucion completa), y se le pasa a cada
    trozo. Devuelve un diccionario para `apply_edits(stats=...)`.
    `camera` / `base`: tonos de la camara y la foto sin recortar, para la
    curva base de camara (ver `camera_base_lut`)."""
    e = {**DEFAULT_EDITS, **edits}
    img = geo
    out = {}
    profile = PROFILE_ALIASES.get(e.get("profile", "standard"),
                                  e.get("profile", "standard"))
    if is_raw and profile != RAW_PROFILE:
        # igual que en apply_edits: exposicion y curva fija tipo Camera Raw
        from photoraw import luz
        medios = 1.0
        if profile in PROFILE_AUTO_EV:
            out["auto_ev"] = auto_ev_perfil(img, profile)
            medios = 2.0 ** out["auto_ev"]
        img = luz.revelar(img, None, 2.0 ** e["exposure"], medios)
        img = _apply_profile(img, profile)
    if e.get("dehaze", 0.0):
        # el color de la neblina se mide en la foto entera: un trozo suelto
        # (la vista 1:1) no sabe donde esta lo mas velado
        out["airlight"] = airlight(_apply_calibration(img, e))
    return out


# Margen que se revela de mas alrededor del trozo y luego se tira. Los filtros
# de radio (claridad mira a 30 px, enfoque, ruido) necesitan ver mas alla del
# borde; sin esto se notaria una linea justo donde acaba el trozo.
DETAIL_MARGIN = 64


def render_detail(geo, edits, box, is_raw=False, ai_masks=None,
                  stats=None, should_stop=None, margin=DETAIL_MARGIN,
                  wb_color=None):
    """Revela a resolucion completa SOLO el trozo que se esta mirando.

    `geo` es la foto completa ya pasada por `detail_geometry`, y `box` es el
    rectangulo visible (x0, y0, x1, y1) en coordenadas 0..1 sobre ella. Se
    revela ese trozo con un margen extra que se descarta al final.

    Devuelve (imagen uint8 del trozo, (x0, y0, x1, y1) en pixeles de `geo`),
    o None si el rectangulo se queda en nada."""
    gh, gw = geo.shape[:2]
    x0 = int(np.clip(box[0], 0.0, 1.0) * gw)
    y0 = int(np.clip(box[1], 0.0, 1.0) * gh)
    x1 = int(np.ceil(np.clip(box[2], 0.0, 1.0) * gw))
    y1 = int(np.ceil(np.clip(box[3], 0.0, 1.0) * gh))
    if x1 - x0 < 8 or y1 - y0 < 8:
        return None
    # trozo ampliado con el margen (recortado contra los bordes de la foto)
    mx0, my0 = max(x0 - margin, 0), max(y0 - margin, 0)
    mx1, my1 = min(x1 + margin, gw), min(y1 + margin, gh)
    sub = np.ascontiguousarray(geo[my0:my1, mx0:mx1])

    out = apply_edits(sub, edits, ai_masks=ai_masks, is_raw=is_raw,
                      should_stop=should_stop, region=(gh, gw, my0, mx0),
                      stats=stats, wb_color=wb_color)
    # fuera el margen: se revelo solo para que los filtros vieran el entorno
    out = out[y0 - my0:y0 - my0 + (y1 - y0), x0 - mx0:x0 - mx0 + (x1 - x0)]
    return np.ascontiguousarray(out), (x0, y0, x1, y1)


class Stale(Exception):
    """Este revelado ya no vale: mientras se calculaba, has vuelto a mover
    algo y hay uno mas nuevo esperando."""


def _check(stop):
    """Punto de control: suelta el trabajo si el resultado ya no sirve.

    Un revelado de calidad son varias decimas de segundo (en una foto con
    enfoque, claridad y HSL puestos, mas de un segundo). Sin estos cortes,
    mover un ajuste mientras uno esta en marcha obligaba a esperar a que
    terminase entero... para tirarlo a la basura al llegar, porque ya habia
    quedado viejo. Ahora se abandona en el primer control."""
    if stop is not None and stop():
        raise Stale()


_logo_cache = {}


def load_logo(path):
    """El logo como RGBA float32 con el color ya multiplicado por su
    transparencia (asi al reducirlo no salen bordes oscuros). Se guarda en
    memoria mientras el archivo no cambie. None si no se puede leer."""
    import os
    try:
        st = os.stat(path)
    except (OSError, TypeError):
        return None
    clave = (st.st_mtime, st.st_size)
    hit = _logo_cache.get(path)
    if hit and hit[0] == clave:
        return hit[1]
    try:
        im = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_UNCHANGED)
    except Exception:
        im = None
    if im is None:
        return None
    if im.dtype == np.uint16:
        im = (im / 257.0).astype(np.uint8)
    if im.ndim == 2:
        im = cv2.cvtColor(im, cv2.COLOR_GRAY2BGRA)
    elif im.shape[2] == 3:
        im = cv2.cvtColor(im, cv2.COLOR_BGR2BGRA)
    rgba = cv2.cvtColor(im, cv2.COLOR_BGRA2RGBA).astype(np.float32) / 255.0
    rgba[..., :3] *= rgba[..., 3:4]
    _logo_cache[path] = (clave, rgba)
    while len(_logo_cache) > 4:
        _logo_cache.pop(next(iter(_logo_cache)))
    return rgba


def apply_watermark(img, wm, region=None):
    """Pone el logo sobre la foto ya revelada (uint8 RGB). Va lo ultimo de
    todo: ningun ajuste le cambia el color. Con `region` (vista de detalle)
    se coloca respecto a la foto entera y se pinta solo el trozo que cae."""
    if not wm or not wm.get("path"):
        return img
    logo = load_logo(wm["path"])
    if logo is None:
        return img
    h, w = img.shape[:2]
    gh, gw, oy, ox = region if region else (h, w, 0, 0)
    lh, lw = logo.shape[:2]
    tw = max(int(round(float(wm.get("size", 0.2)) * gw)), 2)
    th = max(int(round(lh * tw / lw)), 1)
    rs = cv2.resize(logo, (tw, th), interpolation=(
        cv2.INTER_AREA if tw < lw else cv2.INTER_CUBIC))
    if wm.get("anchor"):
        # pegado a una esquina/borde: el mismo margen en pixeles por los
        # dos lados, con la forma real de ESTA foto (vertical u horizontal)
        fx, fy = wm["anchor"]
        m = float(wm.get("margin", 0.03)) * gw
        cx = (m + tw / 2.0, gw / 2.0, gw - m - tw / 2.0)[int(fx)]
        cy = (m + th / 2.0, gh / 2.0, gh - m - th / 2.0)[int(fy)]
    else:
        cx = float(wm.get("x", 0.5)) * gw
        cy = float(wm.get("y", 0.5)) * gh
    x0 = int(round(cx - tw / 2.0)) - ox
    y0 = int(round(cy - th / 2.0)) - oy
    ax0, ay0 = max(x0, 0), max(y0, 0)
    ax1, ay1 = min(x0 + tw, w), min(y0 + th, h)
    if ax1 <= ax0 or ay1 <= ay0:
        return img
    trozo = np.clip(rs[ay0 - y0:ay1 - y0, ax0 - x0:ax1 - x0], 0.0, 1.0)
    op = min(max(float(wm.get("opacity", 100.0)) / 100.0, 0.0), 1.0)
    a = trozo[..., 3:4] * op
    zona = img[ay0:ay1, ax0:ax1].astype(np.float32)
    img[ay0:ay1, ax0:ax1] = np.clip(
        zona * (1.0 - a) + trozo[..., :3] * (255.0 * op) + 0.5, 0, 255
    ).astype(np.uint8)
    return img


# ---- memoria del revelado hasta las mascaras ----
# Dos entradas: la vista previa rapida (al arrastrar) y la de calidad (al
# soltar) se alternan; con una sola se echarian la una a la otra.
_PREVIA = []
_PREVIA_MAX = 2
_PREVIA_LOCK = threading.Lock()


def _clave_previa(base, e, ai_masks, denoised, faced, is_raw, region, st,
                  wb_color):
    """Lo que decide la imagen justo antes de las mascaras, o None si no
    se debe reutilizar (trozo de la vista de detalle)."""
    if region is not None:
        return None
    import json
    sin = {k: v for k, v in e.items() if k != "masks"}
    masks = e.get("masks") or []
    # las mascaras SI cuentan antes de su turno en dos casos: las de rango
    # miden la foto sin ajustes (`fuente`), y las de ruido / rostros IA se
    # mezclan al principio
    usa_ia = (denoised is not None or faced is not None) and any(
        (m.get("adjust") or {}).get(k) for m in masks for k in MASK_AI_KEYS)
    extra = json.dumps(masks, sort_keys=True, default=str) if usa_ia else ""
    return (id(base), base.shape, id(ai_masks), id(denoised), id(faced),
            bool(is_raw), id(wb_color),
            json.dumps(sin, sort_keys=True, default=str),
            json.dumps(st, sort_keys=True, default=str),
            masks_need_range(masks), extra)


def _previa_get(clave):
    if clave is None:
        return None
    with _PREVIA_LOCK:
        for k, _base, img, fuente in _PREVIA:
            if k == clave:
                return img, fuente
    return None


def _previa_put(clave, base, img, fuente):
    if clave is None:
        return
    with _PREVIA_LOCK:
        _PREVIA[:] = [x for x in _PREVIA if x[0] != clave]
        # se guarda tambien `base`: mientras viva, su id no se reutiliza
        _PREVIA.append((clave, base, img.copy(), fuente))
        del _PREVIA[:-_PREVIA_MAX]


def _antes_de_mascaras(base, e, st, ai_masks, denoised, faced, is_raw,
                       should_stop, region, wb_color):
    """Revelado desde la foto de partida hasta el color de punto, todo lo
    que va antes de las mascaras. Devuelve (img, fuente)."""
    if region is None:
        img = _apply_geometry(base, e)
    else:
        # el trozo ya llega recortado y girado (lo hizo `render_detail` sobre
        # la foto entera). Aqui NO se puede reutilizar la bandera
        # `_skip_geometry`: `transform_ai_map` la leeria y dejaria los mapas
        # de IA sin girar, descuadrados respecto al trozo
        img = np.ascontiguousarray(base)
        if np.may_share_memory(img, base):
            img = img.copy()   # apply_edits pinta encima; nunca sobre la base
    # las mascaras de rango eligen sobre la foto SIN ajustes: se guarda aqui
    fuente = (mask_source(img, is_raw)
              if masks_need_range(e.get("masks"))
              else None)
    if denoised is not None or faced is not None:
        img = _blend_ai_masked(img, e, ai_masks, denoised, faced, base,
                               is_raw=is_raw)
    _check(should_stop)

    # Perfil base y calibracion de camara: primero, definen el punto
    # de partida sobre el que actua todo lo demas
    # Solo se aplica a RAW (JPEGs ya tienen el procesamiento de camara), y
    # con el perfil "RAW" tampoco: ese pide el archivo sin interpretar
    profile = e.get("profile", "standard")
    profile = PROFILE_ALIASES.get(profile, profile)
    tone_exposure = e["exposure"]
    # Balance de blancos en Kelvin: lo primero, sobre la luz del RAW recien
    # revelado, igual que si la camara hubiera disparado con ese balance
    if is_raw:
        # Balance en Kelvin y exposicion, en luz lineal de verdad: el RAW
        # llega con las luces que pasan de blanco guardadas en un hombro
        # (ver `luz`); aqui se deshace, se balancea y expone, y lo que sigue
        # pasando de blanco se acerca a el en curva en vez de cortarse.
        # La exposicion va ANTES de la curva, como en Lightroom (IMG_4187:
        # despues, bajarla en una toma quemada daba un gris liso). Con el
        # perfil "RAW" la exposicion sigue yendo en la curva de tono.
        from photoraw import luz
        m = None
        if wb_color is not None and e.get("wb_temp"):
            m = wb_color.correction(e["wb_temp"], e.get("wb_tint", 0.0))
        ganancia = 1.0
        if profile != RAW_PROFILE and e["exposure"]:
            ganancia = 2.0 ** e["exposure"]
            tone_exposure = 0.0
        medios = 1.0
        if profile in PROFILE_AUTO_EV:
            # exposicion automatica del perfil, medida en la foto ENTERA; sube
            # los medios tonos y deja el blanco donde estaba
            ev = st.get("auto_ev")
            if ev is None:
                ev = auto_ev_perfil(img, profile)
            medios = 2.0 ** ev
        img = _por_franjas(luz.revelar)(img, m, ganancia, medios)
    if is_raw and profile != RAW_PROFILE:
        # Como Camera Raw: una curva FIJA, la misma para todas las fotos.
        # Antes se copiaba el JPEG que la camara mete dentro del RAW
        # (`camera_base_lut`), pero ese JPEG ya viene procesado por zonas y
        # para imitarlo habia que levantar las sombras x8: piel naranja, velo
        # y ruido (IMG_4210 frente a Photoshop, 2026-09-23).
        img = _apply_profile(img, profile)
        if profile in PROFILE_LOOKS:
            img = _look_con_cache(profile, img, region)
    img = _apply_calibration(img, e)
    _check(should_stop)

    # Mapeo tonal adaptativo: comprime el rango dinamico del RAW de forma
    # inteligente, preservando contraste local (como Lightroom / Capture One)
    # (ya no es el Reinhard de antes: ese daba por hecho luz lineal y aqui
    # la foto ya lleva curva, asi que la dejaba oscura y plana. Ahora es lo
    # que promete el nombre: comprime el rango -- abre sombras y recoge
    # luces POR ZONAS, conservando el detalle -- y va junto a Luces/Sombras)
    tm = e.get("tone_map", 0.0) / 100.0

    # Balance de blancos (temperatura / matiz)
    temp = e["temperature"] / 100.0
    tint = e["tint"] / 100.0
    if temp or tint:
        img *= np.array([1.0 + 0.30 * temp,
                         1.0 - 0.20 * tint,
                         1.0 - 0.30 * temp], np.float32)

    # Curva tonal unificada (Lightroom PV2012 style):
    # Los 6 sliders (exposure, contrast, shadows, highlights, whites, blacks)
    # generan UNA sola curva que se aplica como LUT.
    tone_lut = _tone_curve_lut(
        exposure=tone_exposure / EXPOSURE_GAMMA,
        contrast=e["contrast"] / 100.0,    # -1..1
        # Luces y Sombras van aparte, por zonas (ver `_local_tones`)
        shadows=0.0,
        highlights=0.0,
        whites=e["whites"] / 100.0,        # -1..1
        blacks=e["blacks"] / 100.0,        # -1..1
    )
    # la misma curva para los tres canales: se lee la tabla de una pasada en
    # vez de canal a canal (leer `idx[..., c]` va salteado por la memoria)
    img = _leer_lut(img, tone_lut)
    sombras = float(np.clip(e["shadows"] / 100.0 + 0.65 * tm, -1.0, 1.0))
    luces = float(np.clip(e["highlights"] / 100.0 - 0.65 * tm, -1.0, 1.0))
    if sombras or luces:
        img, levante = _local_tones(img, sombras, luces, region)
        np.clip(img, 0.0, 1.0, out=img)
        # en el borrador (arrastrando) se omite, como el resto de la
        # reduccion de ruido: no se aprecia en movimiento y cuesta ~0,25 s
        if sombras > 0 and not e.get("_draft_skip_detail"):
            img = _shadow_chroma_nr(img, levante, region)

    _check(should_stop)

    # Borrar neblina (dehaze)
    dh = e["dehaze"] / 100.0
    if dh:
        img = _dehaze(img, dh, region, st.get("airlight"))

    _check(should_stop)

    # Contraste adaptativo local (CLAHE): mejora el contraste en sombras
    # e iluminaciones sin lavar la imagen general
    ac = e.get("adaptive_contrast", 0.0) / 100.0
    if ac > 0:
        lum = _luminance(img)
        img = _add_lum(img, lum, _local_contrast_delta(lum, ac, _lado(img, region)))

    # Profundidad: la caida de luz del perfil Autentico, a mano. Positiva
    # oscurece bordes y primer plano (la luz se queda en la escena);
    # negativa los aclara
    prof = e.get("depth_light", 0.0) / 100.0
    if prof:
        img = _look_caida(img, 0.6 * prof, region)
        np.clip(img, 0.0, 1.0, out=img)

    _check(should_stop)

    # Curva de tonos (parametrica + puntos + por canal), por indexado directo
    luts = _build_channel_luts(e)
    if luts is not None:
        idx = _lut_index(img)
        for c in range(3):
            img[..., c] = luts[c][idx[..., c]]
        del idx
    if e["curve_lum"] != DEFAULT_CURVE:
        img = _lum_curve(img, e["curve_lum"])

    # Saturacion y vitalidad
    sat = e["saturation"] / 100.0
    vib = e["vibrance"] / 100.0
    if sat or vib:
        img = _saturate(img, _sat_factor(img, sat, vib))

    _check(should_stop)

    # Mezclador HSL y color de punto
    img = _apply_hsl(img, e, region)
    _check(should_stop)
    return img, fuente


def apply_edits(base, edits, ai_masks=None, denoised=None, faced=None,
                is_raw=False, should_stop=None, region=None, stats=None,
                camera=None, wb_color=None, should_stop_pre=None):
    """base: float32 RGB en rango 0..1. Devuelve uint8 RGB listo para mostrar.
    `should_stop_pre`: testigo propio para la parte anterior a las mascaras
    (si no se da, vale `should_stop`). Al pintar una mascara cada vista
    previa nace vieja enseguida, pero esa parte es la misma para la
    siguiente: dejarla terminar y guardarla es lo que hace rapida la
    siguiente. Antes se cortaba siempre y no se veia nada hasta parar.
    `wb_color`: `wb.CameraColor` del RAW, para el balance en Kelvin.
    `camera`: como revelo la camara este RAW (`loader.camera_tones`); si se
    da, la curva base reproduce ese revelado en vez del aclarado automatico.
    `ai_masks`: mapas de segmentacion IA pre-geometria, p. ej. {"subject": m}.
    `denoised` / `faced`: resultados IA pre-geometria (misma forma que base),
    para las mascaras con ruido IA / rostros IA locales.
    `should_stop`: funcion que, si devuelve True, aborta con `Stale`.
    `region`: (alto, ancho, y0, x0) de la foto entera cuando `base` es solo
    un trozo de ella (vista de detalle). El que llama ya le ha aplicado la
    geometria; aqui sirve para que las mascaras caigan donde deben.
    `stats`: medidas tomadas sobre la foto ENTERA (ver `detail_stats`), para
    que un trozo se revele igual que si fuera parte de ella."""
    e = {**DEFAULT_EDITS, **edits}
    st = stats or {}
    # Todo lo anterior a las mascaras no depende de ellas: al pintar o mover
    # un ajuste de mascara se reutiliza en vez de revelar la foto entera
    # otra vez (con muchos ajustes, ~0,6 s de cada vista previa)
    clave = _clave_previa(base, e, ai_masks, denoised, faced, is_raw,
                          region, st, wb_color)
    hit = _previa_get(clave)
    if hit is not None:
        img, fuente = hit[0].copy(), hit[1]
    else:
        img, fuente = _antes_de_mascaras(
            base, e, st, ai_masks, denoised, faced, is_raw,
            should_stop_pre if should_stop_pre is not None else should_stop,
            region, wb_color)
        _previa_put(clave, base, img, fuente)

    # Mascaras con ajustes locales (degradados, pincel, sujeto/fondo IA)
    img = _apply_masks(img, e, ai_masks, region, fuente)
    _check(should_stop)

    # Vista previa de la mascara de enfoque (Alt sobre el deslizador Mascara):
    # blanco = zonas que reciben enfoque, negro = protegidas
    if e.get("_show_mask"):
        img = np.clip(img, 0.0, 1.0)
        mask = _sharpen_mask(img, e["sharp_masking"] / 100.0)
        gray = (mask * 255.0 + 0.5).astype(np.uint8)
        return np.repeat(gray[..., None], 3, axis=2)

    # En el borrador de edicion rapida se omiten los efectos de detalle
    # (ruido, textura, enfoque, grano): no se aprecian mientras se arrastra
    # un ajuste tonal y cuestan la mitad del render. Los creativos SI se
    # calculan siempre: son el efecto que estas mirando, saltarselos haria
    # que la foto cambiara de aspecto al soltar el raton.
    draft = bool(e.get("_draft_skip_detail"))
    if draft:
        img = _apply_creative(img, e, should_stop, region)
        return apply_watermark(
            (np.clip(img, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8),
            e.get("watermark"), region)

    _check(should_stop)

    # Reduccion de ruido (antes del enfoque, como debe ser)
    nl = e["nr_luminance"] / 100.0
    nc = e["nr_color"] / 100.0
    if nl or nc:
        ycc = cv2.cvtColor(img, cv2.COLOR_RGB2YCrCb)
        if nl:
            # bilateral: suaviza el grano conservando los bordes
            ycc[..., 0] = cv2.bilateralFilter(
                ycc[..., 0], 0, 0.03 + nl * 0.22, 2.0 + nl * 3.0)
        if nc:
            _chroma_nr(ycc, nc, region)
        img = np.clip(cv2.cvtColor(ycc, cv2.COLOR_YCrCb2RGB), 0.0, 1.0)

    _check(should_stop)

    # Claridad: contraste local de radio grande, solo en medios tonos
    # (protege sombras y luces puras para no ensuciar negros/blancos, como
    # en Lightroom). Se calcula sobre la luminancia y se aplica por igual a
    # los 3 canales para no generar franjas de color.
    if e["clarity"]:
        lum = _luminance(img)
        img = _add_lum(img, lum, _clarity_delta(
            lum, e["clarity"] / 100.0, _lado(img, region)))

    # Textura (detalle de tamano medio; negativo suaviza)
    if e["texture"]:
        lum = _luminance(img)
        img = _add_lum(img, lum, _texture_delta(
            lum, e["texture"] / 100.0, _lado(img, region)))

    _check(should_stop)

    # Enfoque: cantidad / radio / detalle / mascara
    if e["sharp_amount"]:
        amount = e["sharp_amount"] / 100.0 * 1.2
        sigma = max(float(e["sharp_radius"]), 0.3)
        blur = cv2.GaussianBlur(img, (0, 0), sigma)
        # Detalle bajo = solo bordes fuertes (evita amplificar el ruido fino).
        # El umbral se resta al alto-paso, asi que hay que medirlo contra lo
        # que de verdad mide el detalle fino de una foto: la mitad de los
        # pixeles no llegan a 2 niveles sobre 255. La constante estaba en
        # 0.03 (7,6 niveles): se comia el 89% del enfoque con el Detalle de
        # fabrica y por eso "enfocar" casi no se notaba. A 0.012 el tope son
        # 3 niveles, que sigue frenando el ruido sin borrar la textura.
        detail = e["sharp_detail"] / 100.0
        thr = (1.0 - detail) ** 2 * 0.012
        # Mascara: limita el enfoque a las zonas con bordes
        mask = (_sharpen_mask(img, e["sharp_masking"] / 100.0)
                if e["sharp_masking"] else None)
        img = _enfocar(img, blur, mask, amount, thr)
        del blur

    img = _apply_creative(img, e, should_stop, region)

    img *= 255.0
    img += 0.5
    return apply_watermark(img.astype(np.uint8), e.get("watermark"), region)


# Estado de animo: cada receta es una interpretacion de color completa, del
# tipo que en cine se llama "look". Se define con la ganancia y la gamma de
# cada canal (rojo, verde, azul) mas un empujon de saturacion: la ganancia
# tine sobre todo las luces y la gamma sobre todo los medios y las sombras.
MOOD_RECIPES = {
    "none":     None,
    "warm":     ((1.07, 1.01, 0.93), (0.97, 1.00, 1.05), 1.06),
    "cool":     ((0.94, 1.00, 1.09), (1.05, 1.01, 0.96), 1.02),
    "cine":     ((1.05, 1.00, 0.95), (1.04, 1.00, 0.93), 1.10),
    "sepia":    ((1.10, 1.00, 0.84), (0.95, 1.00, 1.10), 0.45),
    "forest":   ((0.93, 1.04, 0.97), (1.06, 0.96, 1.02), 1.08),
    "sunset":   ((1.12, 0.98, 0.88), (0.94, 1.02, 1.08), 1.12),
    "night":    ((0.92, 0.97, 1.12), (1.10, 1.04, 0.94), 0.88),
}

GLOW_MODES = ("soft_focus", "glow", "orton", "orton_soft")


def _blur_rel(img, sigma, region=None):
    """Difuminado con radio relativo al tamano de la foto.

    Un radio fijo en pixeles daria un efecto distinto en la vista previa que
    en el archivo exportado (que tiene el doble de lado). Aqui 'sigma' es el
    radio a 2200 px de lado y se escala solo, igual que hace el grano."""
    h, w = img.shape[:2]
    gh, gw = region[:2] if region else (h, w)
    s = max(sigma * max(gh, gw) / 2200.0, 0.3)
    return cv2.GaussianBlur(img, (0, 0), s)


def _dramatic(img, e, region):
    """Look dramatico: contraste local fuerte y color contenido.

    Es el 'Dramatico' de Luminar: saca la textura de las nubes, la piedra o
    la piel curtida subiendo el contraste de radio medio y bajando un poco el
    color, que es lo que le da ese aire duro de reportaje."""
    amt = e["dramatic_amount"] / 100.0
    extra = e["dramatic_contrast"] / 100.0
    bright = e["dramatic_brightness"] / 100.0
    sat = e["dramatic_saturation"] / 100.0
    if not (amt or extra or bright or sat):
        return img
    if amt or extra:
        lum = _luminance(img)
        # dos radios: uno amplio que da cuerpo y otro corto que saca textura
        detail = lum - _blur_rel(lum, 24.0, region)
        boost = detail * (amt * 1.1)
        if extra:
            fino = lum - _blur_rel(lum, 6.0, region)
            boost = boost + fino * (extra * 0.9)
        img += boost[..., None]
        if amt:
            # curva en S suave: mas cuerpo sin cerrar los negros del todo
            img += (img - 0.5) * (0.30 * amt)
        np.clip(img, 0.0, 1.0, out=img)
    if bright:
        img += bright * 0.18
        np.clip(img, 0.0, 1.0, out=img)
    # el dramatico desatura por su cuenta; el deslizador lo corrige a gusto
    total_sat = sat - 0.35 * amt
    if total_sat:
        lum = _luminance(img)[..., None]
        img -= lum
        img *= 1.0 + total_sat
        img += lum
        np.clip(img, 0.0, 1.0, out=img)
    return img


def _mood(img, e):
    """Estado de animo: la receta de color elegida, mezclada a gusto."""
    recipe = MOOD_RECIPES.get(e.get("mood_preset", "none"))
    amt = e["mood_amount"] / 100.0
    if recipe is None or amt <= 0:
        return img
    gain, gamma, sat = recipe
    # una tabla por canal: gamma primero (medios y sombras), ganancia despues
    x = np.linspace(0.0, 1.0, LUT_N, dtype=np.float32)
    luts = []
    for c in range(3):
        curva = np.clip(np.power(x, gamma[c]) * gain[c], 0.0, 1.0)
        luts.append((1.0 - amt) * x + amt * curva)   # mezcla con el original
    idx = _lut_index(img)
    for c in range(3):
        img[..., c] = luts[c][idx[..., c]]
    if sat != 1.0:
        s = 1.0 + (sat - 1.0) * amt
        lum = _luminance(img)[..., None]
        img -= lum
        img *= s
        img += lum
        np.clip(img, 0.0, 1.0, out=img)
    return img


def _hue_rgb(deg):
    """Color puro de un tono del circulo cromatico, en RGB 0..1."""
    hsv = np.array([[[deg / 2.0, 255, 255]]], np.uint8)   # OpenCV: 0..179
    rgb = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)[0, 0].astype(np.float32) / 255.0
    return rgb


def _toning(img, e):
    """Virado: un color en las luces y otro en las sombras.

    El virado de toda la vida (sepia en las luces, frio en las sombras). El
    equilibrio mueve la frontera entre lo que cuenta como luz y como sombra."""
    hs = e["tone_hi_sat"] / 100.0
    ss = e["tone_sh_sat"] / 100.0
    if not (hs or ss):
        return img
    lum = np.clip(_luminance(img), 0.0, 1.0)
    bal = np.clip(e["tone_balance"] / 100.0, -0.9, 0.9)
    # el equilibrio desplaza el punto medio: +100 tine mas zona como luz
    pivot = 0.5 - bal * 0.35
    hi_w = np.clip((lum - pivot) / max(1.0 - pivot, 1e-3), 0.0, 1.0) ** 1.5
    sh_w = np.clip((pivot - lum) / max(pivot, 1e-3), 0.0, 1.0) ** 1.5
    # Se suma SOLO la parte de color del tono, no el color entero: restarle su
    # propia luminancia lo deja con media cero, asi tine sin cambiar el brillo
    # ni tapar la foto. (Empujar el pixel hacia el color puro repintaba el
    # tejado de azul solido en vez de virarlo.)
    if hs:
        croma = _hue_rgb(e["tone_hi_hue"])
        croma = croma - float(croma @ np.array([0.2126, 0.7152, 0.0722],
                                               np.float32))
        img += croma * (hi_w * hs * 0.30)[..., None]
    if ss:
        croma = _hue_rgb(e["tone_sh_hue"])
        croma = croma - float(croma @ np.array([0.2126, 0.7152, 0.0722],
                                               np.float32))
        img += croma * (sh_w * ss * 0.30)[..., None]
    np.clip(img, 0.0, 1.0, out=img)
    return img


def _matte(img, e):
    """Mate: negros levantados y luces recogidas, como una copia antigua.

    Es la curva desvaida del papel viejo o del cine en Super 8: el negro deja
    de ser negro y la foto pierde el punto duro."""
    amt = e["matte_amount"] / 100.0
    if amt <= 0:
        return img
    fade = e["matte_fade"] / 100.0
    contrast = e["matte_contrast"] / 100.0
    lift = 0.16 * fade * amt        # suelo nuevo del negro
    roll = 0.06 * amt               # techo, un poco por debajo del blanco
    img *= (1.0 - lift - roll)
    img += lift
    if contrast:
        img += (img - (lift + (1.0 - roll)) * 0.5) * (0.5 * contrast)
    np.clip(img, 0.0, 1.0, out=img)
    return img


def _mystical(img, e, region):
    """Mistico: luz difusa de ensueno que se derrama por la foto.

    Las luces se difuminan y se derraman sobre lo que tienen alrededor. Con
    'Sombras' se controla cuanto invade las zonas oscuras (que es lo que da
    el aire de niebla) y con 'Suavizado' cuanto detalle fino se lima."""
    amt = e["mystical_amount"] / 100.0
    if amt <= 0:
        return img
    shadows = e["mystical_shadows"] / 100.0
    smooth = e["mystical_smooth"] / 100.0
    soft = _blur_rel(img, 26.0, region)
    lum = np.clip(_luminance(img), 0.0, 1.0)
    # por defecto entra sobre todo en las luces; 'Sombras' lo reparte
    peso = (lum ** 1.5) * (1.0 - shadows) + shadows
    peso = (peso * amt)[..., None]
    # mezcla en modo "trama": suma luz sin ensuciar, como un velo luminoso
    img += (1.0 - img) * soft * peso
    if smooth:
        # positivo lima el detalle fino, negativo lo devuelve
        fino = img - _blur_rel(img, 3.0, region)
        img -= fino * (smooth * 0.7)
    np.clip(img, 0.0, 1.0, out=img)
    return img


def _glow(img, e, region):
    """Brillo: los cuatro clasicos del difuminado.

    - Enfoque suave: la foto difuminada por encima, como una media delante
      del objetivo. Suaviza la piel sin perder la forma.
    - Brillo: solo las luces se difuminan y se derraman (halo luminoso).
    - Efecto Orton: la copia nitida y la difuminada multiplicadas — colores
      densos, luces que respiran. El clasico de paisaje.
    - Efecto Orton suave: el mismo con la mano mas ligera."""
    amt = e["glow_amount"] / 100.0
    if amt <= 0:
        return img
    modo = e.get("glow_mode", "orton")
    radio = 6.0 + e["glow_smooth"] / 100.0 * 26.0
    soft = _blur_rel(img, radio, region)
    if modo == "soft_focus":
        img += (soft - img) * (amt * 0.85)
    elif modo == "glow":
        lum = np.clip(_luminance(soft), 0.0, 1.0)
        halo = soft * (lum ** 2)[..., None]
        img += (1.0 - img) * halo * (amt * 0.9)
    else:
        # Orton: multiplicar la nitida por la difuminada oscurece y satura;
        # luego se recupera luz en modo trama para que no se cierre
        fuerza = amt * (0.55 if modo == "orton_soft" else 0.85)
        mult = img * soft
        screen = 1.0 - (1.0 - img) * (1.0 - soft)
        mezcla = mult * 0.5 + screen * 0.5
        img += (mezcla - img) * fuerza
        if modo == "orton":
            lum = _luminance(img)[..., None]
            img -= lum
            img *= 1.0 + 0.15 * amt     # el Orton clasico satura un punto
            img += lum
    np.clip(img, 0.0, 1.0, out=img)
    return img


LIGHT_STYLES = ("bloom", "rays", "halation")


def _blur_ancho(x, sigma):
    """Desenfoque gaussiano grande sin pagar su precio: por encima de 12 px
    se reduce la imagen, se difumina pequena y se vuelve a subir (para un
    halo de luz no hay diferencia visible y va decenas de veces mas rapido)."""
    if sigma <= 12.0:
        return cv2.GaussianBlur(x, (0, 0), max(sigma, 0.3))
    h, w = x.shape[:2]
    q = sigma / 12.0
    pw, ph = max(int(w / q), 4), max(int(h / q), 4)
    peq = cv2.resize(x, (pw, ph), interpolation=cv2.INTER_AREA)
    peq = cv2.GaussianBlur(peq, (0, 0), 12.0)
    return cv2.resize(peq, (w, h), interpolation=cv2.INTER_LINEAR)


def _rayos(foco, grados, largo):
    """Estela de luz: cada punto claro se arrastra hacia donde viaja la luz
    (0 grados = hacia abajo) apagandose poco a poco (caida exponencial).

    Se gira la imagen para que la luz caiga en vertical, se acumula fila a
    fila (cada fila = la de arriba un poco apagada + lo suyo) y se vuelve a
    girar. Antes era un filtro con un nucleo enorme: con rayos largos
    costaba un cuarto de segundo en cada vista previa; asi, milisegundos."""
    h, w = foco.shape[:2]
    lado = int(math.ceil(math.hypot(h, w))) + 2
    M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), -grados, 1.0)
    M[0, 2] += (lado - w) / 2.0
    M[1, 2] += (lado - h) / 2.0
    rot = cv2.warpAffine(foco, M, (lado, lado), flags=cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_CONSTANT)
    a = math.exp(-1.0 / largo)
    acc = np.zeros_like(rot[0])
    for y in range(lado):
        acc *= a
        acc += rot[y] * (1.0 - a)
        rot[y] = acc
    return cv2.warpAffine(rot, cv2.invertAffineTransform(M), (w, h),
                          flags=cv2.INTER_LINEAR)


def _light(img, e, region, peso=None):
    """Luz: resplandor, rayos o halacion que NACEN de las zonas claras de la
    foto (un claro entre los arboles, una ventana, el cielo), en vez de
    pintarlos con mascaras.

    - Resplandor: la luz se abre en un halo amplio a varias escalas, como
      con niebla o con un filtro de difusion.
    - Rayos: la luz se arrastra en una direccion (Dirección), como el sol
      entrando entre ramas con bruma. Los huecos claros hacen los haces.
    - Halación: el brillo rojizo de la pelicula alrededor de las luces.

    Rango decide cuanto de lo claro emite (bajo = solo lo mas brillante),
    Extender hasta donde llega, Calidez su color y Suavizado lo difuminado
    que es el foco de luz. Se calcula a ~640 px y se sube: es luz suave,
    no tiene detalle que perder, y asi va rapido incluso arrastrando.

    `peso`: mapa 0..1 de una mascara. La luz nace de lo claro de toda la
    foto (un rayo puede venir de una ventana de fuera), pero SOLO se ve
    donde la mascara lo deja: asi se "pinta" por donde pasa la luz."""
    amt = e.get("light_amount", 0.0) / 100.0
    if amt <= 0:
        return img
    estilo = e.get("light_style", "bloom")
    rango = e.get("light_range", 50.0) / 100.0
    ext = e.get("light_spread", 50.0) / 100.0
    calidez = e.get("light_warmth", 0.0) / 100.0
    suave = e.get("light_smooth", 50.0) / 100.0
    h, w = img.shape[:2]
    gh, gw = region[:2] if region else (h, w)
    f = min(1.0, 640.0 / max(gh, gw))
    sw, sh = max(int(round(w * f)), 8), max(int(round(h * f)), 8)
    peq = cv2.resize(img, (sw, sh), interpolation=cv2.INTER_AREA)
    lado = max(gh, gw) * f          # lado largo de la foto ENTERA, a escala

    # el foco: lo claro, con un corte suave (Suavizado lo ablanda)
    lum = _luminance(peq)
    umbral = 0.92 - 0.45 * rango
    ancho = 0.04 + 0.20 * suave
    foco = peq * _smoothstep((lum - umbral) / ancho + 0.5)[..., None]
    if suave > 0:
        foco = cv2.GaussianBlur(foco, (0, 0), 0.3 + suave * lado * 0.006)

    if estilo == "rays":
        # arrastre en una direccion con caida exponencial: cada punto claro
        # deja una estela hacia donde "viaja" la luz
        largo = max(lado * (0.08 + 0.55 * ext), 4.0)
        luz = _rayos(np.ascontiguousarray(foco, np.float32),
                     float(e.get("light_direction", 0.0)), largo)
        luz = cv2.GaussianBlur(luz, (0, 0), 0.6 + lado * 0.002)
        luz *= 2.6
    elif estilo == "halation":
        r = lado * (0.004 + 0.02 * ext)
        luz = _blur_ancho(foco, r) * 1.6
        lumz = _luminance(luz)[..., None]
        luz = lumz * np.array([1.0, 0.35, 0.12], np.float32) * 1.8
    else:
        # resplandor: suma de tres escalas, de cerca a lejos
        r = lado * (0.01 + 0.06 * ext)
        luz = (_blur_ancho(foco, r) * 0.5
               + _blur_ancho(foco, r * 2.5) * 0.35
               + _blur_ancho(foco, r * 6.0) * 0.25) * 3.2

    if calidez:
        if calidez > 0:
            tinte = np.array([1.0 + 0.30 * calidez, 1.0 + 0.06 * calidez,
                              1.0 - 0.45 * calidez], np.float32)
        else:
            c_ = -calidez
            tinte = np.array([1.0 - 0.35 * c_, 1.0 - 0.05 * c_,
                              1.0 + 0.30 * c_], np.float32)
        luz = luz * tinte
    luz = cv2.resize(np.clip(luz * amt, 0.0, 1.0), (w, h),
                     interpolation=cv2.INTER_LINEAR)
    if peso is not None:
        luz *= peso[..., None]
    # en modo trama: suma luz sin quemar ni ensuciar los negros
    img = 1.0 - (1.0 - img) * (1.0 - luz)
    np.clip(img, 0.0, 1.0, out=img)
    return img


def _apply_creative(img, e, should_stop=None, region=None):
    """Efectos creativos: los que se VEN mientras los ajustas.

    Van aparte del bloque de detalle porque el borrador rapido tambien los
    calcula: si el grano desapareciera al arrastrar y volviera al soltar, la
    foto cambiaria de aspecto delante de tus ojos."""
    _check(should_stop)
    img = _dramatic(img, e, region)
    _check(should_stop)
    img = _mood(img, e)
    img = _toning(img, e)
    img = _matte(img, e)
    _check(should_stop)
    img = _mystical(img, e, region)
    img = _glow(img, e, region)
    img = _light(img, e, region)
    _check(should_stop)

    # Grano de pelicula: monocromatico, mas fuerte en tonos medios (como el
    # grano real de negativo), deterministico para que no "hierva" al editar
    if e["grain_amount"]:
        h, w = img.shape[:2]
        # tamano de celda relativo a la resolucion: mismo aspecto en la vista
        # previa y en la exportacion a resolucion completa. En la vista de
        # detalle manda el tamano de la foto entera, no el del trozo
        gh, gw = region[:2] if region else (h, w)
        rel = max(gh, gw) / 2200.0
        cell = max((1.0 + e["grain_size"] / 100.0 * 2.5) * rel, 1.0)
        rng = np.random.default_rng(42)
        gh, gw = max(int(h / cell), 8), max(int(w / cell), 8)
        noise = rng.standard_normal((gh, gw)).astype(np.float32)
        softness = (100.0 - e["grain_rough"]) / 100.0
        if softness > 0.05:
            noise = cv2.GaussianBlur(noise, (0, 0), 0.4 + softness * 1.2)
            noise /= max(float(noise.std()), 1e-6)
        noise = cv2.resize(noise, (w, h), interpolation=cv2.INTER_LINEAR)
        lum = _luminance(img)
        mid = np.clip(4.0 * lum * (1.0 - lum), 0.15, 1.0)
        # mismo orden que antes —(k * noise) * mid— para no mover ni un bit:
        # en float32 multiplicar en otro orden puede cambiar el ultimo decimal
        noise *= (e["grain_amount"] / 100.0 * 0.12)
        noise *= mid
        img += noise[..., None]
        np.clip(img, 0.0, 1.0, out=img)

    return img
