"""Quitar el fondo al exportar a PNG (logotipos, productos, personas).

Dos maneras:
- "color": el fondo es liso (blanco, negro o de un color), como casi todos
  los logotipos escaneados o fotografiados. Se mide cuanto se parece cada
  pixel al color del fondo y lo que se parece se vuelve transparente. En el
  borde se le quita al pixel la parte de fondo que tenia mezclada; si no, el
  logo queda con un halo blanco al ponerlo sobre un fondo oscuro.
- "ia": el fondo no es liso (una foto). Lo decide la IA de Sujeto.
"""
import cv2
import numpy as np


def color_de_fondo(rgb):
    """El color que mas se repite en el marco de la imagen (uint8 RGB)."""
    h, w = rgb.shape[:2]
    g = max(2, int(min(h, w) * 0.02))
    borde = np.concatenate([rgb[:g].reshape(-1, 3), rgb[-g:].reshape(-1, 3),
                            rgb[:, :g].reshape(-1, 3), rgb[:, -g:].reshape(-1, 3)])
    q = (borde // 16).astype(np.int32)
    cod = q[:, 0] * 256 + q[:, 1] * 16 + q[:, 2]
    moda = np.bincount(cod).argmax()
    return np.median(borde[cod == moda], axis=0).astype(np.uint8)


def _lab(rgb):
    return cv2.cvtColor(rgb.astype(np.float32) / 255.0, cv2.COLOR_RGB2LAB)


def alfa_por_color(rgb, fondo=None, tolerancia=30, suavidad=30, huecos=False):
    """rgb uint8. Devuelve (alfa float32 0..1, color de fondo usado).

    tolerancia 0..100: cuanto puede parecerse al fondo un pixel y aun
    borrarse. suavidad 0..100: ancho del paso de transparente a opaco.
    huecos=False: solo se borra el fondo que toca el marco; el blanco de
    dentro del logo (el hueco de una "o", una cara blanca) se queda."""
    if fondo is None:
        fondo = color_de_fondo(rgb)
    fondo = np.asarray(fondo, np.uint8)
    lab = _lab(rgb)
    ref = _lab(fondo.reshape(1, 1, 3))[0, 0]
    d = np.sqrt(((lab - ref) ** 2).sum(axis=2))
    # el ruido del JPEG hace pixeles sueltos: un poco de mediana los calla
    d = cv2.medianBlur(d.astype(np.float32), 3)
    t0 = 1.0 + tolerancia * 0.5             # distancia de color (Delta E)
    t1 = t0 + 1.0 + suavidad * 0.4
    a = np.clip((d - t0) / (t1 - t0), 0.0, 1.0)
    a = a * a * (3.0 - 2.0 * a)
    if not huecos:
        fondo_mask = (a < 0.5).astype(np.uint8)
        n, lab_cc = cv2.connectedComponents(fondo_mask, connectivity=8)
        toca = np.unique(np.concatenate([lab_cc[0], lab_cc[-1],
                                         lab_cc[:, 0], lab_cc[:, -1]]))
        toca = toca[toca > 0]
        exterior = np.isin(lab_cc, toca).astype(np.uint8)
        # el borde suave alrededor del fondo de fuera tambien cuenta
        exterior = cv2.dilate(exterior, np.ones((5, 5), np.uint8))
        a = np.where(exterior > 0, a, 1.0)
    return a.astype(np.float32), fondo


def alfa_por_ia(rgb):
    """rgb uint8. La mascara de Sujeto con IA como transparencia."""
    from photoraw import masks_ai
    m = masks_ai.subject_mask(rgb.astype(np.float32) / 255.0)
    return np.clip(m, 0.0, 1.0).astype(np.float32)


def limpiar_borde(rgb, alfa, fondo):
    """Quita el color del fondo que se mezclo en los pixeles del borde:
    observado = a * color + (1 - a) * fondo  ->  color = ..."""
    a = alfa[..., None]
    f = np.asarray(fondo, np.float32)
    c = (rgb.astype(np.float32) - (1.0 - a) * f) / np.maximum(a, 0.05)
    c = np.where(a > 0.995, rgb.astype(np.float32), c)
    return np.clip(c + 0.5, 0, 255).astype(np.uint8)


def componer(rgb, alfa, fondo=None):
    """RGBA uint8; si se sabe el color del fondo, el borde va limpio."""
    if fondo is not None:
        rgb = limpiar_borde(rgb, alfa, fondo)
    a8 = np.clip(alfa * 255.0 + 0.5, 0, 255).astype(np.uint8)
    return np.dstack([rgb, a8])


def recortar(rgba, margen=0.02):
    """Quita el espacio transparente de alrededor (deja un margen)."""
    ys, xs = np.nonzero(rgba[..., 3] > 6)
    if len(ys) == 0:
        return rgba
    h, w = rgba.shape[:2]
    m = int(max(h, w) * margen)
    y0, y1 = max(ys.min() - m, 0), min(ys.max() + m + 1, h)
    x0, x1 = max(xs.min() - m, 0), min(xs.max() + m + 1, w)
    return rgba[y0:y1, x0:x1]


def quitar(rgb, cfg, alfa_ia=None):
    """Aplica lo elegido en la ventana de exportar. rgb uint8 -> RGBA uint8."""
    if cfg.get("metodo") == "ia":
        alfa = alfa_ia if alfa_ia is not None else alfa_por_ia(rgb)
        out = componer(rgb, alfa)
    else:
        fondo = cfg.get("color")
        alfa, fondo = alfa_por_color(
            rgb, None if fondo is None else np.array(fondo, np.uint8),
            cfg.get("tolerancia", 30), cfg.get("suavidad", 30),
            cfg.get("huecos", False))
        out = componer(rgb, alfa, fondo)
    if cfg.get("recortar"):
        out = recortar(out)
    return out


# --- Ventana «Quitar fondo»: punto de partida + varita magica ----------------
# Lo que eliges ahi se guarda en los ajustes de la foto (`bg_remove`) y se
# rehace al exportar a resolucion completa. Los clics van en coordenadas
# 0..1 de la foto revelada, asi valen a cualquier tamano.
#   {"base": "nada" | "color" | "ia", "color": [r,g,b] | None,
#    "tolerancia", "suavidad", "huecos", "recortar",
#    "ops": [{"x", "y", "modo": "quitar" | "recuperar", "tol", "contiguo"}]}

def _semilla(rgb, x, y):
    h, w = rgb.shape[:2]
    px = min(max(int(x * w), 0), w - 1)
    py = min(max(int(y * h), 0), h - 1)
    trozo = rgb[max(py - 2, 0):py + 3, max(px - 2, 0):px + 3].reshape(-1, 3)
    return np.median(trozo, axis=0).astype(np.uint8), px, py


def zona_varita(rgb, lab, x, y, tol, contiguo=True):
    """Lo que la varita toma con un clic en (x, y) (0..1): mapa 0..1 de los
    pixeles de color parecido al tocado; con `contiguo`, solo los que estan
    unidos a el (como la varita de Photoshop). Devuelve (mapa, color)."""
    color, px, py = _semilla(rgb, x, y)
    ref = _lab(color.reshape(1, 1, 3))[0, 0]
    d = np.sqrt(((lab - ref) ** 2).sum(axis=2)).astype(np.float32)
    d = cv2.medianBlur(d, 3)
    t0 = 1.0 + tol * 0.5
    t1 = t0 + 2.0 + t0 * 0.35
    m = 1.0 - np.clip((d - t0) / (t1 - t0), 0.0, 1.0)
    m = m * m * (3.0 - 2.0 * m)
    if contiguo:
        nucleo = (m > 0.5).astype(np.uint8)
        _n, cc = cv2.connectedComponents(nucleo, connectivity=8)
        etiqueta = cc[py, px]
        if etiqueta == 0:
            return np.zeros_like(m), color
        dentro = (cc == etiqueta).astype(np.uint8)
        r = max(2, int(max(rgb.shape[:2]) / 600))
        dentro = cv2.dilate(dentro, np.ones((2 * r + 1, 2 * r + 1), np.uint8))
        m = m * dentro
    return m.astype(np.float32), color


def alfa_edicion(rgb, cfg, alfa_ia=None):
    """Transparencia segun la ventana «Quitar fondo». (alfa, color del
    fondo para limpiar el borde o None)."""
    base = cfg.get("base", "nada")
    tol = cfg.get("tolerancia", 30)
    fondo = None
    if base == "color":
        c = cfg.get("color")
        alfa, fondo = alfa_por_color(
            rgb, None if c is None else np.array(c, np.uint8), tol,
            cfg.get("suavidad", 30), cfg.get("huecos", False))
    elif base == "ia":
        alfa = alfa_ia if alfa_ia is not None else alfa_por_ia(rgb)
        alfa = alfa.copy()
    else:
        alfa = np.ones(rgb.shape[:2], np.float32)
    ops = cfg.get("ops") or []
    if ops:
        lab = _lab(rgb)
        for op in ops:
            m, color = zona_varita(rgb, lab, op["x"], op["y"],
                                   op.get("tol", tol), op.get("contiguo", True))
            if op.get("modo") == "recuperar":
                np.maximum(alfa, m, out=alfa)
            else:
                np.minimum(alfa, 1.0 - m, out=alfa)
                if fondo is None:
                    fondo = color
    return alfa, fondo


def necesita_ia(cfg):
    return bool(cfg) and cfg.get("base") == "ia"


def activo(cfg):
    return bool(cfg) and (cfg.get("base", "nada") != "nada" or cfg.get("ops"))


def aplicar_edicion(rgb, cfg, alfa_ia=None, alfa_origen=None):
    """rgb uint8 -> RGBA uint8 con el fondo quitado (y la transparencia que
    ya traia el archivo, si `alfa_origen`)."""
    alfa, fondo = (alfa_edicion(rgb, cfg, alfa_ia) if activo(cfg)
                   else (np.ones(rgb.shape[:2], np.float32), None))
    if alfa_origen is not None:
        # se edito sobre blanco: al borde suave se le quita ese blanco
        rgb = limpiar_borde(rgb, alfa_origen, (255, 255, 255))
        alfa = alfa * alfa_origen
    out = componer(rgb, alfa, fondo)
    if cfg and cfg.get("recortar"):
        out = recortar(out)
    return out


def con_alfa_origen(rgb, alfa_origen):
    """El archivo traia transparencia y se edito sobre blanco: el borde
    semitransparente lleva blanco mezclado. Se le quita y se devuelve RGBA."""
    rgb = limpiar_borde(rgb, alfa_origen, (255, 255, 255))
    return componer(rgb, alfa_origen)
