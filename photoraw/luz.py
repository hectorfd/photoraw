"""Margen de luces del RAW.

Antes el RAW se abria ya multiplicado por su exposicion base (BaselineExposure
del DNG, 1 EV si no la trae) y RECORTADO a blanco: todo lo que pasaba de 1
se perdia para siempre, aunque el sensor lo hubiera captado bien (IMG_3410:
4,6 % de la foto quemada al abrir y 0 % en el JPEG de la camara). Bajar la
exposicion o las Luces solo daba un gris liso.

Ahora la luz se guarda en la previa con un HOMBRO (`guardar`): hasta
`CODO_GUARDA` (luz lineal) queda tal cual, y lo de arriba se comprime sin
llegar nunca a 1, de modo que cabe hasta ~6 veces el blanco. El motor lo
deshace (`a_luz`), aplica balance y exposicion en luz de verdad y lo vuelve a
pasar a la foto con un hombro mas suave (`a_foto`, codo `CODO_VISTA`), que es
el aspecto por defecto: igual que antes hasta casi blanco, y lo que antes se
quemaba ahora se acerca a blanco en curva conservando su detalle.

Las cuentas van en la curva BT.709 con que revela LibRaw (ver `lens`).
"""
import numpy as np

CODO_GUARDA = 0.5
CODO_VISTA = 0.85

_N = 65536
_g = np.linspace(0.0, 1.0, _N, dtype=np.float64)
_BT709_A_LIN = np.where(_g < 0.081, _g / 4.5, ((_g + 0.099) / 1.099) ** (1 / 0.45))
_LIN_A_BT709 = np.where(_g < 0.018, _g * 4.5, 1.099 * _g ** 0.45 - 0.099)


def _hombro(x, codo):
    """Identidad hasta `codo`; encima se acerca a 1 en curva (pendiente 1 en
    el codo, sin escalon). Nunca llega a 1."""
    alto = 1.0 - codo
    return np.where(x > codo, 1.0 - alto * np.exp(-(np.maximum(x, codo) - codo) / alto), x)


def _hombro_inv(y, codo):
    alto = 1.0 - codo
    y = np.minimum(y, 1.0 - 0.5 / _N)
    return np.where(y > codo,
                    codo - alto * np.log(np.maximum(1.0 - (np.maximum(y, codo) - codo) / alto, 1e-12)),
                    y)


# tabla: valor guardado (BT.709, 0..1) -> luz lineal sin techo
_A_LUZ = _hombro_inv(_BT709_A_LIN, CODO_GUARDA).astype(np.float32)
# tabla: luz lineal 0..1 (ya con el hombro de vista) -> valor BT.709
_A_FOTO = _LIN_A_BT709.astype(np.float32)


def guardar(lin):
    """Luz lineal (float, puede pasar de 1) -> float 0..1 en BT.709, con el
    hombro de guarda. Es lo que devuelve el loader para un RAW."""
    lin = np.maximum(lin, 0.0)
    y = _hombro(lin, CODO_GUARDA)
    return _A_FOTO[(y * (_N - 1) + 0.5).astype(np.uint32)]


def a_luz(img):
    """Foto guardada (float 0..1) -> luz lineal, sin el hombro."""
    idx = np.clip(img, 0.0, 1.0)
    idx *= np.float32(_N - 1)
    idx += np.float32(0.5)
    return _A_LUZ[idx.astype(np.uint32)]


def codo_vista(ev):
    """Al SUBIR la exposicion el hombro empieza antes (hasta 0,6 a +1 EV):
    si no, las luces que ya estaban arriba se queman de golpe."""
    return CODO_VISTA - 0.25 * min(max(ev, 0.0), 1.0)


def a_foto(lin, codo=CODO_VISTA):
    """Luz lineal sin techo -> foto float32 0..1 con el hombro de vista.
    Pisa `lin` (en float32 y solo donde hay luces: es lo que va en cada
    render)."""
    lin = np.asarray(lin, np.float32)
    np.maximum(lin, 0.0, out=lin)
    arriba = lin > codo
    if arriba.any():
        alto = np.float32(1.0 - codo)
        x = lin[arriba]
        x -= np.float32(codo)
        x /= -alto
        np.exp(x, out=x)
        x *= -alto
        x += np.float32(1.0)
        lin[arriba] = x
    lin *= np.float32(_N - 1)
    lin += np.float32(0.5)
    return _A_FOTO[lin.astype(np.uint32)]


# luz (lineal) desde la que `levantar_medios` ya no toca nada. Medido en
# IMG_3210: con 1,0 las ventanas tambien subian, se metian en el hombro y
# Luces -100 solo sacaba un gris sin detalle
BLANCO_MEDIOS = 0.45


def levantar_medios(lin, g):
    """Sube los medios tonos hasta `g` veces SIN mover el blanco: curva
    y = x*g / (1 + (g-1)*x) sobre la luz de cada pixel (conserva el color).
    Lo oscuro sube casi `g`, el blanco (1) se queda en 1 y lo que pasa de
    blanco no se toca. Es la exposicion automatica de los perfiles: subirlo
    todo por igual metia las ventanas en el hombro y luego Luces ya no podia
    sacar su detalle (IMG_3210)."""
    # cuanto sube cada pixel se decide por su canal mas fuerte (mezclado con
    # la luminancia), no solo por la luminancia: con ella un rojo intenso
    # vale 0,2 -- "casi negro" -- y se multiplicaba x3, y con el el ruido de
    # sus canales verde y azul, que en un rojo estan casi vacios: la pared
    # roja salia llena de granitos (IMG_3210). Lo oscuro de verdad sigue
    # subiendo igual
    yl = lin @ np.array([0.2126, 0.7152, 0.0722], np.float32)
    y = 0.5 * yl + 0.5 * lin.max(-1)
    g = np.float32(g)
    b = np.float32(BLANCO_MEDIOS)
    # hasta `b` sube (b se queda en b); de ahi arriba, nada: las luces
    # quedan exactamente como en el perfil Estandar
    y2 = np.where(y < b, y * g / (1.0 + (g - 1.0) * np.clip(y, 0.0, b) / b), y)
    r = (y2 / np.maximum(y, 1e-6)).astype(np.float32)
    lin *= r[..., None]
    return lin


def revelar(img, matriz=None, ganancia=1.0, medios=1.0):
    """Deshace el hombro de guarda, aplica balance (`matriz` 3x3 en luz
    lineal, de `wb.CameraColor.correction`) y exposicion (`ganancia` en luz:
    2**EV) y deja la foto con el hombro de vista. `medios`: subida de medios
    tonos que respeta el blanco (ver `levantar_medios`)."""
    lin = a_luz(img)
    if matriz is not None:
        lin = (lin.reshape(-1, 3) @ np.asarray(matriz, np.float32).T).reshape(img.shape)
    if ganancia != 1.0:
        lin *= np.float32(ganancia)
    if medios != 1.0:
        lin = levantar_medios(lin, medios)
    return a_foto(lin, codo_vista(float(np.log2(ganancia))))
