"""PhotoRAW - editor RAW simple y personalizable."""
import copy
import json
import math
import os
import sys
import threading
from collections import OrderedDict
from pathlib import Path

import cv2
import numpy as np
from PySide6.QtCore import (Qt, QObject, QRunnable, QThreadPool, QTimer,
                            Signal, QSize, QPointF, QRectF, QBuffer,
                            QIODevice, QThread)
from PySide6.QtGui import (QAction, QImage, QPixmap, QIcon, QKeySequence,
                           QColor, QPainter, QShortcut)
from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QLabel, QSlider, QListWidget,
    QListWidgetItem, QVBoxLayout, QHBoxLayout, QGridLayout, QPushButton,
    QFileDialog, QInputDialog, QMessageBox, QScrollArea, QSplitter,
    QProgressDialog, QAbstractItemView, QGroupBox, QSizePolicy, QComboBox,
    QFrame, QGraphicsView, QGraphicsScene, QGraphicsPixmapItem,
    QGraphicsEllipseItem, QGraphicsItem, QProgressBar, QStackedWidget,
    QCheckBox, QMenu, QDialog, QStyledItemDelegate, QStyleOptionViewItem,
    QStyle, QLineEdit,
)
from PySide6.QtGui import QPen, QPolygonF

import qtawesome as qta

from photoraw import (ai, diskcache, engine, face_parse, faces, generative,
                      hardware, hdr, heal, loader, masks_ai, presets, upscale)
from photoraw import ajustes, fondo, wb
from photoraw.edits import EditStore
from photoraw.ui.curve_widget import CurveWidget, HistogramWidget
from photoraw.ui.scopes import VectorscopeWidget
from photoraw.ui.depth_range import DepthRangeWidget
from photoraw.ui.exportar import ExportDialog
from photoraw.ui.fondo_dialog import QuitarFondoDialog

APP_NAME = "PhotoRAW"


def icon(name, color="#d8d8d8"):
    """Icono Material Design en el tono claro del tema."""
    return qta.icon(name, color=color, color_active="#ffffff",
                    color_disabled="#5a5a5a")

class PresetDelegate(QStyledItemDelegate):
    """Fila compacta de preajuste: el nombre en negrita y debajo, en gris y
    en UNA linea, que lleva. Con el resumen entero cada preajuste ocupaba
    seis o siete lineas; el detalle completo esta en el tooltip."""
    ALTO = 46

    def sizeHint(self, option, index):
        return QSize(option.rect.width(), self.ALTO)

    def paint(self, painter, option, index):
        painter.save()
        r = option.rect
        if option.state & QStyle.State_Selected:
            painter.fillRect(r, QColor("#2f5d8a"))
        elif option.state & QStyle.State_MouseOver:
            painter.fillRect(r, QColor("#2a2a2a"))
        painter.setPen(QColor("#2c2c2c"))
        painter.drawLine(r.left(), r.bottom(), r.right(), r.bottom())
        texto = r.adjusted(8, 5, -8, -5)
        f = option.font
        f.setBold(True)
        painter.setFont(f)
        painter.setPen(QColor("#ededed"))
        fm = painter.fontMetrics()
        painter.drawText(texto.left(), texto.top() + fm.ascent(),
                         fm.elidedText(index.data(Qt.DisplayRole) or "",
                                       Qt.ElideRight, texto.width()))
        f.setBold(False)
        f.setPointSizeF(max(f.pointSizeF() - 1.5, 7.0))
        painter.setFont(f)
        painter.setPen(QColor("#8f8f8f"))
        fm2 = painter.fontMetrics()
        resumen = (index.data(Qt.UserRole + 1) or "").replace("Lleva: ", "")
        painter.drawText(texto.left(), texto.bottom() - fm2.descent(),
                         fm2.elidedText(resumen, Qt.ElideRight, texto.width()))
        painter.restore()


# (clave, etiqueta, min, max, escala) agrupados en secciones con divisor
SLIDER_SECTIONS = [
    ("Balance de blancos", [
        ("temperature", "Temperatura", -100, 100, 1.0),
        ("tint",        "Matiz",       -100, 100, 1.0),
    ]),
    ("Tono", [
        ("exposure",    "Exposición",  -300, 300, 100.0, True),
        ("contrast",    "Contraste",   -100, 100, 1.0),
        ("highlights",  "Luces",       -100, 100, 1.0),
        ("shadows",     "Sombras",     -100, 100, 1.0),
        ("whites",      "Blancos",     -100, 100, 1.0),
        ("blacks",      "Negros",      -100, 100, 1.0),
    ]),
    ("Presencia", [
        ("clarity",           "Claridad",         -100, 100, 1.0),
        ("texture",           "Textura",          -100, 100, 1.0),
        ("dehaze",            "Borrar neblina",   -100, 100, 1.0),
        ("tone_map",          "Mapeo tonal",        0, 100, 1.0),
        ("adaptive_contrast", "Contraste adaptativo", 0, 100, 1.0),
        ("depth_light",       "Profundidad",      -100, 100, 1.0),
    ]),
    (None, [
        ("saturation",  "Saturación",  -100, 100, 1.0),
        ("vibrance",    "Vitalidad",   -100, 100, 1.0),
    ]),
]

DETAIL_SECTIONS = [
    ("Enfoque", [
        ("sharp_amount",  "Cantidad",  0, 300, 1.0),
        ("sharp_radius",  "Radio",     5, 30, 10.0),
        ("sharp_detail",  "Detalle",   0, 100, 1.0),
        ("sharp_masking", "Máscara",   0, 100, 1.0),
    ]),
    ("Reducción de ruido", [
        ("nr_luminance", "Luminancia", 0, 100, 1.0),
        ("nr_color",     "Color",      0, 100, 1.0),
    ]),
    ("Reducción de ruido IA", [
        ("ai_denoise", "Intensidad", 0, 100, 1.0),
    ]),
]

FACE_SECTIONS = [
    ("Retoque de rostros IA", [
        ("ai_face", "Intensidad", 0, 100, 1.0),
    ]),
]

# Recetas de color del "Estado de ánimo", en el orden del desplegable
MOOD_OPTIONS = [
    ("Ninguno",           "none"),
    ("Cálido",            "warm"),
    ("Frío",              "cool"),
    ("Cine (naranja y azul)", "cine"),
    ("Sepia",             "sepia"),
    ("Bosque",            "forest"),
    ("Atardecer",         "sunset"),
    ("Nocturno",          "night"),
]

GLOW_OPTIONS = [
    ("Enfoque suave",       "soft_focus"),
    ("Brillo",              "glow"),
    ("Efecto Orton",        "orton"),
    ("Efecto Orton suave",  "orton_soft"),
]

LIGHT_OPTIONS = [
    ("Resplandor", "bloom"),
    ("Rayos de luz", "rays"),
    ("Halación (película)", "halation"),
]

# Efectos creativos, en el mismo orden en que se aplican en el revelado.
# Una fila que empieza por "@combo" es un desplegable en vez de un deslizador.
EFFECT_SECTIONS = [
    ("Dramático", [
        ("dramatic_amount",     "Cantidad",        0, 100, 1.0),
        ("dramatic_contrast",   "Contraste local", 0, 100, 1.0),
        ("dramatic_brightness", "Brillo",       -100, 100, 1.0),
        ("dramatic_saturation", "Saturación",   -100, 100, 1.0),
    ]),
    ("Estado de ánimo", [
        ("@combo", "mood_preset", "Receta", MOOD_OPTIONS),
        ("mood_amount", "Cantidad", 0, 100, 1.0),
    ]),
    ("Virado", [
        ("tone_hi_hue",  "Tono luces",      0, 360, 1.0),
        ("tone_hi_sat",  "Fuerza luces",    0, 100, 1.0),
        ("tone_sh_hue",  "Tono sombras",    0, 360, 1.0),
        ("tone_sh_sat",  "Fuerza sombras",  0, 100, 1.0),
        ("tone_balance", "Equilibrio",   -100, 100, 1.0),
    ]),
    ("Mate", [
        ("matte_amount",   "Cantidad",     0, 100, 1.0),
        ("matte_fade",     "Desvanecido",  0, 100, 1.0),
        ("matte_contrast", "Contraste", -100, 100, 1.0),
    ]),
    ("Místico", [
        ("mystical_amount",  "Cantidad",     0, 100, 1.0),
        ("mystical_shadows", "Sombras",      0, 100, 1.0),
        ("mystical_smooth",  "Suavizado", -100, 100, 1.0),
    ]),
    ("Brillo", [
        ("@combo", "glow_mode", "Tipo", GLOW_OPTIONS),
        ("glow_amount", "Cantidad",  0, 100, 1.0),
        ("glow_smooth", "Suavizado", 0, 100, 1.0),
    ]),
    ("Luz (resplandor y rayos)", [
        ("@combo", "light_style", "Estilo", LIGHT_OPTIONS),
        ("light_amount",    "Cantidad",   0, 100, 1.0),
        ("light_range",     "Rango",      0, 100, 1.0),
        ("light_spread",    "Extender",   0, 100, 1.0),
        ("light_warmth",    "Calidez", -100, 100, 1.0),
        ("light_direction", "Dirección", -90, 90, 1.0),
        ("light_smooth",    "Suavizado",  0, 100, 1.0),
    ]),
    ("Grano de película", [
        ("grain_amount", "Cantidad", 0, 100, 1.0),
        ("grain_size",   "Tamaño",   0, 100, 1.0),
        ("grain_rough",  "Aspereza", 0, 100, 1.0),
    ]),
]

# Ajustes que actuan solo dentro de la mascara. Mismos rangos y mismas
# formulas que el panel general: un +20 de contraste vale lo mismo dentro
# que fuera.
MASK_SECTIONS = [
    ("Luz", [
        ("exposure",    "Exposición",  -300, 300, 100.0),
        ("contrast",    "Contraste",   -100, 100, 1.0),
        ("highlights",  "Luces",       -100, 100, 1.0),
        ("shadows",     "Sombras",     -100, 100, 1.0),
        ("whites",      "Blancos",     -100, 100, 1.0),
        ("blacks",      "Negros",      -100, 100, 1.0),
        ("tone_map",          "Mapeo tonal",          0, 100, 1.0),
        ("adaptive_contrast", "Contraste adaptativo", 0, 100, 1.0),
    ]),
    ("Color", [
        ("temperature", "Temperatura", -100, 100, 1.0),
        ("tint",        "Matiz",       -100, 100, 1.0),
        ("saturation",  "Saturación",  -100, 100, 1.0),
        ("vibrance",    "Vitalidad",   -100, 100, 1.0),
    ]),
    ("Detalle", [
        ("texture",      "Textura",       -100, 100, 1.0),
        ("clarity",      "Claridad",      -100, 100, 1.0),
        ("dehaze",       "Borrar neblina", -100, 100, 1.0),
        ("sharp_amount", "Enfoque",          0, 150, 1.0),
        ("blur",         "Desenfoque",       0, 100, 1.0),
    ]),
    ("Efecto de luz (resplandor y rayos)", [
        ("@combo", "light_style", "Estilo", LIGHT_OPTIONS),
        ("light_amount",    "Cantidad",    0, 100, 1.0),
        ("light_range",     "Rango",    -100, 100, 1.0),
        ("light_spread",    "Extender", -100, 100, 1.0),
        ("light_warmth",    "Calidez",  -100, 100, 1.0),
        ("light_direction", "Dirección", -90, 90, 1.0),
        ("light_smooth",    "Suavizado", -100, 100, 1.0),
    ]),
    ("IA", [
        ("ai_denoise",  "Ruido IA",       0, 100, 1.0),
        ("ai_face",     "Rostros IA",     0, 100, 1.0),
    ]),
]

MASK_SLIDERS = [row for _title, rows in MASK_SECTIONS for row in rows
                if row[0] != "@combo"]

MASK_TYPE_NAMES = {"linear": "Lineal", "radial": "Radial", "brush": "Pincel",
                   "poly": "Rectángulo", "subject": "Sujeto IA",
                   "background": "Fondo IA", "sky": "Cielo IA",
                   "color_range": "Rango de color",
                   "lum_range": "Rango de luz",
                   "depth": "Rango de profundidad"}

# Mascaras de retrato (face_parse): zonas que se ofrecen en el menu
FACE_PART_NAMES = [("skin", "Piel"), ("hair", "Cabello"), ("brows", "Cejas"),
                   ("eyes", "Ojos"), ("lips", "Labios"), ("teeth", "Dientes")]
FACE_PART_LABELS = dict(FACE_PART_NAMES)

PROFILE_OPTIONS = [
    ("Estándar",           "standard"),
    ("RAW auténtico",      "authentic"),
    ("Vívido",             "vivid"),
    ("Retrato",            "portrait"),
    ("Paisaje",            "landscape"),
    ("RAW (sin perfil)",   "raw"),
    ("Blanco y negro",     "bw"),
]

CAL_SECTIONS = [
    ("Sombras", [
        ("cal_shadow_tint", "Matiz", -100, 100, 1.0),
    ]),
    ("Primario rojo", [
        ("cal_red_hue", "Tono",       -100, 100, 1.0),
        ("cal_red_sat", "Saturación", -100, 100, 1.0),
    ]),
    ("Primario verde", [
        ("cal_green_hue", "Tono",       -100, 100, 1.0),
        ("cal_green_sat", "Saturación", -100, 100, 1.0),
    ]),
    ("Primario azul", [
        ("cal_blue_hue", "Tono",       -100, 100, 1.0),
        ("cal_blue_sat", "Saturación", -100, 100, 1.0),
    ]),
]

# Correccion de lente a mano (engine._lens_manual)
LENS_SECTIONS = [
    ("", [
        ("lens_distortion", "Distorsión",  -100, 100, 1.0),
        ("lens_vignette",   "Viñeteado",   -100, 100, 1.0),
    ]),
    ("Aberración cromática", [
        ("lens_ca_red",  "Rojo / cian",      -100, 100, 1.0),
        ("lens_ca_blue", "Azul / amarillo",  -100, 100, 1.0),
    ]),
]

# Solo los deslizadores: las filas "@combo" (tipo de brillo, receta de color)
# no tienen ni rango ni escala y se sincronizan aparte
SLIDERS = [row for _title, rows in
           SLIDER_SECTIONS + DETAIL_SECTIONS + FACE_SECTIONS + EFFECT_SECTIONS
           + CAL_SECTIONS + LENS_SECTIONS
           for row in rows if row[0] != "@combo"]

# Bandas del mezclador HSL: (clave del motor, etiqueta, color de la muestra)
HSL_BAND_INFO = [
    ("red",     "Rojo",       "#d94f4f"),
    ("orange",  "Naranja",    "#dd8a3e"),
    ("yellow",  "Amarillo",   "#d8c04a"),
    ("green",   "Verde",      "#57b45a"),
    ("aqua",    "Aguamarina", "#4cbfc7"),
    ("blue",    "Azul",       "#5079d9"),
    ("purple",  "Púrpura",    "#9a5cd0"),
    ("magenta", "Magenta",    "#cf58a6"),
]

PC_SLIDERS = [
    ("pc_hue",   "Matiz",      -100, 100, 1.0),
    ("pc_sat",   "Saturación", -100, 100, 1.0),
    ("pc_lum",   "Luminancia", -100, 100, 1.0),
    ("pc_range", "Rango",         5, 100, 1.0),
]

CROP_SLIDERS = [
    # el deslizador de Enderezar no es lineal (ver _straighten_*): la
    # escala 1.0 de aqui no se usa
    ("straighten", "Enderezar", -1000, 1000, 1.0),
]

STRAIGHTEN_MAX = 45.0


def _straighten_from_pos(p):
    """Posicion del deslizador (-1000..1000) -> grados.

    Antes era lineal: ±45 grados en un deslizador de ~200 px, medio grado
    por pixel, y casi siempre se endereza 1-3 grados. Ahora es cubica:
    fina en el centro (de -5 a 5 ocupa casi la mitad del recorrido, unas
    centesimas por pixel) y gruesa en los extremos, donde aun llega a 45."""
    t = p / 1000.0
    return round(math.copysign(STRAIGHTEN_MAX * abs(t) ** 3, t), 2)


def _straighten_to_pos(deg):
    d = max(-STRAIGHTEN_MAX, min(STRAIGHTEN_MAX, float(deg)))
    return int(round(math.copysign((abs(d) / STRAIGHTEN_MAX) ** (1 / 3), d) * 1000))


def _straighten_text(deg):
    return f"{deg:.1f}°".replace(".", ",").replace("-0,0", "0,0")


def level_correction(x1, y1, x2, y2):
    """Giro (grados, como `straighten`) que deja horizontal -- o vertical,
    si se trazo mas de pie que tumbada -- la linea de (x1,y1) a (x2,y2) en
    pixeles de la foto ya enderezada (y hacia abajo). None si es un punto."""
    dx, dy = x2 - x1, y2 - y1
    if math.hypot(dx, dy) < 4:
        return None
    theta = math.degrees(math.atan2(-dy, dx))   # como se ve: antihorario +
    if theta > 90:
        theta -= 180
    elif theta <= -90:
        theta += 180
    if abs(theta) > 45:                          # estructura vertical
        theta -= math.copysign(90.0, theta)
    return -theta

# (etiqueta, valor, para que sirve, explicacion larga del tooltip)
ASPECT_RATIOS = [
    ("Libre",    None,
     "recorta a ojo",
     "Sin proporción fija: el marco toma la forma que quieras."),
    ("Original", "original",
     "la forma de tu cámara",
     "Mantiene la proporción con la que disparaste la foto."),
    ("1 : 1",    1.0,
     "cuadrado · Instagram",
     "Cuadrado: post clásico de Instagram, avatares y portadas de disco."),
    ("5 : 4",    5 / 4,
     "copia 20×25 cm",
     "Horizontal poco alargado. Papel de 20×25 cm y marcos de pared "
     "clásicos; recorta menos que 3:2 al imprimir."),
    ("4 : 3",    4 / 3,
     "móvil · Micro 4/3 · iPad",
     "Horizontal compacto: cámara del móvil, sensores Micro 4/3, "
     "tablets y diapositivas de presentación."),
    ("3 : 2",    3 / 2,
     "réflex · copia 10×15 cm",
     "La proporción del negativo de 35 mm: réflex y mirrorless. Imprime "
     "sin recortar en 10×15, 20×30 y 30×45 cm."),
    ("16 : 9",   16 / 9,
     "pantalla · vídeo · web",
     "Panorámico de pantalla: TV, monitor, YouTube, portadas y cabeceras "
     "de página web."),
    ("4 : 5",    4 / 5,
     "vertical de Instagram",
     "Vertical del feed de Instagram: es el formato que más espacio ocupa "
     "en el móvil sin ser pantalla completa."),
    ("3 : 4",    3 / 4,
     "retrato vertical · 15×20 cm",
     "Vertical de móvil y de Micro 4/3. Papel de 15×20 cm."),
    ("2 : 3",    2 / 3,
     "vertical de réflex · 10×15 cm",
     "El 3:2 girado: retratos y verticales de réflex, copia de 10×15 cm "
     "en vertical."),
    ("9 : 16",   9 / 16,
     "Stories · Reels · TikTok",
     "Pantalla completa del móvil: historias de Instagram, Reels, "
     "TikTok y Shorts."),
]

PARAM_SLIDERS = [
    ("p_highlights", "Iluminaciones", -100, 100, 1.0),
    ("p_lights",     "Claros",        -100, 100, 1.0),
    ("p_darks",      "Oscuros",       -100, 100, 1.0),
    ("p_shadows",    "Sombras",       -100, 100, 1.0),
]

CURVE_CHANNELS = [
    ("curve_rgb", "RGB",   "#e8e8e8"),
    ("curve_r",   "Rojo",  "#e05555"),
    ("curve_g",   "Verde", "#55c060"),
    ("curve_b",   "Azul",  "#5588e0"),
    ("curve_lum", "Luminosidad (sin tocar el color)", "#e8c860"),
]

# curva de la mascara: los mismos canales que en Revelar (la RGB se guarda
# con su nombre de siempre, "curve", para no romper mascaras ya hechas)
MASK_CURVE_CHANNELS = [("curve" if k == "curve_rgb" else k, label, color)
                       for k, label, color in CURVE_CHANNELS]
MASK_PARAM_SLIDERS = [(k, label, lo, hi, sc)
                      for k, label, lo, hi, sc in PARAM_SLIDERS]

# Nombre legible de cada ajuste, para poder ensenar en la ventana de guardado
# QUE se lleva el preajuste en vez de claves internas
EDIT_LABELS = {row[0]: row[1]
               for row in SLIDERS + PARAM_SLIDERS + PC_SLIDERS + CROP_SLIDERS}
EDIT_LABELS.update({key: f"Curva {lab}" for key, lab, _c in CURVE_CHANNELS})
EDIT_LABELS.update({f"hsl_{band}_{c}": f"{lab} ({name})"
                    for band, lab, _col in HSL_BAND_INFO
                    for c, name in (("h", "tono"), ("s", "saturación"),
                                    ("l", "luminancia"))})
EDIT_LABELS.update({
    "mood_preset": "Receta de color", "glow_mode": "Tipo de brillo",
    "light_style": "Estilo de luz",
    "profile": "Perfil", "masks": "Máscaras", "crop": "Recorte",
    "rot90": "Giro", "flip_h": "Volteo horizontal",
    "flip_v": "Volteo vertical", "pc_sample": "Color muestreado",
})

DARK_STYLE = """
QMainWindow, QWidget { background: #232323; color: #d8d8d8; font-size: 13px; }
QToolBar { background: #1b1b1b; border: none; spacing: 6px; padding: 4px; }
QToolButton, QPushButton {
    background: #3a3a3a; color: #e6e6e6; border: 1px solid #4a4a4a;
    border-radius: 4px; padding: 5px 10px;
}
QToolButton:hover, QPushButton:hover { background: #4a4a4a; }
QPushButton:disabled { color: #777; background: #2c2c2c; }
QListWidget { background: #1b1b1b; border: none; }
QListWidget::item { color: #bbb; padding: 2px; }
QListWidget::item:selected { background: #3d6ea5; border-radius: 4px; color: white; }
QSlider::groove:horizontal { height: 4px; background: #4a4a4a; border-radius: 2px; }
QSlider::handle:horizontal {
    background: #d8d8d8; width: 14px; height: 14px;
    margin: -5px 0; border-radius: 7px;
}
QSlider::handle:horizontal:hover { background: #ffffff; }
QGroupBox {
    border: 1px solid #3a3a3a; border-radius: 6px;
    margin-top: 12px; padding-top: 10px; font-weight: bold;
}
QGroupBox::title { subcontrol-origin: margin; left: 10px; }
QScrollArea { border: none; }
QStatusBar { background: #1b1b1b; color: #999; }
QSplitter::handle { background: #1b1b1b; }
"""


class NoWheelSlider(QSlider):
    """Deslizador de ajuste.

    - La rueda del raton no lo mueve: se deja pasar al scroll del panel.
    - Doble clic = vuelve a su valor de fabrica, como en Lightroom. Subes
      contraste a 23, ves que es demasiado, doble clic y a 0 sin tener que
      afinar el arrastre ni acordarte de cuanto habia.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.default_value = 0
        self.setToolTip("Doble clic para restablecer")

    def wheelEvent(self, event):
        event.ignore()

    def mouseDoubleClickEvent(self, event):
        self.setValue(self.default_value)   # valueChanged aplica el cambio
        event.accept()


class NoWheelCombo(QComboBox):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # que el texto mas largo de la lista no ensanche el panel lateral
        # (lo cortaba por la derecha): la caja se estrecha a lo que haya,
        # y la lista desplegada sigue enseñando los nombres enteros
        self.setSizeAdjustPolicy(
            QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.setMinimumContentsLength(8)

    def wheelEvent(self, event):
        event.ignore()


class AspectItemDelegate(QStyledItemDelegate):
    """Fila del desplegable: la proporción a la izquierda y para qué sirve,
    en gris, a la derecha."""

    PAD = 10
    GAP = 18

    def paint(self, painter, option, index):
        opt = QStyleOptionViewItem(option)
        self.initStyleOption(opt, index)
        name, use = opt.text, index.data(Qt.UserRole + 1) or ""
        opt.text = ""
        style = opt.widget.style() if opt.widget else QApplication.style()
        style.drawControl(QStyle.CE_ItemViewItem, opt, painter, opt.widget)

        rect = opt.rect.adjusted(self.PAD, 0, -self.PAD, 0)
        fm = opt.fontMetrics
        painter.save()
        painter.setPen(QColor("#e8e8e8"))
        painter.drawText(rect, Qt.AlignLeft | Qt.AlignVCenter, name)
        if use:
            free = rect.width() - fm.horizontalAdvance(name) - self.GAP
            if free > 20:
                painter.setPen(QColor("#909090"))
                painter.drawText(rect, Qt.AlignRight | Qt.AlignVCenter,
                                 fm.elidedText(use, Qt.ElideRight, free))
        painter.restore()

    def sizeHint(self, option, index):
        size = super().sizeHint(option, index)
        fm = option.fontMetrics
        use = index.data(Qt.UserRole + 1) or ""
        width = (fm.horizontalAdvance(index.data(Qt.DisplayRole) or "")
                 + fm.horizontalAdvance(use) + self.GAP + 2 * self.PAD)
        return QSize(max(size.width(), width), max(size.height(), 26))


# matiz central (grados) de cada banda del mezclador HSL
BAND_HUES = dict(zip(engine.HSL_BANDS, engine.HSL_CENTERS))


def hue_color(h, s=0.85, v=0.85):
    """Color CSS a partir de un matiz en grados (con vuelta a la rueda)."""
    return QColor.fromHsvF((h % 360.0) / 360.0, s, v).name()


def set_slider_gradient(slider, colors):
    """Pinta la pista del deslizador con un degradado que orienta el ajuste;
    con None vuelve a la pista neutra."""
    if not colors:
        slider.setStyleSheet("")
        return
    n = max(len(colors) - 1, 1)
    stops = ", ".join(f"stop:{i / n:.4f} {c}" for i, c in enumerate(colors))
    slider.setStyleSheet(
        "QSlider::groove:horizontal { height: 6px; border-radius: 3px;"
        " background: qlineargradient(x1:0, y1:0, x2:1, y2:0, " + stops + "); }")


def np_to_qimage(arr):
    h, w = arr.shape[:2]
    return QImage(arr.data, w, h, w * 3, QImage.Format_RGB888).copy()


class Signals(QObject):
    thumb_ready = Signal(str, QImage)
    edited_thumb_ready = Signal(str, QImage)
    preview_ready = Signal(str, int, QImage, object)
    # vista Antes | Despues: ruta, clave del encuadre y la foto sin editar
    before_ready = Signal(str, object, QImage)
    # vista de detalle: ruta, gen, imagen del trozo y (x0, y0, ancho, alto)
    # de la foto completa en la que encaja
    detail_ready = Signal(str, int, QImage, object)
    detail_done = Signal()
    render_done = Signal()
    base_ready = Signal(str)
    ai_ready = Signal(str)
    ai_status = Signal(str)
    face_ready = Signal(str)
    heal_ready = Signal(str)
    erase_ready = Signal(str)
    mask_ai_ready = Signal(str)
    face_parse_ready = Signal(str)
    ai_full_ready = Signal(str)


class BusyChip(QWidget):
    """Pildora flotante sobre el visor con un aro girando y el estado del
    trabajo en curso (con porcentaje cuando se conoce), estilo Lightroom.

    A la derecha lleva una ✕ para detener el trabajo: es el unico sitio de
    la pildora que responde al raton, el resto de los clics siguen su camino
    hacia la foto."""

    cancelled = Signal()

    X_SIZE = 22   # lado del cuadro sensible de la ✕
    X_PAD = 8     # separacion con el borde derecho

    def __init__(self, parent):
        super().__init__(parent)
        self.setMouseTracking(True)   # para iluminar la ✕ al pasar por encima
        self.setToolTip("Detener el trabajo de IA (Esc)")
        self._angle = 0
        self._text = ""
        self._hover_x = False
        self._timer = QTimer(self)
        self._timer.setInterval(40)
        self._timer.timeout.connect(self._tick)
        self.hide()

    def _tick(self):
        self._angle = (self._angle + 10) % 360
        self._reposition()
        self.update()

    def show_text(self, text):
        self._text = text
        w = self.fontMetrics().horizontalAdvance(text) + 56 + self.X_SIZE + self.X_PAD
        self.setFixedSize(max(w, 160), 34)
        self._reposition()
        if not self.isVisible():
            self.show()
            self._timer.start()
        self.raise_()
        self.update()

    def hide_chip(self):
        self._timer.stop()
        self._hover_x = False
        self.unsetCursor()
        self.hide()

    def _reposition(self):
        p = self.parentWidget()
        if p is not None:
            self.move((p.width() - self.width()) // 2, 14)

    def _x_rect(self):
        return QRectF(self.width() - self.X_SIZE - self.X_PAD,
                      (34 - self.X_SIZE) / 2, self.X_SIZE, self.X_SIZE)

    def mouseMoveEvent(self, event):
        over = self._x_rect().contains(event.position())
        if over != self._hover_x:
            self._hover_x = over
            if over:
                self.setCursor(Qt.PointingHandCursor)
            else:
                self.unsetCursor()
            self.update()
        event.ignore()

    def leaveEvent(self, _event):
        if self._hover_x:
            self._hover_x = False
            self.unsetCursor()
            self.update()

    def mousePressEvent(self, event):
        if self._x_rect().contains(event.position()):
            self.cancelled.emit()
            event.accept()
        else:
            event.ignore()   # clic en la pildora: que lo reciba la foto

    def paintEvent(self, _event):
        pt = QPainter(self)
        pt.setRenderHint(QPainter.Antialiasing)
        pt.setPen(Qt.NoPen)
        pt.setBrush(QColor(24, 24, 24, 215))
        pt.drawRoundedRect(self.rect(), 17, 17)
        pen = QPen(QColor(255, 255, 255, 235), 3)
        pen.setCapStyle(Qt.RoundCap)
        pt.setPen(pen)
        pt.drawArc(QRectF(12, 8, 18, 18), -self._angle * 16, 110 * 16)
        pt.setPen(QColor(235, 235, 235))
        pt.drawText(self.rect().adjusted(40, 0, -(self.X_SIZE + self.X_PAD), 0),
                    Qt.AlignVCenter | Qt.AlignLeft, self._text)
        # boton de parada: circulo tenue (mas marcado al pasar por encima)
        xr = self._x_rect()
        pt.setPen(Qt.NoPen)
        pt.setBrush(QColor(255, 255, 255, 46 if self._hover_x else 24))
        pt.drawEllipse(xr)
        pen = QPen(QColor(255, 255, 255, 255 if self._hover_x else 190), 2)
        pen.setCapStyle(Qt.RoundCap)
        pt.setPen(pen)
        c = xr.adjusted(6.5, 6.5, -6.5, -6.5)
        pt.drawLine(c.topLeft(), c.bottomRight())
        pt.drawLine(c.topRight(), c.bottomLeft())
        pt.end()


def _jpeg_bytes(qimage):
    buf = QBuffer()
    buf.open(QIODevice.WriteOnly)
    qimage.save(buf, "JPG", 88)
    return bytes(buf.data())


class ThumbJob(QRunnable):
    """Genera miniaturas de todas las fotos de la carpeta en segundo plano.

    Dos pasadas. Primero la de la camara de cada foto (rapida). Despues,
    para las fotos EDITADAS, la del revelado: se lee del disco si ya se hizo
    con esos mismos ajustes, y si no se revela en pequeno, de una en una y
    con prioridad baja, para no frenar lo que estes haciendo. Antes la del
    revelado solo existia en memoria y al abrir la carpeta las editadas se
    veian como salieron de la camara hasta pulsar en cada una.
    `edited`: {ruta: ajustes guardados} de las fotos con edicion."""

    def __init__(self, files, signals, cancel_flag, edited=None):
        super().__init__()
        self.files = files
        self.signals = signals
        self.cancel_flag = cancel_flag
        self.edited = edited or {}

    def run(self):
        for path in self.files:
            if self.cancel_flag["stop"]:
                return
            img = QImage()
            data = diskcache.thumb_jpeg(path)  # con cache en disco
            if data:
                img = QImage.fromData(data)
                if not img.isNull():
                    img = img.scaled(320, 320, Qt.KeepAspectRatio, Qt.SmoothTransformation)
            self.signals.thumb_ready.emit(str(path), img)
            edits = self.edited.get(str(path))
            if edits:
                data = diskcache.load_edited_thumb(path, edits)
                if data:
                    self.signals.edited_thumb_ready.emit(
                        str(path), QImage.fromData(data))
        faltan = [p for p in self.files if self.edited.get(str(p))
                  and diskcache.load_edited_thumb(p, self.edited[str(p)]) is None]
        if not faltan:
            return
        QThread.currentThread().setPriority(QThread.LowestPriority)
        for path in faltan:
            if self.cancel_flag["stop"]:
                return
            edits = self.edited[str(path)]
            try:
                base = loader.load_preview(path, max_side=640)
                full = engine.full_edits(edits)
                out = engine.apply_edits(
                    base, full, is_raw=loader.is_raw(path),
                    camera=loader.camera_tones(path),
                    wb_color=wb.camera_color(path))
                out = np.ascontiguousarray(out)
                h, w = out.shape[:2]
                img = QImage(out.data, w, h, w * 3,
                             QImage.Format_RGB888).copy()
                img = img.scaled(320, 320, Qt.KeepAspectRatio,
                                 Qt.SmoothTransformation)
                diskcache.save_edited_thumb(path, edits, _jpeg_bytes(img))
                self.signals.edited_thumb_ready.emit(str(path), img)
            except Exception:
                continue   # sin miniatura editada: se queda la de la camara


class DecodeJob(QRunnable):
    """Decodifica el RAW a una vista previa editable."""

    def __init__(self, path, window):
        super().__init__()
        self.path = path
        self.window = window

    def run(self):
        try:
            base = diskcache.load_preview(self.path)
        except Exception:
            base = None
        self.window.on_base_decoded(str(self.path), base)


class RenderJob(QRunnable):
    """Aplica los ajustes a la vista previa.

    Con `cache_tag` el revelado terminado se guarda en el cache de disco y se
    reutiliza: volver a una foto ya revelada pasa de segundos a un pestaneo.
    El tag lo pone la ventana y lleva TODO lo que cambia el resultado (los
    ajustes y que ingredientes de IA entran); la huella del `base` se calcula
    aqui, en el hilo de trabajo, porque son unas decimas sobre 37 MB.
    """

    def __init__(self, path, base, edits, gen, signals, denoised=None,
                 faced=None, ai_masks=None, cache_tag=None, stale=None,
                 stale_pre=None):
        super().__init__()
        # `stale_pre()`: lo mismo pero para la parte anterior a las mascaras
        # (ver `engine.apply_edits(should_stop_pre=...)`)
        self.stale_pre = stale_pre
        self.path = path
        self.base = base
        self.edits = edits
        self.gen = gen
        self.signals = signals
        self.denoised = denoised
        self.faced = faced
        self.ai_masks = ai_masks
        self.cache_tag = cache_tag
        # `stale()` dice si este revelado ya nacio viejo porque has seguido
        # moviendo ajustes; el motor lo consulta y lo suelta a medio hacer
        self.stale = stale

    def run(self):
        try:
            key = None
            if self.cache_tag:
                # rend2: contraste nuevo y curva base de camara (2026-09-22)
                # rend3: curva parametrica sin mesetas (2026-09-23)
                # rend4: ruido de color 25 de fabrica y filtro nuevo
                # rend6: curva base fija medida en Camera Raw (ya no copia el JPEG)
                # rend7: ruido de color 1 de fabrica
                # rend8: Sombras sin fosforescencia + limpieza de color donde levanta
                # rend28: marrones rojizos; Autentico con sombras y caras abiertas; aclarado del Autentico que no trata los rojos como oscuros; Borrar neblina sobre la luz (sin tinte); Autentico con rojos limpios; exposicion automatica que respeta luces, contraste y
                # caida; su mezclador a media resolucion (rapido)
                # de luz; Luminancia del mezclador ya no aplasta los blancos
                key = "rend28-" + diskcache.result_key(self.base, self.cache_tag)
                hit = diskcache.load_result(self.path, key)
                if hit is not None:
                    out = np.ascontiguousarray(hit[0])
                    self.signals.preview_ready.emit(
                        self.path, self.gen, np_to_qimage(out), out)
                    return
            base = self.base
            amount = self.edits.get("ai_denoise", 0.0) / 100.0
            if amount > 0 and self.denoised is not None and self.denoised.shape == base.shape:
                base = base * (1.0 - amount) + self.denoised * amount
            # Rostros: se suma solo la diferencia, para no deshacer el denoise
            f_amount = self.edits.get("ai_face", 0.0) / 100.0
            if f_amount > 0 and self.faced is not None and self.faced.shape == base.shape:
                base = np.clip(base + (self.faced - self.base) * f_amount, 0.0, 1.0)
            out = engine.apply_edits(base, self.edits, ai_masks=self.ai_masks,
                                     denoised=self.denoised, faced=self.faced,
                                     is_raw=loader.is_raw(self.path),
                                     should_stop=self.stale,
                                     should_stop_pre=self.stale_pre,
                                     camera=loader.camera_tones(self.path),
                                     wb_color=wb.camera_color(self.path))
            if key:
                diskcache.save_result(self.path, key, out)
            self.signals.preview_ready.emit(self.path, self.gen, np_to_qimage(out), out)
        except engine.Stale:
            pass   # ya hay uno mas nuevo en camino; este no se pinta
        finally:
            # avisa siempre (incluso si algo falla) para que la fila india
            # de renders no se quede atascada
            self.signals.render_done.emit()


class BeforeJob(QRunnable):
    """Revela la foto SIN editar para la vista Antes | Despues: solo con el
    mismo encuadre (recorte, giro, enderezado) para que las dos mitades
    coincidan punto por punto."""

    def __init__(self, path, base, edits, key, signals):
        super().__init__()
        self.path, self.base, self.edits = path, base, edits
        self.key, self.signals = key, signals

    def run(self):
        try:
            if self.base is None:
                # foto de referencia: se abre aqui, en el hilo de trabajo
                self.base = loader.load_preview(self.path)
            out = engine.apply_edits(self.base, engine.full_edits(self.edits),
                                     is_raw=loader.is_raw(self.path),
                                     camera=loader.camera_tones(self.path),
                                     wb_color=wb.camera_color(self.path))
            self.signals.before_ready.emit(self.path, self.key,
                                           np_to_qimage(out))
        except Exception:
            pass


class DetailJob(QRunnable):
    """Revela a resolucion completa el trozo de foto que se esta mirando.

    La vista previa que se edita tiene el lado mayor limitado (2200 px) y el
    RAW se decodifica a media resolucion: rapido, pero al acercarte estabas
    viendo esa imagen pequena estirada, y por eso el enfoque y el ruido no se
    podian juzgar. Este trabajo abre el archivo entero, revela SOLO el
    rectangulo visible y lo pinta encima. El detalle que ves es real.
    """

    def __init__(self, path, box, edits, gen, window, is_raw):
        super().__init__()
        self.path = path
        self.box = box          # (x0, y0, x1, y1) en 0..1 sobre la foto
        self.edits = edits
        self.gen = gen
        self.window = window
        self.is_raw = is_raw

    def run(self):
        try:
            geo, stats = self.window.detail_source(self.path, self.edits,
                                                   self.is_raw)
            if geo is None or self.window.detail_gen != self.gen:
                return
            got = engine.render_detail(
                geo, self.edits, self.box, is_raw=self.is_raw,
                ai_masks=self.window.mask_ai_cache.get(self.path),
                stats=stats, wb_color=wb.camera_color(self.path),
                should_stop=lambda: self.window.detail_gen != self.gen)
            if got is None:
                return
            out, (x0, y0, x1, y1) = got
            self.window.signals.detail_ready.emit(
                self.path, self.gen, np_to_qimage(out),
                (x0, y0, geo.shape[1], geo.shape[0]))
        except engine.Stale:
            pass   # te has movido: ya viene otro trozo
        except Exception:
            pass   # la vista de detalle es un extra: nunca debe tumbar la app
        finally:
            self.window.signals.detail_done.emit()


class AIJob(QRunnable):
    """Trabajo de IA que se puede detener desde la interfaz.

    Al crearse comparte con la ventana un "testigo" de parada. Cuando el
    usuario pulsa Detener, la ventana lo marca y estrena uno nuevo: los
    trabajos en curso se enteran y abortan en su proximo punto de control
    (cada paso de difusion, cada mosaico, cada zona), y los que se lancen
    despues nacen con el testigo limpio.

    OJO: el corte solo puede ocurrir ENTRE pasos. Una llamada al modelo ya
    en marcha en la GPU no se puede interrumpir desde Python, asi que el
    trabajo puede tardar unos segundos mas en soltarla; la interfaz no
    espera a eso (ver MainWindow.cancel_ai)."""

    def __init__(self, path, base, window):
        super().__init__()
        self.path = path
        self.base = base
        self.window = window
        self.token = window.ai_cancel

    @property
    def cancelled(self):
        return self.token["stop"]

    def status(self, msg):
        self.window.signals.ai_status.emit(msg)

    def progress(self, label, scale=None):
        """Devuelve el progress_cb que pasar al modulo de IA: informa del
        porcentaje y, de paso, aborta el trabajo si se pidio parar."""
        def cb(p):
            if self.token["stop"]:
                raise ai.Cancelled()
            if scale is not None:
                p = scale(p)
            self.status(f"{label}… {min(int(p * 100), 99)} %")
        return cb


class MaskAIJob(AIJob):
    """Segmenta el sujeto (o el cielo, con `kind="sky"`) de la foto para
    las mascaras IA."""

    def __init__(self, path, base, window, kind="subject"):
        super().__init__(path, base, window)
        self.kind = kind

    def run(self):
        kind = self.kind
        if self.cancelled:
            self.window.on_mask_ai_done(str(self.path), None, kind)
            return
        prefijo = {"sky": "sky1-", "depth": "dep1-"}.get(kind, "subj2-")
        key = prefijo + diskcache.result_key(self.base)
        hit = diskcache.load_result(self.path, key)
        if hit is not None:
            self.window.on_mask_ai_done(str(self.path), hit[0], kind)
            return
        try:
            if kind == "sky":
                self.status("Máscara IA: buscando el cielo…")
                result = masks_ai.sky_mask(self.base)
            elif kind == "depth":
                self.status("Máscara IA: calculando la profundidad…")
                result = masks_ai.depth_map(self.base)
            else:
                self.status("Máscara IA: analizando la foto…")
                result = masks_ai.subject_mask(self.base)
            diskcache.save_result(self.path, key, result)
        except ai.Cancelled:
            result = None
            self.status("Máscara IA: detenida")
        except Exception as exc:
            result = None
            self.status(f"Máscara IA: error — {exc}")
        self.window.on_mask_ai_done(str(self.path), result, kind)


class FaceParseJob(AIJob):
    """Divide las caras de la foto en zonas (piel, pelo, labios...) para
    las mascaras de retrato."""

    def run(self):
        if self.cancelled:
            self.window.on_face_parse_done(str(self.path), None)
            return
        key = "fpl3-" + diskcache.result_key(self.base)
        hit = diskcache.load_result(self.path, key)
        if hit is not None:
            self.window.on_face_parse_done(str(self.path), hit[0])
            return
        try:
            self.status("Máscara de retrato: analizando las caras…")
            result = face_parse.parse_labels(self.base)
            diskcache.save_result(self.path, key, result)
        except ai.Cancelled:
            result = None
            self.status("Máscara de retrato: detenida")
        except Exception as exc:
            result = None
            self.status(f"Máscara de retrato: error — {exc}")
        self.window.on_face_parse_done(str(self.path), result)


class AIDenoiseJob(AIJob):
    """Pasa la vista previa por el modelo de IA en la GPU."""

    def run(self):
        if self.cancelled:
            self.window.on_ai_denoised(str(self.path), None)
            return
        key = "den2-" + diskcache.result_key(self.base)
        hit = diskcache.load_result(self.path, key)
        if hit is not None:
            self.window.on_ai_denoised(str(self.path), hit[0])
            return
        try:
            self.status("IA: procesando…")
            result = ai.denoise(self.base, progress_cb=self.progress("Ruido IA"))
            diskcache.save_result(self.path, key, result)
        except ai.Cancelled:
            result = None
            self.status("Ruido IA: detenido")
        except Exception as exc:
            result = None
            self.status(f"IA: error — {exc}")
        self.window.on_ai_denoised(str(self.path), result)


class AIDenoiseFullJob(QRunnable):
    """Repite la reduccion de ruido a resolucion completa, en segundo plano,
    nada mas terminar la vista previa.

    Al exportar hace falta el resultado a resolucion completa (miles de
    mosaicos, minutos en una GPU y bastante mas en CPU) y la vista previa,
    reducida para poder editar a tiempo real, no vale como huella. Antes eso
    se pagaba entero al pulsar Exportar; ahora se adelanta aqui, mientras
    miras la foto o editas otra cosa, para que Exportar encuentre el
    resultado ya en el cache de disco y salga al instante.

    Usa el mismo testigo de parada que el resto de la IA: si pulsas
    Detener, este trabajo se corta igual que los demas."""

    # de uno en uno: pasando por varias fotos se juntaban varios a la vez
    _uno = threading.Lock()

    def __init__(self, path, window):
        super().__init__()
        self.path = Path(path)
        self.window = window
        self.token = window.ai_cancel

    def _sobra(self):
        """Ya no hace falta: Detener, otra foto en pantalla, o exportando
        (la exportacion calcula lo suyo y no debe esperar a este)."""
        return (self.token["stop"]
                or getattr(self.window, "exporting", False)
                or str(self.window.current_path) != str(self.path))

    def run(self):
        while not self._uno.acquire(timeout=0.5):
            if self._sobra():
                self.window.signals.ai_full_ready.emit(str(self.path))
                return
        try:
            self._run()
        finally:
            self._uno.release()

    def _run(self):
        try:
            if self._sobra():
                raise ai.Cancelled()
            base = loader.load_full(self.path)
            key = "den2-" + diskcache.result_key(base)
            if diskcache.load_result(self.path, key) is None:
                def cb(p):
                    if self._sobra():
                        raise ai.Cancelled()
                    self.window.signals.ai_status.emit(
                        f"Preparando exportación de {self.path.name}… "
                        f"{min(int(p * 100), 99)} %")
                result = ai.denoise(base, progress_cb=cb)
                diskcache.save_result(self.path, key, result)
        except Exception:
            pass   # el Cancelled de Detener y cualquier fallo: ya se
                   # calculara de nuevo (y visible) al exportar de verdad
        self.window.signals.ai_full_ready.emit(str(self.path))


class HealJob(AIJob):
    """Rellena con LaMa las zonas pintadas con el pincel corrector."""

    def __init__(self, path, base, strokes, window):
        super().__init__(path, base, window)
        self.strokes = strokes

    def run(self):
        if self.cancelled:
            self.window.on_healed(str(self.path), None, self.strokes)
            return
        # "heal2": desde que el corrector usa LaMa tambien en manchas
        # pequenas, los resultados del relleno clasico guardados no valen
        key = "heal5-" + diskcache.result_key(self.base, self.strokes)
        hit = diskcache.load_result(self.path, key)
        if hit is not None:
            self.window.on_healed(str(self.path), hit[0], self.strokes)
            return
        try:
            self.status("Corrector: borrando…")
            h, w = self.base.shape[:2]
            mask = heal.rasterize_strokes(self.strokes, h, w)
            result = heal.inpaint(self.base, mask,
                                  progress_cb=self.progress("Corrector"))
            # redondeado a 16 bits (= como se guarda): asi la huella de los
            # pasos que parten de la foto corregida no cambia entre sesiones
            result = diskcache.quantize(result)
            diskcache.save_result(self.path, key, result)
        except ai.Cancelled:
            result = None
            self.status("Corrector: detenido")
            # los trazos no llegaron a aplicarse: que no queden guardados
            self.window.heal_undo_request = (str(self.path), self.strokes)
        except Exception as exc:
            result = None
            self.status(f"Corrector: error — {exc}")
        self.window.on_healed(str(self.path), result, self.strokes)


class EraseJob(AIJob):
    """Borrado generativo: reconstruye el fondo con difusion en las zonas
    marcadas. `ops` es la lista de operaciones a aplicar en orden.

    `drop_on_cancel` distingue los dos casos: un borrado recien pedido que
    se detiene debe desaparecer del historial (no llego a hacerse), mientras
    que al re-aplicar borrados ya guardados solo se suspende el calculo, la
    edicion sigue ahi."""

    def __init__(self, path, base, ops, window, drop_on_cancel=False):
        super().__init__(path, base, window)
        self.ops = ops
        self.drop_on_cancel = drop_on_cancel

    def run(self):
        if self.cancelled:
            self._give_up()
            return
        # "erase2": desde que las zonas grandes se difunden a 768 px, los
        # rellenos a 512 guardados quedan invalidados a proposito
        key = "erase3-" + diskcache.result_key(
            self.base, json.dumps(self.ops, sort_keys=True, default=str))
        hit = diskcache.load_result(self.path, key)
        result = self.base
        union = None
        try:
            n = len(self.ops)
            for j, op in enumerate(self.ops):
                h, w = result.shape[:2]
                wmap = generative.decode_map(op["map"], h, w)
                if wmap is None:
                    continue
                union = wmap if union is None else np.maximum(union, wmap)
                if hit is not None:
                    continue  # resultado ya en cache; solo falta la union
                result = generative.erase(
                    result, wmap, seed=int(op.get("seed", 0)),
                    progress_cb=self.progress("Borrado generativo",
                                              lambda p, j=j, n=n: (j + p) / n))
            if hit is not None:
                result = hit[0]
            elif result is not self.base:
                # redondeado a 16 bits (= como se guarda): huella estable
                # para los pasos que parten de la foto borrada
                result = diskcache.quantize(result)
                diskcache.save_result(self.path, key, result)
        except ai.Cancelled:
            self._give_up()
            return
        except Exception as exc:
            result = None
            self.window.signals.ai_status.emit(
                f"Borrado generativo: error — {exc}")
        self.window.on_erased(str(self.path), result, union)

    def _give_up(self):
        """Abandona el borrado: suelta los ~2 GB de VRAM del modelo de
        difusion y, si el borrado era nuevo, pide a la ventana que lo quite
        del historial (lo hara en el hilo de la interfaz)."""
        generative.release_sessions()
        self.status("Borrado generativo: detenido")
        if self.drop_on_cancel:
            self.window.erase_undo_request = (str(self.path), self.ops)
        self.window.on_erased(str(self.path), None, None)


class AIFaceJob(AIJob):
    """Detecta y restaura los rostros de la vista previa en la GPU."""

    def run(self):
        if self.cancelled:
            self.window.on_ai_faces_done(str(self.path), None, 0)
            return
        key = f"fac2-{faces.current_model()}-" + diskcache.result_key(self.base)
        hit = diskcache.load_result(self.path, key)
        if hit is not None:
            arr, n = hit
            # meta=0 es el "aqui no hay caras" guardado (ver mas abajo)
            self.window.on_ai_faces_done(str(self.path),
                                         arr if n else None, n)
            return
        try:
            self.status("IA rostros: procesando…")
            result, n = faces.enhance_faces(self.base)
            if n == 0:
                result = None
                self.status("IA rostros: no se detectaron caras")
                # Guardar tambien que NO hay caras, con un array de mentira y
                # meta=0. Si no, una foto sin gente que tenga el ajuste de
                # rostros guardado vuelve a buscarlas en cada apertura y no
                # apunta nunca el resultado.
                diskcache.save_result(self.path, key,
                                      np.zeros((1, 1, 3), np.uint8), meta=0)
            else:
                diskcache.save_result(self.path, key, result, meta=n)
        except ai.Cancelled:
            result, n = None, 0
            self.status("IA rostros: detenido")
        except Exception as exc:
            result, n = None, 0
            self.status(f"IA rostros: error — {exc}")
        self.window.on_ai_faces_done(str(self.path), result, n)


class AIModelDownloadJob(QRunnable):
    """Descarga el modelo de IA si no esta en el disco."""

    def __init__(self, window):
        super().__init__()
        self.window = window

    def run(self):
        try:
            self.window.signals.ai_status.emit("IA: descargando modelo…")
            ai.download_model(lambda p: self.window.signals.ai_status.emit(
                f"IA: descargando modelo… {p * 100:.0f} %"))
            self.window.signals.ai_status.emit("IA: modelo listo")
        except Exception as exc:
            self.window.signals.ai_status.emit(f"IA: fallo la descarga — {exc}")
        self.window.on_ai_model_downloaded()


class PhotoView(QGraphicsView):
    """Visor con zoom (rueda del ratón), arrastre para desplazarse,
    doble clic para alternar ajuste/100 % y modo pincel corrector."""

    zoomChanged = Signal(float)
    strokesChanged = Signal()
    strokeMoved = Signal()     # el trazo en curso avanzo (velo en vivo)
    colorPicked = Signal(QColor)
    pointPicked = Signal(float, float)   # mismo clic, en 0..1 de la foto
    cropChanged = Signal(list)
    maskDrawn = Signal(str, dict)
    maskDragging = Signal(str, dict)  # mientras dibujas: mascara de mentira
    maskEdited = Signal(bool)  # True mientras se arrastra, False al soltar
    # el raton pasa por la foto (0..1 de la foto) / sale de ella: para leer
    # el color del pixel en el histograma y el vectorscopio
    hoverPoint = Signal(float, float)
    hoverLeft = Signal()
    # nivelar: linea trazada sobre la foto, en pixeles de la foto
    levelDrawn = Signal(float, float, float, float)
    logoMoved = Signal(float, float, bool)   # centro 0..1, ¿sigue arrastrando?

    _HANDLES = ["tl", "t", "tr", "l", "r", "bl", "b", "br"]
    _CURSORS = {"tl": Qt.SizeFDiagCursor, "br": Qt.SizeFDiagCursor,
                "tr": Qt.SizeBDiagCursor, "bl": Qt.SizeBDiagCursor,
                "t": Qt.SizeVerCursor, "b": Qt.SizeVerCursor,
                "l": Qt.SizeHorCursor, "r": Qt.SizeHorCursor,
                "move": Qt.SizeAllCursor}

    def __init__(self):
        super().__init__()
        self._picker_mode = False
        self._mask_draw = None        # "linear" | "radial" mientras se dibuja
        self._mask_drag = None        # punto inicial del arrastre
        self._mask_edit = None        # mascara seleccionada con tiradores
        self._mask_edit_drag = None   # tirador que se esta arrastrando
        self._crop_mode = False
        self._crop_aspect = None      # None = libre, float = ancho/alto
        self._crop_rect = None        # QRectF en coords de la foto
        self._crop_drag = None        # (tipo, punto inicial, rect original)
        self._scene = QGraphicsScene(self)
        self._item = QGraphicsPixmapItem()
        self._item.setTransformationMode(Qt.SmoothTransformation)
        self._scene.addItem(self._item)
        # trozo revelado a resolucion completa, encajado sobre la vista previa
        # (por debajo de los trazos y del velo de mascara, encima de la foto)
        self._detail_item = QGraphicsPixmapItem()
        self._detail_item.setTransformationMode(Qt.SmoothTransformation)
        self._detail_item.setZValue(0.5)
        self._detail_item.hide()
        self._scene.addItem(self._detail_item)
        self._overlay_item = QGraphicsPixmapItem()
        self._overlay_item.setZValue(1)
        self._scene.addItem(self._overlay_item)
        # tinte rojo que muestra la mascara seleccionada
        self._mask_overlay_item = QGraphicsPixmapItem()
        self._mask_overlay_item.setZValue(1.5)
        self._scene.addItem(self._mask_overlay_item)
        # aviso de recorte (negros en azul, quemado en rojo)
        self._clip_overlay_item = QGraphicsPixmapItem()
        self._clip_overlay_item.setZValue(1.6)
        self._scene.addItem(self._clip_overlay_item)
        # tiradores para editar la mascara (mover / estirar)
        guide_pen = QPen(QColor(255, 255, 255, 200))
        guide_pen.setCosmetic(True)
        guide_pen.setStyle(Qt.DashLine)
        self._mask_line = self._scene.addLine(0, 0, 0, 0, guide_pen)
        self._mask_line.setZValue(2.5)
        self._mask_line.hide()
        self._mask_ellipse = self._scene.addEllipse(QRectF(), guide_pen)
        self._mask_ellipse.setZValue(2.5)
        self._mask_ellipse.hide()
        # ovalo interior: donde la mascara ya actua al 100 %. Entre el y el
        # de fuera esta el desvanecido; su tirador cambia la dureza
        hard_pen = QPen(QColor(255, 255, 255, 170))
        hard_pen.setCosmetic(True)
        hard_pen.setStyle(Qt.DotLine)
        self._mask_hard = self._scene.addEllipse(QRectF(), hard_pen)
        self._mask_hard.setZValue(2.5)
        self._mask_hard.hide()
        mh_pen = QPen(QColor(20, 20, 20))
        mh_pen.setWidthF(2.0)
        self._mask_poly = self._scene.addPolygon(QPolygonF(), guide_pen)
        self._mask_poly.setZValue(2.5)
        self._mask_poly.hide()
        self._mask_handle_items = {}
        # v0..v7: las esquinas del rectangulo/poligono, que se mueven sueltas
        for name in ("p0", "p1", "c", "l", "r", "t", "b", "rot", "hard",
                     "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7"):
            # el de dureza es mas pequeno y gris: no se confunde con los
            # de estirar
            r_ = 5 if name == "hard" else 7
            it = self._scene.addEllipse(
                QRectF(-r_, -r_, 2 * r_, 2 * r_), mh_pen,
                QColor(150, 150, 150) if name == "hard"
                else QColor(255, 255, 255))
            it.setFlag(QGraphicsItem.ItemIgnoresTransformations)
            it.setZValue(2.6)
            it.hide()
            self._mask_handle_items[name] = it
        self._overlay = None          # QImage ARGB con los trazos pintados
        self._brush_mode = False
        self._brush_radius = 30.0     # radio en pixeles de la foto
        self._strokes = []            # trazos pendientes, normalizados
        self._current = None
        # False con los pinceles de mascara: en vez de la tinta roja del
        # trazo se ensena el velo de la mascara recalculado en vivo (la
        # tinta era roja tambien al RESTAR y no decia nada)
        self.stroke_ink = True
        # circulo que muestra el tamano del pincel bajo el cursor
        cursor_pen = QPen(QColor(255, 255, 255, 230))
        cursor_pen.setWidthF(1.5)
        cursor_pen.setCosmetic(True)  # grosor constante en pantalla
        self._cursor_item = QGraphicsEllipseItem()
        self._cursor_item.setPen(cursor_pen)
        self._cursor_item.setZValue(2)
        self._cursor_item.hide()
        self._scene.addItem(self._cursor_item)
        self.viewport().setMouseTracking(True)
        # elementos del marco de recorte
        shade = QColor(0, 0, 0, 150)
        self._shade_items = []
        for _ in range(4):
            it = self._scene.addRect(QRectF(), QPen(Qt.NoPen), shade)
            it.setZValue(3)
            it.hide()
            self._shade_items.append(it)
        border_pen = QPen(QColor(255, 255, 255, 230))
        border_pen.setCosmetic(True)
        border_pen.setWidthF(1.5)
        self._crop_border = self._scene.addRect(QRectF(), border_pen)
        self._crop_border.setZValue(4)
        self._crop_border.hide()
        grid_pen = QPen(QColor(255, 255, 255, 70))
        grid_pen.setCosmetic(True)
        self._grid_items = []
        for _ in range(4):
            it = self._scene.addLine(0, 0, 0, 0, grid_pen)
            it.setZValue(4)
            it.hide()
            self._grid_items.append(it)
        handle_pen = QPen(QColor(255, 255, 255))
        self._handle_items = []
        for _ in range(8):
            it = self._scene.addRect(QRectF(-4, -4, 8, 8), handle_pen,
                                     QColor(255, 255, 255))
            it.setFlag(QGraphicsItem.ItemIgnoresTransformations)
            it.setZValue(5)
            it.hide()
            self._handle_items.append(it)
        self._text = self._scene.addText("Abre una carpeta con fotos para empezar")
        self._text.setDefaultTextColor(QColor("#888888"))
        self.setScene(self._scene)
        self.setBackgroundBrush(QColor("#1e1e1e"))
        self.setFrameStyle(0)
        self.setDragMode(QGraphicsView.ScrollHandDrag)
        self.setTransformationAnchor(QGraphicsView.AnchorUnderMouse)
        self.setResizeAnchor(QGraphicsView.AnchorViewCenter)
        self.setRenderHint(QPainter.SmoothPixmapTransform)
        # con elementos ItemIgnoresTransformations (tiradores del marco), el
        # modo de actualizacion parcial deja residuos de fotogramas viejos
        # (bandas con la foto "a medio editar"); repintado completo siempre
        self.setViewportUpdateMode(QGraphicsView.FullViewportUpdate)
        self.setMinimumSize(200, 200)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self._fit = True
        self._has_photo = False

    # ---- vista de detalle (pixeles reales al acercarse) ----

    def visible_box(self, pad=0.04):
        """Rectangulo que se esta viendo, en coordenadas 0..1 de la foto.

        Se pide un poco mas de lo que cabe en pantalla (`pad`) para que un
        empujoncito con el raton no deje al descubierto la vista previa."""
        p = self._item.pixmap()
        if p.isNull() or not p.width():
            return None
        r = self.mapToScene(self.viewport().rect()).boundingRect()
        w, h = float(p.width()), float(p.height())
        px, py = pad * r.width() / w, pad * r.height() / h
        box = (max(r.left() / w - px, 0.0), max(r.top() / h - py, 0.0),
               min(r.right() / w + px, 1.0), min(r.bottom() / h + py, 1.0))
        if box[2] - box[0] <= 0 or box[3] - box[1] <= 0:
            return None
        return box

    def zoom_scale(self):
        return float(self.transform().m11())

    def set_detail(self, pixmap, x0, y0, full_w, full_h):
        """Coloca el trozo nitido. (x0, y0) y (full_w, full_h) van en pixeles
        de la foto completa; la escena mide en pixeles de la vista previa."""
        p = self._item.pixmap()
        if p.isNull() or not full_w:
            return
        k = full_w / float(p.width())   # cuantos pixeles reales por uno de la vista
        if k <= 0:
            return
        self._detail_item.setPixmap(pixmap)
        self._detail_item.setScale(1.0 / k)
        self._detail_item.setPos(x0 / k, y0 / k)
        self._detail_item.show()

    def clear_detail(self):
        if self._detail_item.isVisible():
            self._detail_item.hide()
            self._detail_item.setPixmap(QPixmap())

    def set_photo(self, pixmap, fit=False):
        # el trozo nitido pertenece al revelado anterior: fuera hasta que
        # llegue el nuevo, o se quedaria una ventana con la version vieja
        self.clear_detail()
        self._text.setVisible(False)
        self._item.setVisible(True)
        old_w = self._item.pixmap().width() if self._has_photo else 0
        size_changed = self._item.pixmap().size() != pixmap.size()
        # con zoom activo y resolucion distinta (borrador <-> calidad
        # completa) hay que conservar el punto mirado: capturarlo ANTES de
        # tocar el pixmap, porque cambiar la escena ya desplaza el scroll
        keep_view = (not fit and not self._fit and old_w
                     and pixmap.width() and pixmap.width() != old_w)
        if keep_view:
            center = self.mapToScene(self.viewport().rect().center())
        self._item.setPixmap(pixmap)
        self._item.setRotation(0.0)     # el giro en vivo ya va revelado
        self._item.setScale(1.0)
        self._scene.setSceneRect(self._item.boundingRect())
        self._has_photo = True
        if size_changed:
            # mismo trabajo a otra resolucion (borrador <-> calidad completa,
            # o llega el revelado con la IA): los trazos van en 0..1, asi que
            # se CONSERVAN y se repintan. Antes se borraban, y si llegaba
            # mientras pintabas, el trazo de Añadir/Restar se perdia entero
            self._resize_overlay()
        if fit:
            self._fit = True
        if self._fit:
            self._refit()
        elif keep_view:
            # misma escala visual y mismo centro (anclado al centro del
            # visor, nunca al raton, que puede estar sobre los paneles)
            ratio = pixmap.width() / old_w
            old_anchor = self.transformationAnchor()
            self.setTransformationAnchor(QGraphicsView.NoAnchor)
            self.scale(1.0 / ratio, 1.0 / ratio)
            self.centerOn(center.x() * ratio, center.y() * ratio)
            self.setTransformationAnchor(old_anchor)
            self.zoomChanged.emit(self.transform().m11())

    # ---- pincel corrector ----

    def _resize_overlay(self):
        strokes, current = self._strokes, self._current
        self._reset_overlay()
        self._strokes, self._current = strokes, current
        if self._overlay is None:
            return
        w = self._item.pixmap().width()
        h = self._item.pixmap().height()
        radio = self._brush_radius
        for st in strokes + ([current] if current else []):
            r, pts = st[0], st[1]
            self._brush_radius = max(r * max(w, h), 1.0)
            qp = [QPointF(x * w, y * h) for x, y in pts]
            for a, b in zip(qp, qp[1:] or qp):
                self._draw_segment(a, b)
        self._brush_radius = radio

    def _reset_overlay(self):
        self._strokes = []
        self._current = None
        size = self._item.pixmap().size()
        if size.isEmpty():
            self._overlay = None
            self._overlay_item.setPixmap(QPixmap())
        else:
            self._overlay = QImage(size, QImage.Format_ARGB32_Premultiplied)
            self._overlay.fill(Qt.transparent)
            self._overlay_item.setPixmap(QPixmap.fromImage(self._overlay))

    def set_brush_mode(self, on):
        self._brush_mode = on
        self.setDragMode(QGraphicsView.NoDrag if on else QGraphicsView.ScrollHandDrag)
        self.setCursor(Qt.BlankCursor if on else Qt.ArrowCursor)
        if not on:
            self._cursor_item.hide()

    # ---- cuentagotas del color de punto ----

    def set_picker_mode(self, on):
        self._picker_mode = on
        if on:
            self.setDragMode(QGraphicsView.NoDrag)
            self.setCursor(Qt.CrossCursor)
        elif not self._brush_mode:
            self.setDragMode(QGraphicsView.ScrollHandDrag)
            self.setCursor(Qt.ArrowCursor)

    # ---- dibujo de mascaras (lineal / radial) ----

    def set_mask_draw_mode(self, kind):
        self._mask_draw = kind
        self._mask_drag = None
        if kind:
            self.setDragMode(QGraphicsView.NoDrag)
            self.setCursor(Qt.CrossCursor)
        elif not (self._brush_mode or self._picker_mode or self._crop_mode):
            self.setDragMode(QGraphicsView.ScrollHandDrag)
            self.setCursor(Qt.ArrowCursor)

    def set_clip_overlay(self, image, scale=1.0):
        if image is None or image.isNull():
            self._clip_overlay_item.setPixmap(QPixmap())
        else:
            self._clip_overlay_item.setPixmap(QPixmap.fromImage(image))
            self._clip_overlay_item.setScale(scale)

    def set_mask_overlay(self, image, scale=1.0):
        """El velo se calcula a resolucion reducida y la GPU lo escala."""
        if image is None or image.isNull():
            self._mask_overlay_item.setPixmap(QPixmap())
        else:
            self._mask_overlay_item.setPixmap(QPixmap.fromImage(image))
            self._mask_overlay_item.setScale(scale)

    def set_mask_handles(self, mask):
        """Muestra tiradores para editar la mascara (solo lineal/radial).
        Con tiradores activos se desactiva el paneo con la mano, para que
        el arrastre siempre agarre la mascara y no mueva la foto."""
        new = mask if (mask and mask.get("type")
                       in ("linear", "radial", "poly")) else None
        if new is not self._mask_edit:
            # solo se suelta el arrastre si la mascara cambio de verdad;
            # el refresco del velo NO debe cortar el gesto a mitad de camino
            self._mask_edit_drag = None
        self._mask_edit = new
        if self._mask_edit is not None:
            self.setDragMode(QGraphicsView.NoDrag)
            if self._mask_edit_drag is None:
                self.setCursor(Qt.ArrowCursor)
        elif not (self._brush_mode or self._picker_mode or self._crop_mode
                  or self._mask_draw):
            self.setDragMode(QGraphicsView.ScrollHandDrag)
            self.setCursor(Qt.ArrowCursor)
        self._update_mask_handles()

    def _update_mask_handles(self):
        m = self._mask_edit
        for it in self._mask_handle_items.values():
            it.hide()
        self._mask_line.hide()
        self._mask_ellipse.hide()
        self._mask_hard.hide()
        self._mask_poly.hide()
        if m is None or not self._has_photo:
            return
        w = self._item.pixmap().width()
        h = self._item.pixmap().height()
        if not w or not h:
            return
        if m["type"] == "linear":
            x0, y0 = m["x0"] * w, m["y0"] * h
            x1, y1 = m["x1"] * w, m["y1"] * h
            self._mask_line.setLine(x0, y0, x1, y1)
            self._mask_line.show()
            self._mask_handle_items["p0"].setPos(x0, y0)
            self._mask_handle_items["p1"].setPos(x1, y1)
            self._mask_handle_items["p0"].show()
            self._mask_handle_items["p1"].show()
        elif m["type"] == "poly":
            pts = m.get("points") or []
            self._mask_poly.setPolygon(
                QPolygonF([QPointF(x * w, y * h) for x, y in pts]))
            self._mask_poly.show()
            for i, (x, y) in enumerate(pts[:8]):
                it = self._mask_handle_items[f"v{i}"]
                it.setPos(x * w, y * h)
                it.show()
            # el tirador del centro mueve la mascara entera
            if pts:
                self._mask_handle_items["c"].setPos(
                    sum(x for x, _y in pts) / len(pts) * w,
                    sum(y for _x, y in pts) / len(pts) * h)
                self._mask_handle_items["c"].show()
        else:
            cx, cy = m["cx"] * w, m["cy"] * h
            rx, ry = m["rx"] * w, m["ry"] * h
            ang = float(m.get("angle", 0.0))
            co, si = math.cos(math.radians(ang)), math.sin(math.radians(ang))
            self._mask_ellipse.setRect(QRectF(-rx, -ry, 2 * rx, 2 * ry))
            self._mask_ellipse.setPos(cx, cy)
            self._mask_ellipse.setRotation(ang)
            self._mask_ellipse.show()
            # el tirador de girar queda por encima del de arriba, a una
            # distancia fija en pantalla (se ve igual con cualquier zoom)
            extra = 34.0 / max(self.transform().m11(), 1e-6)
            puntos = (("c", (cx, cy)),
                      ("l", (cx - rx * co, cy - rx * si)),
                      ("r", (cx + rx * co, cy + rx * si)),
                      ("t", (cx + ry * si, cy - ry * co)),
                      ("b", (cx - ry * si, cy + ry * co)),
                      ("rot", (cx + (ry + extra) * si, cy - (ry + extra) * co)))
            # dureza: ovalo interior a (1 - desvanecido) del tamano; su
            # tirador va en diagonal, abajo a la derecha, para no pisar
            # los de estirar
            f = max(float(m.get("feather", 50.0)) / 100.0, 0.02)
            k = max(1.0 - f, 0.12)
            self._mask_hard.setRect(
                QRectF(-rx * k, -ry * k, 2 * rx * k, 2 * ry * k))
            self._mask_hard.setPos(cx, cy)
            self._mask_hard.setRotation(ang)
            self._mask_hard.show()
            ex, ey = rx * k * 0.7071, ry * k * 0.7071
            puntos += (("hard", (cx + ex * co - ey * si,
                                 cy + ex * si + ey * co)),)
            for name, (px, py) in puntos:
                self._mask_handle_items[name].setPos(px, py)
                self._mask_handle_items[name].show()
            self._mask_line.setLine(cx + ry * si, cy - ry * co,
                                    cx + (ry + extra) * si,
                                    cy - (ry + extra) * co)
            self._mask_line.show()

    def _mask_handle_hit(self, view_pos):
        if self._mask_edit is None:
            return None
        for name, it in self._mask_handle_items.items():
            if not it.isVisible():
                continue
            vp = self.mapFromScene(it.pos())
            if (vp - view_pos).manhattanLength() <= 16:
                return name
        return None

    def _drag_mask_handle(self, pos):
        m = self._mask_edit
        w = self._item.pixmap().width()
        h = self._item.pixmap().height()
        if m is None or not w or not h:
            return
        cl = lambda v: min(max(v, 0.0), 1.0)
        k = self._mask_edit_drag
        if m["type"] == "linear":
            if k == "p0":
                m["x0"], m["y0"] = cl(pos.x() / w), cl(pos.y() / h)
            elif k == "p1":
                m["x1"], m["y1"] = cl(pos.x() / w), cl(pos.y() / h)
        elif m["type"] == "poly":
            pts = m.get("points") or []
            if k == "c" and pts:
                # mover la mascara entera: se desplazan todos los puntos a la
                # vez, y si alguno topa con el borde no se deforma la figura
                cx = sum(x for x, _y in pts) / len(pts)
                cy = sum(y for _x, y in pts) / len(pts)
                dx, dy = pos.x() / w - cx, pos.y() / h - cy
                dx = max(min(dx, 1.0 - max(x for x, _y in pts)),
                         -min(x for x, _y in pts))
                dy = max(min(dy, 1.0 - max(y for _x, y in pts)),
                         -min(y for _x, y in pts))
                m["points"] = [[x + dx, y + dy] for x, y in pts]
            elif k.startswith("v"):
                i = int(k[1:])
                if i < len(pts):
                    pts[i] = [cl(pos.x() / w), cl(pos.y() / h)]
        else:
            ang = math.radians(float(m.get("angle", 0.0)))
            co, si = math.cos(ang), math.sin(ang)
            dx, dy = pos.x() - m["cx"] * w, pos.y() - m["cy"] * h
            if k == "c":
                m["cx"], m["cy"] = cl(pos.x() / w), cl(pos.y() / h)
            elif k in ("l", "r"):
                # lo que te alejas a lo largo de su eje, aunque este girada
                m["rx"] = max(abs(dx * co + dy * si) / w, 0.02)
            elif k in ("t", "b"):
                m["ry"] = max(abs(-dx * si + dy * co) / h, 0.02)
            elif k == "hard":
                # cuanto mas cerca del borde sueltas, mas dura la mascara
                u = (dx * co + dy * si) / max(m["rx"] * w, 1e-6)
                v = (-dx * si + dy * co) / max(m["ry"] * h, 1e-6)
                nd = math.hypot(u, v)
                m["feather"] = round(min(max(1.0 - nd, 0.02), 1.0) * 100.0, 1)
            elif k == "rot":
                a = math.degrees(math.atan2(dx, -dy))
                # Mayus: de 15 en 15 grados, para dejarla recta facil
                if QApplication.keyboardModifiers() & Qt.ShiftModifier:
                    a = round(a / 15.0) * 15.0
                m["angle"] = round((a + 180.0) % 360.0 - 180.0, 2)
        self._update_mask_handles()
        self.maskEdited.emit(True)

    def _mask_drag_params(self, scene_pos):
        """Parametros de la mascara que estas dibujando ahora mismo, con el
        raton todavia apretado. None si la foto aun no tiene tamano."""
        p0 = self._mask_drag
        w = self._item.pixmap().width()
        h = self._item.pixmap().height()
        if p0 is None or not w or not h:
            return None
        cl = lambda v: min(max(v, 0.0), 1.0)
        if self._mask_draw == "linear":
            return {"x0": cl(p0.x() / w), "y0": cl(p0.y() / h),
                    "x1": cl(scene_pos.x() / w), "y1": cl(scene_pos.y() / h)}
        if self._mask_draw == "poly":
            # rectangulo de esquina a esquina, como el marco de recorte
            x0, y0 = cl(p0.x() / w), cl(p0.y() / h)
            x1, y1 = cl(scene_pos.x() / w), cl(scene_pos.y() / h)
            if abs(x1 - x0) < 0.01:
                x1 = cl(x0 + 0.01)
            if abs(y1 - y0) < 0.01:
                y1 = cl(y0 + 0.01)
            return {"points": [[x0, y0], [x1, y0], [x1, y1], [x0, y1]],
                    "feather": 50.0}
        # radial: del centro hacia afuera
        return {"cx": cl(p0.x() / w), "cy": cl(p0.y() / h),
                "rx": max(abs(scene_pos.x() - p0.x()) / w, 0.02),
                "ry": max(abs(scene_pos.y() - p0.y()) / h, 0.02),
                "feather": 50.0}

    def _preview_mask_drag(self, scene_pos):
        """Ensena la mascara MIENTRAS la arrastras: la linea (o la elipse) con
        sus tiradores y, por encima, el velo azul de la zona afectada. Antes
        no se veia absolutamente nada hasta soltar el boton, asi que dibujabas
        a ciegas y solo al final descubrias donde habia quedado."""
        params = self._mask_drag_params(scene_pos)
        if params is None:
            return
        self._mask_edit = {"type": self._mask_draw, **params}
        self._update_mask_handles()
        self.maskDragging.emit(self._mask_draw, self._mask_edit)

    def _finish_mask_drag(self, scene_pos):
        params = self._mask_drag_params(scene_pos)
        kind = self._mask_draw
        self._mask_drag = None
        # se suelta la mascara de mentira del arrastre: la de verdad llega
        # enseguida por maskDrawn -> _create_mask -> set_mask_handles
        self._mask_edit = None
        if params is None:
            return
        self.maskDrawn.emit(kind, params)

    # ---- marco de recorte ----

    def _crop_items(self):
        return (self._shade_items + [self._crop_border]
                + self._grid_items + self._handle_items)

    def set_live_rotation(self, deg, angle_total=None):
        """Gira la foto YA REVELADA en pantalla, al instante, mientras
        arrastras Enderezar (revelar en cada paso tardaba y daba tirones).
        Se amplia lo justo para que no asomen esquinas vacias, como hace
        el revelado de verdad. Al soltar se revela y esto vuelve a 0."""
        pm = self._item.pixmap()
        if pm.isNull():
            return
        w, h = pm.width(), pm.height()
        self._item.setTransformOriginPoint(w / 2.0, h / 2.0)
        self._item.setRotation(deg)
        a = math.radians(abs(deg))
        c, s_ = math.cos(a), math.sin(a)
        escala = max((w * c + h * s_) / w, (w * s_ + h * c) / h) if deg else 1.0
        self._item.setScale(escala)

    def set_logo_mode(self, on):
        """Mover el logo: clic o arrastre sobre la foto pone ahi su centro."""
        self._logo_mode = on
        self._logo_drag = False
        self.setCursor(Qt.SizeAllCursor if on else Qt.ArrowCursor)

    def _logo_pos(self, event):
        pos = self.mapToScene(event.position().toPoint())
        pw = self._item.pixmap().width()
        ph = self._item.pixmap().height()
        if not pw or not ph:
            return None
        return (min(max(pos.x() / pw, 0.0), 1.0),
                min(max(pos.y() / ph, 0.0), 1.0))

    def set_level_mode(self, on):
        """Herramienta de nivelar: arrastras sobre algo que deberia estar
        recto (horizonte, una pared, un poste) y se endereza segun esa linea."""
        self._level_mode = on
        self._level_start = None
        if getattr(self, "_level_line", None) is None:
            self._level_line = self._scene.addLine(0, 0, 0, 0)
            self._level_line.setZValue(5)
            pen = QPen(QColor(255, 210, 60), 0)
            pen.setCosmetic(True)
            pen.setWidthF(2.0)
            self._level_line.setPen(pen)
        self._level_line.hide()
        if on:
            self.setDragMode(QGraphicsView.NoDrag)
            self.setCursor(Qt.CrossCursor)
        else:
            self.setCursor(Qt.ArrowCursor)

    def set_crop_mode(self, on):
        self._crop_mode = on
        self._crop_drag = None
        if on:
            self.setDragMode(QGraphicsView.NoDrag)
            if self._crop_rect is None and self._has_photo:
                self._crop_rect = QRectF(self._item.boundingRect())
            self._update_crop_items()
        else:
            self.setCursor(Qt.ArrowCursor)
            self.setDragMode(QGraphicsView.ScrollHandDrag)
            for it in self._crop_items():
                it.hide()
        self.viewport().update()

    def set_crop_rect(self, norm):
        """norm: [x0, y0, x1, y1] en 0..1, o None para toda la foto."""
        if not self._has_photo:
            return
        b = self._item.boundingRect()
        if norm:
            self._crop_rect = QRectF(
                norm[0] * b.width(), norm[1] * b.height(),
                (norm[2] - norm[0]) * b.width(), (norm[3] - norm[1]) * b.height())
        else:
            self._crop_rect = QRectF(b)
        if self._crop_mode:
            self._update_crop_items()

    def set_crop_aspect(self, aspect, reshape=True):
        """aspect: None (libre), "original" o ancho/alto como numero."""
        if aspect == "original":
            b = self._item.boundingRect()
            aspect = b.width() / max(b.height(), 1.0)
        self._crop_aspect = aspect
        if (aspect and reshape and self._crop_mode
                and self._has_photo and self._crop_rect is not None):
            self._reshape_to_aspect()
            self._update_crop_items()
            self._emit_crop()

    def _reshape_to_aspect(self):
        """Reencaja el marco actual a la proporcion elegida, centrado."""
        b = QRectF(self._item.boundingRect())
        r = self._crop_rect
        a = self._crop_aspect
        w, h = r.width(), r.height()
        if w / max(h, 1e-6) > a:
            w = h * a
        else:
            h = w / a
        out = QRectF(0, 0, w, h)
        out.moveCenter(r.center())
        out.translate(
            max(0.0, b.left() - out.left()) + min(0.0, b.right() - out.right()),
            max(0.0, b.top() - out.top()) + min(0.0, b.bottom() - out.bottom()))
        self._crop_rect = out.intersected(b)

    def _handle_points(self):
        r = self._crop_rect
        return [(r.left(), r.top()), (r.center().x(), r.top()),
                (r.right(), r.top()), (r.left(), r.center().y()),
                (r.right(), r.center().y()), (r.left(), r.bottom()),
                (r.center().x(), r.bottom()), (r.right(), r.bottom())]

    def _update_crop_items(self):
        if not (self._crop_mode and self._has_photo and self._crop_rect):
            return
        b = QRectF(self._item.boundingRect())
        r = self._crop_rect
        self._shade_items[0].setRect(QRectF(b.left(), b.top(),
                                            b.width(), r.top() - b.top()))
        self._shade_items[1].setRect(QRectF(b.left(), r.bottom(),
                                            b.width(), b.bottom() - r.bottom()))
        self._shade_items[2].setRect(QRectF(b.left(), r.top(),
                                            r.left() - b.left(), r.height()))
        self._shade_items[3].setRect(QRectF(r.right(), r.top(),
                                            b.right() - r.right(), r.height()))
        self._crop_border.setRect(r)
        for i in (0, 1):
            x = r.left() + r.width() * (i + 1) / 3.0
            y = r.top() + r.height() * (i + 1) / 3.0
            self._grid_items[i].setLine(x, r.top(), x, r.bottom())
            self._grid_items[i + 2].setLine(r.left(), y, r.right(), y)
        for it, (px, py) in zip(self._handle_items, self._handle_points()):
            it.setPos(px, py)
        for it in self._crop_items():
            it.show()

    def _crop_hit(self, view_pos):
        """Que parte del marco hay bajo el cursor (esquinas primero)."""
        if self._crop_rect is None:
            return None
        points = dict(zip(self._HANDLES, self._handle_points()))
        for name in ("tl", "tr", "bl", "br", "t", "b", "l", "r"):
            px, py = points[name]
            vp = self.mapFromScene(QPointF(px, py))
            if (vp - view_pos).manhattanLength() <= 16:
                return name
        if self._crop_rect.contains(self.mapToScene(view_pos)):
            return "move"
        return None

    def _drag_crop(self, scene_pos):
        kind, start, orig = self._crop_drag
        b = QRectF(self._item.boundingRect())
        min_sz = max(b.width(), b.height()) * 0.03
        if kind == "move":
            d = scene_pos - start
            dx = min(max(d.x(), b.left() - orig.left()), b.right() - orig.right())
            dy = min(max(d.y(), b.top() - orig.top()), b.bottom() - orig.bottom())
            self._crop_rect = orig.translated(dx, dy)
            self._update_crop_items()
            return
        x = min(max(scene_pos.x(), b.left()), b.right())
        y = min(max(scene_pos.y(), b.top()), b.bottom())
        left, top = orig.left(), orig.top()
        right, bottom = orig.right(), orig.bottom()
        if kind in ("tl", "l", "bl"):
            left = min(x, right - min_sz)
        if kind in ("tr", "r", "br"):
            right = max(x, left + min_sz)
        if kind in ("tl", "t", "tr"):
            top = min(y, bottom - min_sz)
        if kind in ("bl", "b", "br"):
            bottom = max(y, top + min_sz)
        r = QRectF(QPointF(left, top), QPointF(right, bottom))
        a = self._crop_aspect
        if a:
            if kind in ("l", "r"):
                cy = orig.center().y()
                half = min(r.width() / a / 2.0, cy - b.top(), b.bottom() - cy)
                w = half * 2.0 * a
                x0 = orig.left() if kind == "r" else orig.right() - w
                r = QRectF(x0, cy - half, w, half * 2.0)
            elif kind in ("t", "b"):
                cx = orig.center().x()
                half = min(r.height() * a / 2.0, cx - b.left(), b.right() - cx)
                h = half * 2.0 / a
                y0 = orig.top() if kind == "b" else orig.bottom() - h
                r = QRectF(cx - half, y0, half * 2.0, h)
            else:
                ax = orig.right() if kind in ("tl", "bl") else orig.left()
                ay = orig.bottom() if kind in ("tl", "tr") else orig.top()
                sx = -1.0 if kind in ("tl", "bl") else 1.0
                sy = -1.0 if kind in ("tl", "tr") else 1.0
                dx = max((x - ax) * sx, min_sz)
                dy = max((y - ay) * sy, min_sz)
                w = max(dx, dy * a)
                max_w = (b.right() - ax) if sx > 0 else (ax - b.left())
                max_h = (b.bottom() - ay) if sy > 0 else (ay - b.top())
                w = min(w, max_w, max_h * a)
                h = w / a
                r = QRectF(min(ax, ax + sx * w), min(ay, ay + sy * h), w, h)
        self._crop_rect = r.intersected(b)
        self._update_crop_items()

    def _emit_crop(self):
        b = self._item.boundingRect()
        r = self._crop_rect
        if b.width() <= 0 or b.height() <= 0 or r is None:
            return
        norm = [min(max(r.left() / b.width(), 0.0), 1.0),
                min(max(r.top() / b.height(), 0.0), 1.0),
                min(max(r.right() / b.width(), 0.0), 1.0),
                min(max(r.bottom() / b.height(), 0.0), 1.0)]
        # marco completo = sin recorte
        if norm[0] < 1e-3 and norm[1] < 1e-3 and norm[2] > 0.999 and norm[3] > 0.999:
            norm = []
        self.cropChanged.emit(norm)

    def set_brush_radius(self, radius):
        self._brush_radius = float(radius)
        if self._cursor_item.isVisible():
            c = self._cursor_item.rect().center()
            r = self._brush_radius
            self._cursor_item.setRect(c.x() - r, c.y() - r, 2 * r, 2 * r)

    def _move_cursor_circle(self, view_pos):
        if not (self._brush_mode and self._has_photo):
            self._cursor_item.hide()
            return
        pos = self.mapToScene(view_pos)
        r = self._brush_radius
        self._cursor_item.setRect(pos.x() - r, pos.y() - r, 2 * r, 2 * r)
        self._cursor_item.show()

    def leaveEvent(self, event):
        self._cursor_item.hide()
        self.hoverLeft.emit()
        super().leaveEvent(event)

    def has_strokes(self):
        return bool(self._strokes)

    def peek_strokes(self):
        return list(self._strokes)

    def clear_strokes(self):
        self._reset_overlay()
        self.strokesChanged.emit()

    def take_strokes(self):
        strokes = self._strokes
        self._reset_overlay()
        return strokes

    def _draw_segment(self, p1, p2):
        if self._overlay is None:
            return
        painter = QPainter(self._overlay)
        painter.setRenderHint(QPainter.Antialiasing)
        pen = painter.pen()
        pen.setColor(QColor(255, 70, 70, 130))
        pen.setWidthF(self._brush_radius * 2)
        pen.setCapStyle(Qt.RoundCap)
        pen.setJoinStyle(Qt.RoundJoin)
        painter.setPen(pen)
        if p1 == p2:
            painter.drawPoint(p1)
        else:
            painter.drawLine(p1, p2)
        painter.end()
        if self.stroke_ink:
            self._overlay_item.setPixmap(QPixmap.fromImage(self._overlay))

    def live_strokes(self):
        """Trazos ya soltados + el que estas pintando ahora mismo."""
        return list(self._strokes) + (
            [self._current] if self._current is not None else [])

    def clear_photo(self, text=""):
        self._has_photo = False
        self._item.setVisible(False)
        self.resetTransform()
        self._text.setPlainText(text)
        self._text.setVisible(bool(text))
        if text:
            self._scene.setSceneRect(self._text.boundingRect())

    def _refit(self):
        if self._has_photo:
            self.fitInView(self._item, Qt.KeepAspectRatio)
            self.zoomChanged.emit(self.transform().m11())

    def wheelEvent(self, event):
        if not self._has_photo:
            return
        delta = event.angleDelta().y()
        if not delta:
            return
        factor = 1.25 if delta > 0 else 0.8
        current = self.transform().m11()
        target = min(max(current * factor, 0.02), 8.0)
        self._fit = False
        self.scale(target / current, target / current)
        self.zoomChanged.emit(target)

    def mousePressEvent(self, event):
        if (getattr(self, "_logo_mode", False) and self._has_photo
                and event.button() == Qt.LeftButton):
            p = self._logo_pos(event)
            if p:
                self._logo_drag = True
                self.logoMoved.emit(p[0], p[1], True)
            return
        if (getattr(self, "_level_mode", False) and self._has_photo
                and event.button() == Qt.LeftButton):
            self._level_start = self.mapToScene(event.position().toPoint())
            self._level_line.setLine(self._level_start.x(), self._level_start.y(),
                                     self._level_start.x(), self._level_start.y())
            self._level_line.show()
            return
        if self._mask_draw and self._has_photo and event.button() == Qt.LeftButton:
            self._mask_drag = self.mapToScene(event.position().toPoint())
            return
        if (self._mask_edit is not None and self._has_photo
                and not self._brush_mode and event.button() == Qt.LeftButton):
            hit = self._mask_handle_hit(event.position().toPoint())
            if hit:
                self._mask_edit_drag = hit
                return
            # sin tirador debajo: sigue el paneo normal
        if self._crop_mode and self._has_photo and event.button() == Qt.LeftButton:
            hit = self._crop_hit(event.position().toPoint())
            if hit:
                self._crop_drag = (hit, self.mapToScene(event.position().toPoint()),
                                   QRectF(self._crop_rect))
            return
        if self._picker_mode and self._has_photo and event.button() == Qt.LeftButton:
            pos = self.mapToScene(event.position().toPoint())
            if self._item.boundingRect().contains(pos):
                img = self._item.pixmap().toImage()
                x = min(int(pos.x()), img.width() - 1)
                y = min(int(pos.y()), img.height() - 1)
                self.pointPicked.emit(pos.x() / max(img.width(), 1),
                                      pos.y() / max(img.height(), 1))
                self.colorPicked.emit(img.pixelColor(x, y))
            return
        if self._brush_mode and self._has_photo and event.button() == Qt.LeftButton:
            pos = self.mapToScene(event.position().toPoint())
            if self._item.boundingRect().contains(pos):
                w = self._item.pixmap().width()
                h = self._item.pixmap().height()
                norm_r = self._brush_radius / max(w, h)
                self._current = [norm_r, [[pos.x() / w, pos.y() / h]]]
                self._draw_segment(pos, pos)
                self.strokeMoved.emit()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        if self._has_photo:
            pos = self.mapToScene(event.position().toPoint())
            pw = self._item.pixmap().width()
            ph = self._item.pixmap().height()
            if pw and ph and 0 <= pos.x() < pw and 0 <= pos.y() < ph:
                self.hoverPoint.emit(pos.x() / pw, pos.y() / ph)
            else:
                self.hoverLeft.emit()
        if getattr(self, "_logo_drag", False):
            p = self._logo_pos(event)
            if p:
                self.logoMoved.emit(p[0], p[1], True)
            return
        if getattr(self, "_level_start", None) is not None:
            pos = self.mapToScene(event.position().toPoint())
            a = self._level_start
            self._level_line.setLine(a.x(), a.y(), pos.x(), pos.y())
            return
        if self._mask_draw and self._mask_drag is not None:
            self._preview_mask_drag(self.mapToScene(event.position().toPoint()))
            return
        if self._mask_edit_drag is not None:
            self._drag_mask_handle(self.mapToScene(event.position().toPoint()))
            return
        if (self._mask_edit is not None and self._has_photo
                and not self._brush_mode and self._mask_draw is None):
            hit = self._mask_handle_hit(event.position().toPoint())
            self.setCursor(Qt.CrossCursor if hit == "rot"
                           else Qt.SizeFDiagCursor if hit == "hard"
                           else Qt.SizeAllCursor if hit else Qt.ArrowCursor)
        if self._crop_mode and self._has_photo:
            if self._crop_drag is not None:
                self._drag_crop(self.mapToScene(event.position().toPoint()))
            else:
                hit = self._crop_hit(event.position().toPoint())
                self.setCursor(self._CURSORS.get(hit, Qt.ArrowCursor))
            return
        self._move_cursor_circle(event.position().toPoint())
        if self._brush_mode and self._current is not None:
            pos = self.mapToScene(event.position().toPoint())
            w = self._item.pixmap().width()
            h = self._item.pixmap().height()
            last = self._current[1][-1]
            self._draw_segment(QPointF(last[0] * w, last[1] * h), pos)
            self._current[1].append([pos.x() / w, pos.y() / h])
            self.strokeMoved.emit()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        if getattr(self, "_logo_drag", False):
            self._logo_drag = False
            p = self._logo_pos(event)
            if p:
                self.logoMoved.emit(p[0], p[1], False)
            return
        if getattr(self, "_level_start", None) is not None:
            a = self._level_start
            b = self.mapToScene(event.position().toPoint())
            self._level_start = None
            self._level_line.hide()
            self.levelDrawn.emit(a.x(), a.y(), b.x(), b.y())
            return
        if self._mask_draw and self._mask_drag is not None:
            self._finish_mask_drag(self.mapToScene(event.position().toPoint()))
            return
        if self._mask_edit_drag is not None:
            self._mask_edit_drag = None
            self.maskEdited.emit(False)
            return
        if self._crop_mode and self._crop_drag is not None:
            self._crop_drag = None
            self._emit_crop()
            return
        if self._brush_mode and self._current is not None:
            self._strokes.append(self._current)
            self._current = None
            self.strokesChanged.emit()
            return
        super().mouseReleaseEvent(event)

    def mouseDoubleClickEvent(self, event):
        if self._brush_mode or self._crop_mode or not self._has_photo:
            return
        if self._fit:
            # a 100 % centrado donde esta el cursor
            pos = self.mapToScene(event.position().toPoint())
            self._fit = False
            self.resetTransform()
            self.centerOn(pos)
            self.zoomChanged.emit(1.0)
        else:
            self._fit = True
            self._refit()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if self._fit:
            self._refit()


class BeforeView(PhotoView):
    """La mitad «Antes»: no se edita en ella. Unida (`linked`), la rueda y
    el doble clic se pasan a la mitad editada y esta copia su zoom y su
    encuadre; suelta, tiene su propio zoom y se arrastra por su cuenta."""

    def __init__(self, twin):
        super().__init__()
        self.twin = twin
        self.linked = True
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)

    def wheelEvent(self, event):
        if self.linked:
            self.twin.wheelEvent(event)
        else:
            super().wheelEvent(event)

    def mouseDoubleClickEvent(self, event):
        if self.linked:
            self.twin.mouseDoubleClickEvent(event)
        else:
            super().mouseDoubleClickEvent(event)

    def mousePressEvent(self, event):
        if self.linked:
            event.ignore()
        else:
            QGraphicsView.mousePressEvent(self, event)

    def mouseMoveEvent(self, event):
        if self.linked:
            event.ignore()
        else:
            QGraphicsView.mouseMoveEvent(self, event)

    def mouseReleaseEvent(self, event):
        if self.linked:
            event.ignore()
        else:
            QGraphicsView.mouseReleaseEvent(self, event)

    def resizeEvent(self, event):
        QGraphicsView.resizeEvent(self, event)
        if self._fit:
            self._refit()


def _rotulo(parent, texto):
    """Etiqueta «ANTES» / «DESPUES» en la esquina del visor."""
    lab = QLabel(texto, parent)
    lab.setStyleSheet("background: rgba(0,0,0,150); color: #fff;"
                      " font-weight: bold; padding: 3px 8px;"
                      " border-radius: 3px;")
    lab.move(10, 10)
    lab.adjustSize()
    lab.hide()
    return lab


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle(APP_NAME)
        self.resize(1400, 850)

        self.pool = QThreadPool.globalInstance()
        # carril propio para decodificar y renderizar: la foto en pantalla
        # nunca hace cola detras de los trabajos IA largos
        self.fast_pool = QThreadPool(self)
        self.fast_pool.setMaxThreadCount(2)
        self.signals = Signals()
        self.signals.thumb_ready.connect(self.on_thumb_ready)
        self.signals.edited_thumb_ready.connect(
            lambda path, img: self._update_film_icon(path, img, rendered=True,
                                                     save=False))
        self.signals.preview_ready.connect(self.on_preview_ready)
        self.signals.detail_ready.connect(self.on_detail_ready)
        self.signals.detail_done.connect(self._on_detail_done)
        self.signals.render_done.connect(self._on_render_done)
        self.signals.base_ready.connect(self.on_base_ready)
        self.signals.ai_ready.connect(self.on_ai_ready)
        self.signals.ai_status.connect(self._on_ai_status)
        self.signals.face_ready.connect(self.on_face_ready)
        self.signals.heal_ready.connect(self.on_heal_ready)
        self.signals.erase_ready.connect(self.on_erase_ready)
        self.signals.mask_ai_ready.connect(self.on_mask_ai_ready)
        self.signals.face_parse_ready.connect(self.on_face_parse_ready)
        self.signals.ai_full_ready.connect(self.on_ai_full_denoised)

        self.folder = None
        self.store = None
        self.current_path = None
        self.current_edits = engine.full_edits()
        self.copied_edits = None
        self.show_mask = False            # vista de la mascara de enfoque (Alt)
        self.crop_mode = False            # pestana Recorte activa
        self.fit_next = True              # ajustar zoom al cambiar de foto
        # path -> miniatura del revelado, para las fotos que tienen edicion.
        # La de la camara vive en thumb_pixmaps y no se pisa nunca
        self.edited_thumbs = {}
        # --- vista de detalle (pixeles reales al acercarse) ---
        self.detail_gen = 0            # sube con cada peticion; corta las viejas
        self.detail_busy = False
        self.detail_pending = False
        self._detail_full = (None, None)   # (path, foto completa decodificada)
        self._detail_geo = (None, None, None, None)  # path, firma, geo, medidas
        self.detail_timer = QTimer(self)
        self.detail_timer.setSingleShot(True)
        self.detail_timer.setInterval(220)   # deja terminar el gesto del raton
        self.detail_timer.timeout.connect(self._start_detail)
        self.base_cache = OrderedDict()   # path -> float32 array
        # path -> revelado ya terminado (huella, ingredientes, QImage, array):
        # volver a una foto que no ha cambiado se pinta sin calcular nada
        self.render_cache = OrderedDict()
        self._cacheable_fp = None         # ingredientes del render en marcha
        self._cacheable_gen = None        # su `gen`, si es guardable
        self.ai_cache = OrderedDict()     # path -> vista previa sin ruido (IA)
        self.ai_running = set()
        self.ai_full_running = set()      # rutas con la IA de exportacion
                                           # adelantandose en segundo plano
        self.ai_pending_path = None       # foto esperando a que baje el modelo
        self.face_cache = OrderedDict()   # path -> vista previa con rostros IA
        self.face_running = set()
        self.no_faces = set()             # fotos donde ya se busco y no hay caras
        self.healed = set()               # fotos con trazos ya aplicados a su base
        self.heal_running = set()
        self.heal_undo = {}   # path -> [(n trazos, n borrados IA, base previa f16)]
        self.erased = set()               # fotos con borrado generativo aplicado
        self.erase_running = set()
        self.decoding = set()
        self.gen = 0
        self.thumb_cancel = {"stop": False}
        # testigo de "Detener": los trabajos de IA se quedan con el que haya
        # al crearse y lo consultan en cada punto de control (ver AIJob)
        self.ai_cancel = {"stop": False}
        self.ai_paused = False    # tras Detener, la IA guardada no se relanza
                                  # sola hasta que vuelvas a pedirla
        # trabajos detenidos a medias que hay que borrar del historial
        # (los rellena el hilo de trabajo, los atiende el de la interfaz)
        self.erase_undo_request = None
        self.heal_undo_request = None
        # borrados generativos con el hilo aun vivo (incluye los que se
        # detuvieron y todavia no han soltado la GPU): dos a la vez no
        # caben en 8 GB de VRAM
        self.erase_alive = 0
        self.thumb_pixmaps = {}           # path -> miniatura sin insignia
        self.mask_ai_cache = {}           # path -> {"subject": mapa 0..1}
        self.mask_ai_running = set()
        self._pending_ai_mask = None      # tipo de mascara esperando su mapa
        self._intersect_target = None     # mascara que recibe el siguiente componente
        self._intersect_op = "intersect"  # como se combina: intersect/subtract/add
        self.face_parse_running = set()
        self._pending_face_part = None    # zona de retrato esperando su mapa
        self.mask_brush_on = False
        self.mask_refine_sign = 0         # +1 añade, -1 resta, 0 apagado
        self._ai_from_mask = set()        # (foto, clave): IA pedida por una
                                          # mascara — no encender el global
        self._mask_ai_prompted = set()    # descargas ya preguntadas (sesion)

        self.render_timer = QTimer(self)
        self.render_timer.setSingleShot(True)
        self.render_timer.setInterval(80)
        self.render_timer.timeout.connect(self.request_render)

        # fila india de renders: nunca mas de uno a la vez; si llegan mas
        # mientras uno trabaja, solo se guarda el ultimo (los intermedios
        # ya estan obsoletos y solo quemarian procesador)
        self._render_busy = False
        self._render_next = None

        # mientras se arrastra un ajuste se renderiza un borrador reducido;
        # este temporizador dispara el render a calidad completa al soltar
        self.small_cache = {}   # (path, tipo) -> (referencia, copia reducida)
        self.final_timer = QTimer(self)
        self.final_timer.setSingleShot(True)
        self.final_timer.setInterval(450)
        self.final_timer.timeout.connect(self._final_render)

        # los modelos de IA se quedan cargados en la GPU para no recargarlos
        # a cada uso; si pasas un buen rato sin IA, se devuelven solos (en
        # una tarjeta de 8 GB compartida con otras apps se nota mucho)
        self.idle_free_timer = QTimer(self)
        self.idle_free_timer.setSingleShot(True)
        self.idle_free_timer.setInterval(self.IDLE_FREE_MIN * 60_000)
        self.idle_free_timer.timeout.connect(self.free_gpu)

        self._build_ui()
        self._build_toolbar()
        self.refresh_presets()
        self._aplicar_perfil()

    # ---------- perfil segun la tarjeta grafica ----------

    def _aplicar_perfil(self):
        """Enciende o apaga las herramientas IA segun el equipo.

        En un PC sin CUDA, las IAs pesadas tardarian de minutos a horas por
        CPU. Dejarlas pulsables seria una trampa: parecen disponibles y te
        cuelgan el programa. Se apagan y se explica por que en el globo de
        ayuda. El revelado entero (exposicion, curvas, HSL, recorte,
        corrector, mascaras de degradado...) va por CPU y funciona igual."""
        info = hardware.detectar()
        if info["perfil"] == hardware.COMPLETO:
            self.statusBar().showMessage(hardware.resumen())
            return
        porque = ("\n\nDESACTIVADO: necesita una tarjeta NVIDIA con CUDA.\n"
                  f"En este equipo: {info['motivo']}.\n"
                  "Por CPU tardaría de minutos a horas por foto.")
        for widget in (self.ai_btn, self.face_btn, self.face_model_combo,
                       *self._solo_gpu):
            widget.setEnabled(False)
            widget.setToolTip(widget.toolTip() + porque)
        self.statusBar().showMessage(hardware.resumen())

    # ---------- interfaz ----------

    def _build_ui(self):
        self.film = QListWidget()
        self.film.setViewMode(QListWidget.IconMode)
        self.film.setIconSize(QSize(150, 150))
        self.film.setGridSize(QSize(170, 185))
        self.film.setResizeMode(QListWidget.Adjust)
        self.film.setMovement(QListWidget.Static)
        self.film.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.film.setWordWrap(True)
        self.film.currentItemChanged.connect(self.on_photo_selected)
        self.film.setContextMenuPolicy(Qt.CustomContextMenu)
        self.film.customContextMenuRequested.connect(self._film_context_menu)

        self.preview = PhotoView()
        self.status_chip = BusyChip(self.preview)
        self.status_chip.cancelled.connect(self.cancel_ai)
        self._last_status = ""
        self.preview.zoomChanged.connect(
            lambda s: self.statusBar().showMessage(f"Zoom: {s * 100:.0f} %"))
        # al acercarse o moverse por la foto hay que traer los pixeles de
        # verdad de la zona que se esta mirando
        self.preview.zoomChanged.connect(lambda _s: self._touch_detail())
        self.preview.horizontalScrollBar().valueChanged.connect(
            lambda _v: self._touch_detail())
        self.preview.verticalScrollBar().valueChanged.connect(
            lambda _v: self._touch_detail())
        self.preview.strokesChanged.connect(self.on_strokes_changed)
        self.preview.strokeMoved.connect(self.on_stroke_moved)
        # velo en vivo mientras pintas una mascara: a ritmo fijo, no en
        # cada movimiento del raton
        self.live_veil_timer = QTimer(self)
        self.live_veil_timer.setSingleShot(True)
        self.live_veil_timer.setInterval(40)
        self.live_veil_timer.timeout.connect(self._live_mask_veil)
        self.preview.colorPicked.connect(self.on_color_picked)
        self.preview.pointPicked.connect(self.on_point_picked)
        self.preview.cropChanged.connect(self.on_crop_changed)

        right = QWidget()
        right_layout = QVBoxLayout(right)
        right_layout.setContentsMargins(10, 6, 10, 6)

        self.sliders = {}
        self.value_labels = {}
        self.effect_combos = {}   # clave -> (desplegable, opciones)
        self._solo_gpu = []   # controles que se apagan sin CUDA
        self._auto_exp_btn = None
        self._auto_exp_active = False

        adjust_box = self._build_section_box("Ajustes", SLIDER_SECTIONS)
        # perfil: la interpretacion base del RAW, encima de todo (como en LR)
        profile_row = QHBoxLayout()
        profile_label = QLabel("Perfil")
        profile_label.setMinimumWidth(92)
        self.profile_combo = NoWheelCombo()
        for label, _key in PROFILE_OPTIONS:
            self.profile_combo.addItem(label)
        self.profile_combo.setToolTip(
            "Punto de partida del revelado, antes de tus ajustes:\n"
            "RAW auténtico da color natural y suave, con la piel cálida;\n"
            "Vívido satura, Retrato cuida la piel, Paisaje realza verdes y\n"
            "cielos.\n\n"
            "RAW (sin perfil) no interpreta nada: te da el archivo tal como\n"
            "sale de la cámara, sin curva base ni corrección automática de\n"
            "exposición. Sale más plano y oscuro a propósito — es el punto\n"
            "de partida para revelar tú desde cero.")
        self.profile_combo.currentIndexChanged.connect(self.on_profile_changed)
        profile_row.addWidget(profile_label)
        profile_row.addWidget(self.profile_combo, 1)
        adjust_box.layout().insertLayout(0, profile_row)
        # pistas coloreadas del balance de blancos, como en Lightroom
        set_slider_gradient(self.sliders["temperature"],
                            ["#3d6fd0", "#93a0b0", "#e8b23a"])
        set_slider_gradient(self.sliders["tint"],
                            ["#4fb054", "#a8a2a8", "#c855c0"])
        # Tooltips de los algoritmos profesionales
        self.sliders["tone_map"].setToolTip(
            "Mapeo tonal: comprime el rango de la foto por zonas —\n"
            "abre las sombras y recoge las luces a la vez, conservando\n"
            "el detalle. Para contraluces y escenas con mucho contraste.\n"
            "Se suma a Luces y Sombras. 30-60 = efecto natural.")
        self.sliders["adaptive_contrast"].setToolTip(
            "Contraste adaptativo: da volumen donde la foto está plana\n"
            "(una fachada, un cielo nublado, niebla) y deja en paz lo que\n"
            "ya tiene contraste. 30-50 = efecto natural.")
        self.sliders["depth_light"].setToolTip(
            "Profundidad: la luz cae hacia los bordes y el primer plano y se\n"
            "queda en el centro de la escena, como en Evoto. Da vida a interiores\n"
            "y grupos. Las ventanas y luces fuertes se protegen.\n"
            "Negativo: aclara los bordes. 20-50 = efecto natural.")
        reset_btn = QPushButton(icon("mdi6.restore"), "Restablecer ajustes")
        reset_btn.clicked.connect(self.reset_edits)
        adjust_box.layout().addWidget(reset_btn)

        detail_box = self._build_section_box("Detalle", DETAIL_SECTIONS)
        self.ai_btn = QPushButton(icon("mdi6.auto-fix"), "Procesar foto con IA")
        self.ai_btn.setToolTip(
            "Analiza la foto con el modelo SCUNet en tu GPU y elimina el ruido.\n"
            "Después regula la mezcla con el deslizador Intensidad.")
        self.ai_btn.clicked.connect(self.run_ai_denoise)
        detail_box.layout().addWidget(self.ai_btn)

        # Alt + arrastrar el deslizador Mascara muestra la mascara en B/N
        mask_slider = self.sliders["sharp_masking"]
        mask_slider.setToolTip("Mantén Alt mientras arrastras para ver la máscara:\n"
                               "blanco = se enfoca, negro = protegido")
        mask_slider.sliderReleased.connect(self._end_mask_view)

        face_box = self._build_section_box("Retoque IA", FACE_SECTIONS)
        self.face_model_combo = NoWheelCombo()
        self.face_model_combo.addItem("CodeFormer — fiel (gafas, oclusiones)")
        self.face_model_combo.addItem("GFPGAN — embellece más (puede alucinar)")
        self.face_model_combo.currentIndexChanged.connect(self.on_face_model_changed)
        face_box.layout().addWidget(self.face_model_combo)
        faces.set_model("CodeFormer")
        self.face_btn = QPushButton(icon("mdi6.face-recognition"),
                                    "Retocar rostros con IA")
        self.face_btn.setToolTip(
            "Detecta las caras y las restaura con GFPGAN en tu GPU:\n"
            "piel, ojos y detalles. Regula la mezcla con Intensidad.")
        self.face_btn.clicked.connect(self.run_ai_faces)
        face_box.layout().addWidget(self.face_btn)

        effects_box = self._build_section_box("Efectos", EFFECT_SECTIONS)
        color_box = self._build_color_box()

        lens_box = self._build_section_box("Lente", LENS_SECTIONS)
        self._lens_info = QLabel("")
        self._lens_info.setWordWrap(True)
        self._lens_info.setMinimumWidth(1)
        self._lens_info.setStyleSheet("color: #8a8a8a; font-size: 11px;")
        lens_box.layout().insertWidget(0, self._lens_info)
        lens_reset = QPushButton(icon("mdi6.restore"), "Restablecer lente")
        lens_reset.clicked.connect(self.reset_lens)
        lens_box.layout().addWidget(lens_reset)
        for clave, pista in (
                ("lens_distortion",
                 "Endereza las líneas rectas que el objetivo curva.\n"
                 "Hacia la derecha: corrige el «barril» (líneas abombadas\n"
                 "hacia fuera, típico del gran angular del móvil).\n"
                 "Hacia la izquierda: corrige el «cojín» (hundidas hacia\n"
                 "dentro). Fíjate en un horizonte o en el borde de un\n"
                 "edificio cerca del margen de la foto."),
                ("lens_vignette",
                 "Esquinas oscuras del objetivo.\n"
                 "Hacia la derecha las aclara; hacia la izquierda las\n"
                 "oscurece (para devolver el viñeteado, o como efecto).\n"
                 "Tus DNG ya traen su corrección y se aplica sola al abrir:\n"
                 "esto es para afinar encima."),
                ("lens_ca_red",
                 "Franjas de color rojo o cian en los bordes con mucho\n"
                 "contraste (ramas contra el cielo, marcos de ventana).\n"
                 "Amplía la foto al 100 % en una esquina y muévelo hasta\n"
                 "que la franja desaparezca."),
                ("lens_ca_blue",
                 "Lo mismo para las franjas azules o amarillas.")):
            self.sliders[clave].setToolTip(pista)

        cal_box = self._build_section_box("Calibración", CAL_SECTIONS)
        cal_reset = QPushButton(icon("mdi6.restore"), "Restablecer calibración")
        cal_reset.clicked.connect(self.reset_calibration)
        cal_box.layout().addWidget(cal_reset)
        # pistas coloreadas: matiz de sombras verde-magenta y cada primario
        # con su rotacion de tono y saturacion (como Lightroom)
        set_slider_gradient(self.sliders["cal_shadow_tint"],
                            ["#4fb054", "#a8a2a8", "#c855c0"])
        for base_hue, key in ((0, "red"), (120, "green"), (240, "blue")):
            set_slider_gradient(
                self.sliders[f"cal_{key}_hue"],
                [hue_color(base_hue - 30), hue_color(base_hue),
                 hue_color(base_hue + 30)])
            set_slider_gradient(
                self.sliders[f"cal_{key}_sat"],
                [hue_color(base_hue, s=0.04, v=0.60),
                 hue_color(base_hue, s=1.0)])

        # --- histograma ---
        hist_box = QGroupBox("Histograma / Vectorscopio")
        hist_layout = QVBoxLayout(hist_box)
        hist_layout.setContentsMargins(4, 4, 4, 4)
        self.histogram = HistogramWidget()
        hist_layout.addWidget(self.histogram)
        self.histogram.clipToggled.connect(lambda *_: self._update_clip_overlay())
        # R G B del pixel bajo el raton, en %, como Lightroom
        self.rgb_readout = QLabel(" ")
        self.rgb_readout.setAlignment(Qt.AlignCenter)
        self.rgb_readout.setStyleSheet("color: #b0b0b0; font-size: 11px;")
        hist_layout.addWidget(self.rgb_readout)
        self.scope_toggle = QPushButton(icon("mdi6.palette"), "Vectorscopio")
        self.scope_toggle.setCheckable(True)
        self.scope_toggle.setChecked(True)
        self.scope_toggle.setToolTip("Muestra u oculta la rueda de color")
        hist_layout.addWidget(self.scope_toggle)
        self.vectorscope = VectorscopeWidget()
        hist_layout.addWidget(self.vectorscope)
        self.scope_toggle.toggled.connect(self._toggle_scope)
        self._hist_arr = None     # la foto revelada que se esta viendo
        right_layout.addWidget(hist_box)

        # --- curva de tonos ---
        curve_box = QGroupBox("Curva de tonos")
        cv_layout = QVBoxLayout(curve_box)

        self.channel_combo = NoWheelCombo()
        for _key, label, _color in CURVE_CHANNELS:
            self.channel_combo.addItem(label)
        self.channel_combo.currentIndexChanged.connect(self.on_channel_changed)
        self.channel_combo.setToolTip(
            "RGB: contraste clásico (una S también sube el color).\n"
            "Rojo / Verde / Azul: corrigen un tinte, canal por canal.\n"
            "Luminosidad: cambia la luz y deja el color como está —\n"
            "contraste sin que la piel se ponga naranja.")
        canal_row = QHBoxLayout()
        canal_row.addWidget(self.channel_combo, 1)
        self.curve_target_btn = QPushButton(icon("mdi6.target"), "")
        self.curve_target_btn.setCheckable(True)
        self.curve_target_btn.setFixedWidth(34)
        self.curve_target_btn.setToolTip(
            "Apuntar en la foto: actívalo y haz clic sobre la zona de la\n"
            "foto que quieras aclarar u oscurecer. Su tono queda marcado\n"
            "con un punto en la curva; súbelo o bájalo arrastrando o con\n"
            "las flechas ↑ ↓ del teclado. Sigue activo para marcar más\n"
            "zonas; vuelve a pulsarlo para salir.")
        self.curve_target_btn.toggled.connect(self.toggle_curve_target)
        canal_row.addWidget(self.curve_target_btn)
        cv_layout.addLayout(canal_row)

        self.curve_widget = CurveWidget()
        self.curve_widget.curveChanged.connect(self.on_curve_changed)
        cv_layout.addWidget(self.curve_widget)

        curve_reset = QPushButton(icon("mdi6.restore"), "Restablecer curva del canal")
        curve_reset.clicked.connect(self.reset_current_curve)
        cv_layout.addWidget(curve_reset)

        param_grid = QGridLayout()
        param_grid.setVerticalSpacing(8)
        self._add_slider_rows(param_grid, PARAM_SLIDERS, 0)
        cv_layout.addLayout(param_grid)

        right_layout.addWidget(adjust_box)
        right_layout.addWidget(curve_box)
        right_layout.addWidget(color_box)
        right_layout.addWidget(detail_box)
        right_layout.addWidget(face_box)
        right_layout.addWidget(effects_box)
        # la Lente va en la pestaña Recorte, con el resto de la geometria
        # (distorsion y vineteado cambian la forma y el encuadre)
        self.lens_box = lens_box
        right_layout.addWidget(cal_box)
        right_layout.addWidget(self._build_logo_box())
        right_layout.addStretch()
        # arrastrar sobre el histograma mueve Negros/Sombras/Exposicion/
        # Luces/Blancos (los deslizadores ya existen a estas alturas)
        self.histogram.bind_sliders(self.sliders, self.value_labels)
        self.histogram.setToolTip(
            "Arrastra a izquierda o derecha sobre una zona para ajustarla\n"
            "Doble clic en una zona: la devuelve a cero")
        # los preajustes ya no van al fondo de este panel: tienen su propio
        # panel plegable (ver _build_preset_drawer)
        self.preset_drawer = self._build_preset_drawer()

        right_scroll = QScrollArea()
        right_scroll.setWidget(right)
        right_scroll.setWidgetResizable(True)

        # panel lateral con pestanas: Revelar / Recorte
        tab_row = QHBoxLayout()
        tab_row.setContentsMargins(10, 0, 10, 0)
        tab_row.setSpacing(6)
        self.tab_buttons = {}
        for key, label, ic in (("revelar", "Revelar", "mdi6.tune-variant"),
                               ("recorte", "Recorte", "mdi6.crop"),
                               ("mascaras", "Máscaras", "mdi6.circle-half-full")):
            btn = QPushButton(icon(ic), label)
            btn.setCheckable(True)
            btn.clicked.connect(lambda _c=False, k=key: self.switch_panel(k))
            tab_row.addWidget(btn)
            self.tab_buttons[key] = btn
        self.tab_buttons["revelar"].setChecked(True)
        # no es una pestana mas: abre y cierra el panel de preajustes al lado,
        # sin tapar el que estes usando
        self.preset_toggle = QPushButton(icon("mdi6.palette-swatch-outline"),
                                         "Preajustes")
        self.preset_toggle.setCheckable(True)
        self.preset_toggle.setToolTip("Abre o cierra el panel de preajustes (P)")
        self.preset_toggle.toggled.connect(self._toggle_preset_drawer)
        tab_row.addWidget(self.preset_toggle)
        # J: enciende/apaga los dos avisos de recorte a la vez (Lightroom)
        sc_j = QShortcut(QKeySequence("J"), self)
        def _toggle_clip():
            nuevo = not any(self.histogram.clip_on.values())
            for lado in ("low", "high"):
                self.histogram.set_clip(lado, nuevo)
        sc_j.activated.connect(_toggle_clip)
        sc = QShortcut(QKeySequence("P"), self)
        sc.activated.connect(self.preset_toggle.toggle)

        self.panel_stack = QStackedWidget()
        self.panel_stack.addWidget(right_scroll)
        self.panel_stack.addWidget(self._build_crop_panel())
        self.panel_stack.addWidget(self._build_mask_panel())
        self.preview.maskDrawn.connect(self.on_mask_drawn)
        self.preview.levelDrawn.connect(self._on_level_drawn)
        self.preview.logoMoved.connect(self._on_logo_moved)
        self.preview.hoverPoint.connect(self._on_photo_hover)
        self.preview.hoverLeft.connect(self._on_photo_leave)
        self.preview.maskDragging.connect(self.on_mask_dragging)
        self.preview.maskEdited.connect(self.on_mask_edited)
        # el velo rojo se recalcula con un pequeno retraso durante arrastres
        self.overlay_timer = QTimer(self)
        self.overlay_timer.setSingleShot(True)
        self.overlay_timer.setInterval(60)
        self.overlay_timer.timeout.connect(self._update_mask_overlay)
        self._overlay_suspended = False
        # guardar a disco se difiere durante los arrastres de mascara
        self.mask_save_timer = QTimer(self)
        self.mask_save_timer.setSingleShot(True)
        self.mask_save_timer.setInterval(400)
        self.mask_save_timer.timeout.connect(self._save_masks)

        side = QWidget()
        side_layout = QVBoxLayout(side)
        side_layout.setContentsMargins(0, 6, 0, 0)
        side_layout.setSpacing(6)
        side_layout.addLayout(tab_row)
        side_layout.addWidget(self.panel_stack)
        side.setMinimumWidth(340)
        side.setMaximumWidth(430)

        self._sync_sliders()

        film_container = QWidget()
        film_layout = QVBoxLayout(film_container)
        film_layout.setContentsMargins(0, 0, 0, 4)
        film_layout.setSpacing(4)
        film_layout.addWidget(self.film)
        self.delete_btn = QPushButton(icon("mdi6.delete-outline"), "Eliminar foto")
        self.delete_btn.setToolTip(
            "Elimina la foto seleccionada del disco o quítala del proyecto")
        self.delete_btn.clicked.connect(self.delete_photos)
        film_layout.addWidget(self.delete_btn)

        splitter = QSplitter(Qt.Horizontal)
        splitter.addWidget(film_container)
        # Antes | Despues (tecla Y, como en Lightroom): a la izquierda la
        # foto sin editar, a la derecha la que editas, con el mismo zoom
        self.before_view = BeforeView(self.preview)
        self.before_view.hide()
        self._before = None          # (ruta, clave de encuadre) ya revelada
        self._before_pedido = None
        self._lab_antes = _rotulo(self.before_view, "ANTES")
        self._lab_despues = _rotulo(self.preview, "DESPUÉS")
        self.signals.before_ready.connect(self.on_before_ready)
        self.preview.zoomChanged.connect(lambda _s: self._sync_before())
        self.preview.horizontalScrollBar().valueChanged.connect(
            lambda _v: self._sync_before())
        self.preview.verticalScrollBar().valueChanged.connect(
            lambda _v: self._sync_before())
        self._ab_ref = None          # ruta de la foto de referencia, si hay
        self._ab_swap = False        # True: la edicion a la izquierda
        self.ab_split = QSplitter(Qt.Horizontal)
        self.ab_split.setHandleWidth(7)
        self.ab_split.setChildrenCollapsible(False)
        self.ab_split.setStyleSheet(
            "QSplitter::handle { background: #555; }"
            "QSplitter::handle:hover { background: #4a9ae8; }")
        self.ab_split.addWidget(self.before_view)
        self.ab_split.addWidget(self.preview)
        self.ab_bar = self._build_ab_bar()
        self.ab_bar.hide()
        visor = QWidget()
        vl = QVBoxLayout(visor)
        vl.setContentsMargins(0, 0, 0, 0)
        vl.setSpacing(2)
        vl.addWidget(self.ab_bar)
        vl.addWidget(self.ab_split, 1)
        splitter.addWidget(visor)
        splitter.addWidget(self.preset_drawer)
        splitter.addWidget(side)
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        splitter.setStretchFactor(2, 0)
        splitter.setStretchFactor(3, 0)
        splitter.setSizes([200, 840, 260, 380])
        self.preset_drawer.hide()
        self.setCentralWidget(splitter)
        self.statusBar().showMessage("Listo")
        # barra animada que indica trabajo de IA/corrector en curso
        self.busy_bar = QProgressBar()
        self.busy_bar.setRange(0, 0)
        self.busy_bar.setFixedWidth(120)
        self.busy_bar.setTextVisible(False)
        self.statusBar().addPermanentWidget(self.busy_bar)
        self.busy_bar.hide()

    # ---------- logo / marca de agua ----------

    LOGO_FLECHAS = [["mdi6.arrow-top-left", "mdi6.arrow-up", "mdi6.arrow-top-right"],
                    ["mdi6.arrow-left", "mdi6.circle-small", "mdi6.arrow-right"],
                    ["mdi6.arrow-bottom-left", "mdi6.arrow-down",
                     "mdi6.arrow-bottom-right"]]

    def _build_logo_box(self):
        box = QGroupBox("Logo (marca de agua)")
        v = QVBoxLayout(box)
        v.setSpacing(8)
        fila = QHBoxLayout()
        self.logo_put_btn = QPushButton(icon("mdi6.watermark"), "Poner logo")
        self.logo_put_btn.setToolTip(
            "Pone tu logo en esta foto (el último que usaste).\n"
            "La primera vez te pide elegir la imagen: mejor un PNG con\n"
            "fondo transparente.")
        self.logo_put_btn.clicked.connect(self.put_logo)
        cambiar = QPushButton(icon("mdi6.folder-image"), "Cambiar…")
        cambiar.setToolTip("Elegir otra imagen de logo (PNG, JPG)")
        cambiar.clicked.connect(lambda: self.put_logo(elegir=True))
        quitar = QPushButton(icon("mdi6.close"), "Quitar")
        quitar.setToolTip("Quita el logo de esta foto")
        quitar.clicked.connect(self.remove_logo)
        fila.addWidget(self.logo_put_btn, 1)
        fila.addWidget(cambiar)
        fila.addWidget(quitar)
        v.addLayout(fila)
        self.logo_name = QLabel()
        self.logo_name.setStyleSheet("color: #8a8a8a;")
        self.logo_name.setWordWrap(True)
        v.addWidget(self.logo_name)

        self.logo_controls = QWidget()
        cv = QVBoxLayout(self.logo_controls)
        cv.setContentsMargins(0, 0, 0, 0)
        cv.setSpacing(8)
        pos_row = QHBoxLayout()
        pos_label = QLabel("Posición")
        pos_label.setMinimumWidth(92)
        pos_row.addWidget(pos_label, 0, Qt.AlignTop)
        rejilla = QGridLayout()
        rejilla.setSpacing(3)
        self.logo_anchor_btns = {}
        for fy in range(3):
            for fx in range(3):
                b = QPushButton(icon(self.LOGO_FLECHAS[fy][fx]), "")
                b.setCheckable(True)
                b.setFixedSize(30, 26)
                b.setToolTip("Pegar el logo a esta esquina o borde")
                b.clicked.connect(lambda _c, a=(fx, fy): self.set_logo_anchor(a))
                rejilla.addWidget(b, fy, fx)
                self.logo_anchor_btns[(fx, fy)] = b
        pos_row.addLayout(rejilla)
        pos_row.addStretch()
        self.logo_move_btn = QPushButton(icon("mdi6.cursor-move"), "Mover\na mano")
        self.logo_move_btn.setCheckable(True)
        self.logo_move_btn.setToolTip(
            "Actívalo y haz clic o arrastra sobre la foto: el logo se\n"
            "pone donde quieras. Vuelve a pulsarlo para terminar.")
        self.logo_move_btn.toggled.connect(self.toggle_logo_move)
        pos_row.addWidget(self.logo_move_btn, 0, Qt.AlignTop)
        cv.addLayout(pos_row)

        self.logo_sliders = {}
        for key, texto, lo, hi, defecto, pista in (
                ("size", "Tamaño", 2, 60, 18,
                 "Ancho del logo, en % del ancho de la foto"),
                ("opacity", "Opacidad", 5, 100, 100,
                 "100 = logo entero; menos = se transparenta"),
                ("margin", "Margen", 0, 15, 3,
                 "Separación del borde de la foto (en %), cuando está\n"
                 "pegado a una esquina o borde")):
            f = QHBoxLayout()
            et = QLabel(texto)
            et.setMinimumWidth(92)
            sl = NoWheelSlider(Qt.Horizontal)
            sl.setRange(lo, hi)
            sl.setValue(defecto)
            sl.default_value = defecto
            sl.setToolTip(pista)
            num = QLabel(str(defecto))
            num.setFixedWidth(42)
            num.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
            sl.valueChanged.connect(
                lambda val, k=key, n=num: self.on_logo_slider(k, val, n))
            f.addWidget(et)
            f.addWidget(sl)
            f.addWidget(num)
            cv.addLayout(f)
            self.logo_sliders[key] = (sl, num)
        to_sel = QPushButton(icon("mdi6.content-duplicate"),
                             "Poner igual en las fotos seleccionadas")
        to_sel.setToolTip(
            "Copia este logo, con su sitio, tamaño y opacidad, a todas las\n"
            "fotos que tengas seleccionadas en la tira (Ctrl/Mayús + clic).\n"
            "Si está pegado a una esquina, en cada foto se pega a la misma\n"
            "esquina aunque sea vertical u horizontal.")
        to_sel.clicked.connect(self.logo_to_selection)
        cv.addWidget(to_sel)
        v.addWidget(self.logo_controls)
        self._sync_logo_controls()
        return box

    def _logo(self):
        return self.current_edits.get("watermark") or None

    def put_logo(self, elegir=False):
        if not self.current_path:
            return
        ruta = ajustes.get("ultimo_logo")
        if elegir or not ruta or engine.load_logo(ruta) is None:
            inicio = str(Path(ruta).parent) if ruta else str(Path.home())
            ruta, _f = QFileDialog.getOpenFileName(
                self, "Elegir logo", inicio,
                "Imágenes (*.png *.jpg *.jpeg *.webp *.tif *.tiff)")
            if not ruta:
                return
            if engine.load_logo(ruta) is None:
                QMessageBox.warning(self, APP_NAME,
                                    "No se pudo leer esa imagen.")
                return
            ajustes.set("ultimo_logo", ruta)
        wm = dict(self._logo() or {"size": 0.18, "opacity": 100.0,
                                   "margin": 0.03, "anchor": [2, 2]})
        wm["path"] = ruta
        self._set_logo(wm)
        self.statusBar().showMessage(
            "Logo puesto. Elige la esquina, o «Mover a mano» para ponerlo "
            "donde quieras")

    def remove_logo(self):
        if self.logo_move_btn.isChecked():
            self.logo_move_btn.setChecked(False)
        self._set_logo(None)

    def _set_logo(self, wm, render=True):
        self.current_edits["watermark"] = wm
        if self.current_path:
            self.store.set(self.current_path, self.current_edits)
        self._sync_logo_controls()
        if render:
            self._last_edit_key = "watermark"
            self._throttle_render()

    def set_logo_anchor(self, anchor):
        wm = self._logo()
        if not wm:
            return
        self._set_logo(dict(wm, anchor=list(anchor)))

    def toggle_logo_move(self, on):
        if on and not self._logo():
            self.logo_move_btn.setChecked(False)
            return
        if on:
            for b in (self.pick_btn, self.a_brush):
                if b.isChecked():
                    b.setChecked(False)
            self.statusBar().showMessage(
                "Haz clic o arrastra sobre la foto para poner el logo")
        self.preview.set_logo_mode(on)

    def _on_logo_moved(self, x, y, arrastrando):
        wm = self._logo()
        if not wm:
            return
        wm = dict(wm, x=x, y=y, anchor=None)
        self.current_edits["watermark"] = wm
        self._last_edit_key = "watermark"
        if arrastrando:
            self._throttle_render()
        else:
            self._set_logo(wm)

    def on_logo_slider(self, key, value, numero):
        numero.setText(str(value))
        wm = self._logo()
        if not wm:
            return
        wm = dict(wm)
        wm[key] = float(value) if key == "opacity" else value / 100.0
        self.current_edits["watermark"] = wm
        self._last_edit_key = "watermark"
        self.mask_save_timer.start()     # guarda al parar de mover
        self._throttle_render()

    def _sync_logo_controls(self):
        if not hasattr(self, "logo_controls"):
            return
        wm = self._logo()
        self.logo_controls.setEnabled(bool(wm))
        ruta = ajustes.get("ultimo_logo")
        if wm:
            self.logo_name.setText("Logo: " + Path(wm["path"]).name)
            self.logo_put_btn.setText("Logo puesto")
        else:
            self.logo_name.setText(
                ("Último logo: " + Path(ruta).name) if ruta
                else "Aún no has elegido ningún logo")
            self.logo_put_btn.setText("Poner logo")
            if self.logo_move_btn.isChecked():
                self.logo_move_btn.setChecked(False)
        wm = wm or {}
        for key, (sl, num) in self.logo_sliders.items():
            defecto = sl.default_value
            val = wm.get(key)
            val = (defecto if val is None else
                   int(round(val)) if key == "opacity" else int(round(val * 100)))
            sl.blockSignals(True)
            sl.setValue(val)
            sl.blockSignals(False)
            num.setText(str(val))
        anchor = tuple(wm.get("anchor") or ()) or None
        for a, b in self.logo_anchor_btns.items():
            b.setChecked(a == anchor)

    def logo_to_selection(self):
        wm = self._logo()
        items = self.film.selectedItems()
        if not wm or not items:
            self.statusBar().showMessage(
                "Selecciona en la tira las fotos donde quieres el logo")
            return
        n = 0
        for item in items:
            path = item.data(Qt.UserRole)
            if path == self.current_path:
                continue
            edits = self.store.get(path)
            edits["watermark"] = dict(wm)
            self.store.set(path, edits)
            self._update_film_icon(path)
            n += 1
        self.statusBar().showMessage(f"Logo puesto en {n} foto(s) más")

    def _build_crop_panel(self):
        panel = QWidget()
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(10, 6, 10, 6)

        box = QGroupBox("Recorte y transformación")
        v = QVBoxLayout(box)
        v.setSpacing(8)

        ar_row = QHBoxLayout()
        ar_label = QLabel("Proporción")
        ar_label.setMinimumWidth(92)
        self.aspect_combo = NoWheelCombo()
        for label, _val, use, tip in ASPECT_RATIOS:
            self.aspect_combo.addItem(label)
            i = self.aspect_combo.count() - 1
            self.aspect_combo.setItemData(i, use, Qt.UserRole + 1)
            self.aspect_combo.setItemData(i, tip, Qt.ToolTipRole)
        self.aspect_combo.setItemDelegate(AspectItemDelegate(self.aspect_combo))
        # el desplegable se ensancha para que quepa el "para qué sirve"
        self.aspect_combo.view().setMinimumWidth(
            min(460, self.aspect_combo.view().sizeHintForColumn(0) + 24))
        self.aspect_combo.currentIndexChanged.connect(self.on_aspect_changed)
        ar_row.addWidget(ar_label)
        ar_row.addWidget(self.aspect_combo, 1)
        v.addLayout(ar_row)

        self.aspect_hint = QLabel()
        self.aspect_hint.setStyleSheet("color: #8a8a8a;")
        self.aspect_hint.setWordWrap(True)
        v.addWidget(self.aspect_hint)
        self._update_aspect_hint(self.aspect_combo.currentIndex())

        grid = QGridLayout()
        grid.setVerticalSpacing(8)
        self._add_slider_rows(grid, CROP_SLIDERS, 0)
        v.addLayout(grid)

        sl = self.sliders["straighten"]
        sl.sliderPressed.connect(self._straighten_pressed)
        sl.sliderReleased.connect(self._straighten_released)
        self.level_btn = QPushButton(icon("mdi6.ruler"), "Nivelar con una línea")
        self.level_btn.setCheckable(True)
        self.level_btn.setToolTip(
            "Actívalo y arrastra sobre la foto a lo largo de algo que debería\n"
            "estar recto: el horizonte, el mar, una pared, un poste o el\n"
            "borde de un edificio. La foto se endereza siguiendo esa línea\n"
            "(si la trazas de pie, la pone vertical).")
        self.level_btn.toggled.connect(self._toggle_level)
        v.addWidget(self.level_btn)

        btn_row = QHBoxLayout()
        for ic, tip, fn in (
                ("mdi6.rotate-left", "Girar 90° a la izquierda",
                 lambda: self.rotate90(False)),
                ("mdi6.rotate-right", "Girar 90° a la derecha",
                 lambda: self.rotate90(True)),
                ("mdi6.flip-horizontal", "Voltear horizontal (espejo)",
                 lambda: self.flip_photo(True)),
                ("mdi6.flip-vertical", "Voltear vertical",
                 lambda: self.flip_photo(False))):
            b = QPushButton(icon(ic), "")
            b.setToolTip(tip)
            b.clicked.connect(fn)
            btn_row.addWidget(b)
        v.addLayout(btn_row)

        crop_reset = QPushButton(icon("mdi6.restore"), "Restablecer recorte")
        crop_reset.clicked.connect(self.reset_crop)
        v.addWidget(crop_reset)

        hint = QLabel("Arrastra las esquinas o los bordes del marco sobre la "
                      "foto; arrastra desde el centro para moverlo. El recorte "
                      "se aplica al volver a la pestaña Revelar.")
        hint.setStyleSheet("color: #8a8a8a;")
        hint.setWordWrap(True)
        v.addWidget(hint)

        layout.addWidget(box)
        layout.addWidget(self.lens_box)
        layout.addStretch()

        scroll = QScrollArea()
        scroll.setWidget(panel)
        scroll.setWidgetResizable(True)
        return scroll

    def _build_mask_panel(self):
        panel = QWidget()
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(10, 6, 10, 6)

        box = QGroupBox("Máscaras")
        v = QVBoxLayout(box)
        v.setSpacing(8)

        new_label = QLabel("AÑADIR MÁSCARA NUEVA")
        new_label.setStyleSheet("color: #8a8a8a; font-size: 11px; font-weight: bold;")
        v.addWidget(new_label)

        # botones en dos columnas: los cuatro en fila no cabian en el panel
        # y lo ensanchaban, cortando por la derecha todo lo de debajo
        row1 = QGridLayout()
        b_lin = QPushButton(icon("mdi6.gradient-horizontal"), "Lineal")
        b_lin.setToolTip("Degradado lineal: arrastra sobre la foto desde donde\n"
                         "empieza el efecto hacia donde termina")
        b_lin.clicked.connect(lambda: self.start_mask_draw("linear"))
        b_rad = QPushButton(icon("mdi6.circle-outline"), "Radial")
        b_rad.setToolTip("Degradado radial: arrastra del centro hacia afuera")
        b_rad.clicked.connect(lambda: self.start_mask_draw("radial"))
        b_poly = QPushButton(icon("mdi6.vector-square"), "Rectángulo")
        b_poly.setToolTip(
            "Rectángulo: arrastra para dibujarlo.\n"
            "Luego puedes mover cada esquina por su cuenta, así que también\n"
            "sirve de trapecio para agarrar una ventana o una puerta que en\n"
            "la foto salen en perspectiva.")
        b_poly.clicked.connect(lambda: self.start_mask_draw("poly"))
        self.mask_brush_btn = QPushButton(icon("mdi6.brush"), "Pincel")
        self.mask_brush_btn.setCheckable(True)
        self.mask_brush_btn.setToolTip("Pinta a mano la zona a ajustar")
        self.mask_brush_btn.toggled.connect(self.toggle_mask_brush)
        row1.addWidget(b_lin, 0, 0)
        row1.addWidget(b_poly, 0, 1)
        row1.addWidget(b_rad, 1, 0)
        row1.addWidget(self.mask_brush_btn, 1, 1)
        v.addLayout(row1)

        row2 = QGridLayout()
        b_subj = QPushButton(icon("mdi6.account-outline"), "Sujeto (IA)")
        b_subj.setToolTip("La IA detecta a las personas u objeto principal")
        b_subj.clicked.connect(lambda: self.add_ai_mask("subject"))
        b_back = QPushButton(icon("mdi6.image-outline"), "Fondo (IA)")
        b_back.setToolTip("Todo lo que NO es el sujeto principal")
        b_back.clicked.connect(lambda: self.add_ai_mask("background"))
        b_face = QPushButton(icon("mdi6.face-recognition"), "Retrato (IA)")
        b_face.setToolTip("La IA divide las caras en zonas: piel, cabello,\n"
                          "cejas, ojos, labios o dientes")
        face_menu = QMenu(b_face)
        for part, label in FACE_PART_NAMES:
            face_menu.addAction(label,
                                lambda p=part: self.add_face_mask(p))
        b_face.setMenu(face_menu)
        b_sky = QPushButton(icon("mdi6.weather-partly-cloudy"), "Cielo (IA)")
        b_sky.setToolTip("La IA encuentra el cielo, también entre ramas,\n"
                         "cables y el borde de los tejados")
        b_sky.clicked.connect(self.add_sky_mask)
        row2.addWidget(b_subj, 0, 0)
        row2.addWidget(b_back, 0, 1)
        row2.addWidget(b_sky, 1, 0)
        row2.addWidget(b_face, 1, 1)
        v.addLayout(row2)

        row3 = QHBoxLayout()
        b_col = QPushButton(icon("mdi6.eyedropper-variant"), "Rango de color")
        b_col.setToolTip(
            "Elige por COLOR: haz clic en la foto sobre el color que quieras\n"
            "(un cielo, un sillón, una camiseta) y se marca todo lo que tenga\n"
            "ese color, esté donde esté. Mayús + clic añade otro color.")
        b_col.clicked.connect(lambda: self.add_range_mask("color_range"))
        b_lum = QPushButton(icon("mdi6.brightness-6"), "Rango de luz")
        b_lum.setToolTip(
            "Elige por LUZ: marca solo lo claro, solo lo oscuro o los tonos\n"
            "medios, según los deslizadores Desde / Hasta.")
        b_lum.clicked.connect(lambda: self.add_range_mask("lum_range"))
        row3.addWidget(b_col)
        row3.addWidget(b_lum)
        v.addLayout(row3)
        b_dep = QPushButton(icon("mdi6.image-filter-hdr"), "Rango de profundidad (IA)")
        b_dep.setToolTip(
            "Elige por DISTANCIA: la IA calcula qué está cerca y qué lejos.\n"
            "Haz clic en la foto sobre lo que quieras (el primer plano, la\n"
            "casa, el monte del fondo) y se marca todo lo que esté a esa\n"
            "distancia. Ideal para dar niebla al fondo o luz al primer plano.")
        b_dep.clicked.connect(self.add_depth_mask)
        v.addWidget(b_dep)
        # un boton normal crea una mascara NUEVA aunque quedara una
        # interseccion a medias (pressed llega antes que clicked)
        for b in (b_lin, b_rad, b_poly, self.mask_brush_btn, b_subj, b_back,
                  b_face, b_sky, b_col, b_lum, b_dep):
            b.pressed.connect(self._cancel_intersect)

        size_row = QHBoxLayout()
        size_label = QLabel("Tamaño del pincel")
        size_label.setMinimumWidth(92)
        mask_brush_size = NoWheelSlider(Qt.Horizontal)
        mask_brush_size.setRange(1, 120)
        mask_brush_size.setValue(30)
        mask_brush_size.default_value = 30
        mask_brush_size.valueChanged.connect(
            lambda val: self.preview.set_brush_radius(val))
        self.mask_brush_erase = QPushButton(icon("mdi6.eraser"), "Quitar")
        self.mask_brush_erase.setCheckable(True)
        self.mask_brush_erase.setToolTip(
            "Activado: el pincel BORRA de la máscara en vez de añadir")
        size_row.addWidget(size_label)
        size_row.addWidget(mask_brush_size)
        size_row.addWidget(self.mask_brush_erase)
        v.addLayout(size_row)

        # Dureza y flujo: valen para el pincel de mascaras y para Añadir /
        # Restar de «Refinar a mano»
        self.mask_brush_hard = NoWheelSlider(Qt.Horizontal)
        self.mask_brush_flow = NoWheelSlider(Qt.Horizontal)
        for slider, texto, lo, valor, pista in (
                (self.mask_brush_hard, "Dureza", 0, 60,
                 "Cómo es el borde del pincel.\n"
                 "100 = borde nítido, corta en seco.\n"
                 "0 = se desvanece desde el centro: la máscara se funde\n"
                 "con lo de alrededor sin que se note dónde acaba."),
                (self.mask_brush_flow, "Flujo", 1, 100,
                 "Cuánto pone (o quita) cada pasada del pincel.\n"
                 "100 = todo de una vez.\n"
                 "Más bajo = cada pasada añade un poco y se va acumulando:\n"
                 "repasas donde quieras más efecto, como pintar suave.")):
            fila = QHBoxLayout()
            etiqueta = QLabel(texto)
            etiqueta.setMinimumWidth(92)
            slider.setRange(lo, 100)
            slider.setValue(valor)
            slider.default_value = valor
            slider.setToolTip(pista)
            numero = QLabel(str(valor))
            numero.setFixedWidth(42)
            numero.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
            slider.valueChanged.connect(lambda val, n=numero: n.setText(str(val)))
            fila.addWidget(etiqueta)
            fila.addWidget(slider)
            fila.addWidget(numero)
            v.addLayout(fila)

        self.mask_list = QListWidget()
        self.mask_list.setMaximumHeight(150)
        self.mask_list.currentRowChanged.connect(self.on_mask_selected)
        self.mask_list.setContextMenuPolicy(Qt.CustomContextMenu)
        self.mask_list.customContextMenuRequested.connect(self._mask_context_menu)
        self.mask_list.setToolTip("Clic derecho: invertir, duplicar, eliminar\n"
                                  "o intersectar con otra máscara")
        v.addWidget(self.mask_list)
        self.mask_list.itemDoubleClicked.connect(lambda _it: self.rename_mask())
        # combinar con otra forma, como en Lightroom: la mascara elegida
        # recibe un componente que suma, resta o intersecta
        comb = QHBoxLayout()
        comb.setSpacing(4)
        for op, ic_op, texto, pista in (
                ("add", "mdi6.plus-circle-outline", "Añadir",
                 "Suma otra zona a la máscara elegida\n"
                 "(por ejemplo, un segundo radial en otra cara)."),
                ("subtract", "mdi6.minus-circle-outline", "Restar",
                 "Quita una zona de la máscara elegida. Ejemplo: elige tu\n"
                 "radial, Restar → Degradado lineal, y arrastra: el lineal\n"
                 "corta el radial."),
                ("intersect", "mdi6.set-center", "Intersectar",
                 "La máscara solo deja lo que también está en la nueva\n"
                 "forma. Ejemplo: Cielo ∩ lineal = solo la parte alta del cielo.")):
            b = QPushButton(icon(ic_op), texto)
            b.setToolTip(pista)
            menu = QMenu(b)
            menu.aboutToShow.connect(
                lambda m=menu, o=op: self._fill_combine_menu(m, o))
            b.setMenu(menu)
            comb.addWidget(b)
        v.addLayout(comb)
        # justo debajo de la lista: borrar la que acabas de elegir sin
        # bajar hasta el final del panel
        b_del = QPushButton(icon("mdi6.delete-outline"), "Eliminar máscara")
        b_del.setToolTip("Elimina la máscara (o el componente) seleccionada")
        b_del.clicked.connect(self.delete_mask)
        v.addWidget(b_del)

        # controles de las mascaras de rango (solo se ven con una elegida)
        self.range_box = QWidget()
        rv = QVBoxLayout(self.range_box)
        rv.setContentsMargins(0, 0, 0, 0)
        pick_row = QHBoxLayout()
        self.range_swatches = QLabel()
        self.range_swatches.setMinimumHeight(18)
        self.range_pick_btn = QPushButton(icon("mdi6.eyedropper-variant"),
                                          "Elegir color")
        self.range_pick_btn.setCheckable(True)
        self.range_pick_btn.setToolTip(
            "Clic en la foto: el color de la máscara.\n"
            "Mayús + clic: añade otro color a los que ya tiene.")
        self.range_pick_btn.toggled.connect(self.toggle_range_pick)
        pick_row.addWidget(self.range_swatches, 1)
        pick_row.addWidget(self.range_pick_btn)
        self.range_pick_row = QWidget()
        self.range_pick_row.setLayout(pick_row)
        pick_row.setContentsMargins(0, 0, 0, 0)
        rv.addWidget(self.range_pick_row)
        self.range_sliders = {}
        for key, texto, lo, hi, pista in (
                ("amount", "Amplitud", 0, 100,
                 "Cuánto se puede alejar un color del elegido y seguir\n"
                 "dentro. Bajo = solo ese color exacto; alto = sus vecinos."),
                ("lo", "Desde", 0, 100,
                 "La luz más oscura que entra (0 = negro)"),
                ("hi", "Hasta", 0, 100,
                 "La luz más clara que entra (100 = blanco)"),
                ("soft", "Suavidad", 1, 50,
                 "Cuánto se funde el borde: bajo = corta en seco,\n"
                 "alto = entra poco a poco")):
            fila = QWidget()
            fl = QHBoxLayout(fila)
            fl.setContentsMargins(0, 0, 0, 0)
            etiqueta = QLabel(texto)
            etiqueta.setMinimumWidth(92)
            slider = NoWheelSlider(Qt.Horizontal)
            slider.setRange(lo, hi)
            slider.setToolTip(pista)
            numero = QLabel("0")
            numero.setFixedWidth(42)
            numero.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
            slider.valueChanged.connect(
                lambda val, k=key, n=numero: self.on_range_slider(k, val, n))
            fl.addWidget(etiqueta)
            fl.addWidget(slider)
            fl.addWidget(numero)
            rv.addWidget(fila)
            self.range_sliders[key] = (fila, slider, numero)
        self.range_box.setVisible(False)
        v.addWidget(self.range_box)

        # controles del Rango de profundidad (solo con una elegida)
        self.depth_box = QWidget()
        dv = QVBoxLayout(self.depth_box)
        dv.setContentsMargins(0, 0, 0, 0)
        dfila = QHBoxLayout()
        dfila.addWidget(QLabel("Rango de profundidad"), 1)
        self.depth_pick_btn = QPushButton(icon("mdi6.eyedropper-variant"),
                                          "Elegir")
        self.depth_pick_btn.setCheckable(True)
        self.depth_pick_btn.setToolTip(
            "Haz clic en la foto sobre lo que quieras: la máscara toma\n"
            "todo lo que esté a esa misma distancia.")
        self.depth_pick_btn.toggled.connect(self.toggle_depth_pick)
        dfila.addWidget(self.depth_pick_btn)
        dv.addLayout(dfila)
        self.depth_range = DepthRangeWidget()
        self.depth_range.rangeChanged.connect(self.on_depth_range)
        self.depth_range.rangeFinished.connect(self.on_depth_range)
        dv.addWidget(self.depth_range)
        self.depth_show_map = QCheckBox("Mostrar mapa de profundidad")
        self.depth_show_map.setToolTip(
            "Enseña sobre la foto la distancia que ve la IA:\n"
            "oscuro = cerca, claro = lejos")
        self.depth_show_map.toggled.connect(lambda _on: self._update_mask_overlay())
        dv.addWidget(self.depth_show_map)
        pista = QLabel("Clic en la foto con el cuentagotas para probar otra "
                       "distancia. Para quitar zonas, usa Refinar a mano → "
                       "Restar.")
        pista.setWordWrap(True)
        pista.setStyleSheet("color: #8a8a8a;")
        dv.addWidget(pista)
        self.depth_box.setVisible(False)
        v.addWidget(self.depth_box)

        refine_row = QHBoxLayout()
        refine_label = QLabel("Refinar a mano")
        refine_label.setMinimumWidth(92)
        self.mask_refine_add = QPushButton(icon("mdi6.plus"), "Añadir")
        self.mask_refine_add.setCheckable(True)
        self.mask_refine_add.setToolTip(
            "Pinta sobre la foto para AÑADIR zonas a la máscara seleccionada")
        self.mask_refine_add.toggled.connect(
            lambda on: self.toggle_mask_refine(1, on))
        self.mask_refine_sub = QPushButton(icon("mdi6.minus"), "Restar")
        self.mask_refine_sub.setCheckable(True)
        self.mask_refine_sub.setToolTip(
            "Pinta sobre la foto para QUITAR zonas de la máscara seleccionada")
        self.mask_refine_sub.toggled.connect(
            lambda on: self.toggle_mask_refine(-1, on))
        refine_row.addWidget(refine_label)
        refine_row.addWidget(self.mask_refine_add)
        refine_row.addWidget(self.mask_refine_sub)
        v.addLayout(refine_row)

        opts_row = QHBoxLayout()
        self.mask_invert = QCheckBox("Invertir")
        self.mask_invert.toggled.connect(self.on_mask_invert)
        self.mask_show_overlay = QCheckBox("Ver máscara en rojo")
        self.mask_show_overlay.setChecked(True)
        self.mask_show_overlay.toggled.connect(
            lambda _on: self._update_mask_overlay())
        opts_row.addWidget(self.mask_invert)
        opts_row.addWidget(self.mask_show_overlay)
        v.addLayout(opts_row)

        feather_row = QHBoxLayout()
        feather_label = QLabel("Desvanecido")
        feather_label.setMinimumWidth(92)
        self.mask_feather = NoWheelSlider(Qt.Horizontal)
        self.mask_feather.setRange(2, 100)
        self.mask_feather.setValue(50)
        self.mask_feather.default_value = 50
        self.mask_feather.setToolTip(
            "Suavidad del borde del degradado radial")
        self.mask_feather.valueChanged.connect(self.on_mask_feather)
        feather_row.addWidget(feather_label)
        feather_row.addWidget(self.mask_feather)
        v.addLayout(feather_row)

        self.mask_sliders = {}
        self.mask_value_labels = {}
        self.mask_combos = {}
        for i, (title, rows) in enumerate(MASK_SECTIONS):
            if i:
                line = QFrame()
                line.setFrameShape(QFrame.HLine)
                line.setStyleSheet(
                    "color: #3a3a3a; background: #3a3a3a; max-height: 1px;")
                v.addWidget(line)
            sec = QLabel(title.upper())
            sec.setStyleSheet(
                "color: #8a8a8a; font-size: 11px; font-weight: bold;")
            v.addWidget(sec)
            grid = QGridLayout()
            grid.setVerticalSpacing(8)
            for row, item in enumerate(rows):
                if item[0] == "@combo":   # desplegable (estilo de luz)
                    _tag, key, label, options = item
                    lab = QLabel(label)
                    lab.setMinimumWidth(92)
                    combo = NoWheelCombo()
                    for texto, _valor in options:
                        combo.addItem(texto)
                    combo.currentIndexChanged.connect(
                        lambda i, k=key, o=options: self.on_mask_combo(k, o, i))
                    grid.addWidget(lab, row, 0)
                    grid.addWidget(combo, row, 1, 1, 2)
                    self.mask_combos[key] = (combo, options)
                    continue
                key, label, lo, hi, scale = item
                lab = QLabel(label)
                lab.setMinimumWidth(92)
                slider = NoWheelSlider(Qt.Horizontal)
                slider.setRange(lo, hi)
                slider.default_value = 0   # doble clic = a cero
                val = QLabel("0")
                val.setFixedWidth(42)
                val.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
                slider.valueChanged.connect(
                    lambda value, k=key, s=scale, wdg=val:
                    self.on_mask_slider(k, value, s, wdg))
                # mientras se arrastra un ajuste, el velo rojo se aparta solo
                slider.sliderPressed.connect(self._suspend_mask_overlay)
                slider.sliderReleased.connect(self._resume_mask_overlay)
                grid.addWidget(lab, row, 0)
                grid.addWidget(slider, row, 1)
                grid.addWidget(val, row, 2)
                self.mask_sliders[key] = slider
                self.mask_value_labels[key] = val
            v.addLayout(grid)
        set_slider_gradient(self.mask_sliders["temperature"],
                            ["#3d6fd0", "#93a0b0", "#e8b23a"])
        set_slider_gradient(self.mask_sliders["tint"],
                            ["#4fb054", "#a8a2a8", "#c855c0"])
        self.mask_sliders["light_amount"].setToolTip(
            "La luz nace de las zonas claras de la foto (un claro\n"
            "entre árboles, una ventana), pero solo se ve dentro\n"
            "de la máscara: pinta con ella por dónde pasa la luz.")
        self.mask_sliders["light_range"].setToolTip(
            "Cuánto de lo claro emite luz (0 = normal).\n"
            "Más bajo = solo lo más brillante.")
        self.mask_sliders["light_spread"].setToolTip(
            "Hasta dónde llega la luz o lo largos que son los rayos\n"
            "(0 = normal)")
        self.mask_sliders["light_direction"].setToolTip(
            "Hacia dónde caen los rayos (solo en «Rayos de luz»).\n"
            "0 = vertical hacia abajo.")
        set_slider_gradient(self.mask_sliders["light_warmth"],
                            ["#3d6fd0", "#93a0b0", "#e8b23a"])
        self.mask_sliders["ai_denoise"].setToolTip(
            "Reducción de ruido IA solo en la zona de la máscara.\n"
            "La primera vez en cada foto la IA tarda unos segundos.")
        self.mask_sliders["ai_face"].setToolTip(
            "Retoque de rostros IA solo en la zona de la máscara.\n"
            "La primera vez en cada foto la IA tarda unos segundos.")

        line_c = QFrame()
        line_c.setFrameShape(QFrame.HLine)
        line_c.setStyleSheet("color: #3a3a3a; background: #3a3a3a; max-height: 1px;")
        v.addWidget(line_c)
        sec_c = QLabel("CURVA DE TONOS")
        sec_c.setStyleSheet("color: #8a8a8a; font-size: 11px; font-weight: bold;")
        v.addWidget(sec_c)
        self.mask_curve_channel = NoWheelCombo()
        for _key, label, _color in MASK_CURVE_CHANNELS:
            self.mask_curve_channel.addItem(label)
        self.mask_curve_channel.setToolTip(
            "RGB: contraste clásico (una S también sube el color).\n"
            "Rojo / Verde / Azul: corrigen un tinte, canal por canal.\n"
            "Luminosidad: cambia la luz y deja el color como está.")
        self.mask_curve_channel.currentIndexChanged.connect(
            lambda _i: self._sync_mask_curve())
        v.addWidget(self.mask_curve_channel)
        self.mask_curve = CurveWidget()
        self.mask_curve.setToolTip(
            "Curva de tonos solo dentro de la máscara.\n"
            "Clic para añadir un punto, arrastrarlo fuera para quitarlo.\n"
            "Se aplica después de los deslizadores de arriba.")
        self.mask_curve.curveChanged.connect(self.on_mask_curve_changed)
        v.addWidget(self.mask_curve)
        b_curve_reset = QPushButton(icon("mdi6.restore"),
                                    "Restablecer curva del canal")
        b_curve_reset.setToolTip("Deja recta la curva del canal elegido")
        b_curve_reset.clicked.connect(self.reset_mask_curve)
        v.addWidget(b_curve_reset)
        grid_p = QGridLayout()
        grid_p.setVerticalSpacing(8)
        self._mask_slider_rows(grid_p, MASK_PARAM_SLIDERS)
        v.addLayout(grid_p)

        line_m = QFrame()
        line_m.setFrameShape(QFrame.HLine)
        line_m.setStyleSheet("color: #3a3a3a; background: #3a3a3a; max-height: 1px;")
        v.addWidget(line_m)
        sec_m = QLabel("MEZCLADOR DE COLOR")
        sec_m.setStyleSheet("color: #8a8a8a; font-size: 11px; font-weight: bold;")
        v.addWidget(sec_m)
        band_row = QHBoxLayout()
        band_row.setSpacing(4)
        self.mask_band_buttons = {}
        for key, label, color in HSL_BAND_INFO:
            btn = QPushButton()
            btn.setCheckable(True)
            btn.setFixedSize(26, 20)
            btn.setToolTip(label)
            btn.setStyleSheet(
                f"QPushButton {{ background: {color}; border: 1px solid #222;"
                f" border-radius: 3px; padding: 0; color: #000;"
                f" font-weight: bold; font-size: 13px; }}"
                f"QPushButton:checked {{ border: 2px solid #ffffff; }}")
            btn.clicked.connect(
                lambda _c=False, k=key: self.on_mask_band_selected(k))
            band_row.addWidget(btn)
            self.mask_band_buttons[key] = btn
        band_row.addStretch()
        v.addLayout(band_row)
        self.mask_band = "red"
        self.mask_band_buttons["red"].setChecked(True)
        grid_h = QGridLayout()
        grid_h.setVerticalSpacing(8)
        self.mask_hsl_sliders = {}
        self.mask_hsl_labels = {}
        for row, (comp, label) in enumerate(
                [("h", "Matiz"), ("s", "Saturación"), ("l", "Luminancia")]):
            lab = QLabel(label)
            lab.setMinimumWidth(92)
            slider = NoWheelSlider(Qt.Horizontal)
            slider.setRange(-100, 100)
            slider.default_value = 0
            val = QLabel("0")
            val.setFixedWidth(42)
            val.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
            slider.valueChanged.connect(
                lambda value, c=comp: self.on_mask_hsl(c, value))
            slider.sliderPressed.connect(self._suspend_mask_overlay)
            slider.sliderReleased.connect(self._resume_mask_overlay)
            grid_h.addWidget(lab, row, 0)
            grid_h.addWidget(slider, row, 1)
            grid_h.addWidget(val, row, 2)
            self.mask_hsl_sliders[comp] = slider
            self.mask_hsl_labels[comp] = val
        v.addLayout(grid_h)
        b_mix_reset = QPushButton(icon("mdi6.restore"), "Restablecer mezclador")
        b_mix_reset.setToolTip("Pone a 0 los ocho colores de esta máscara")
        b_mix_reset.clicked.connect(self.reset_mask_hsl)
        v.addWidget(b_mix_reset)
        self._update_mask_hsl_gradients()

        b_erase = QPushButton(icon("mdi6.creation"), "Borrar con IA (rellenar fondo)")
        b_erase.setToolTip(
            "Hace desaparecer lo que cubre la máscara seleccionada y\n"
            "reconstruye el fondo con IA generativa (difusión).\n"
            "Ideal para quitar personas u objetos grandes.")
        b_erase.clicked.connect(self.run_generative_erase)
        v.addWidget(b_erase)
        # el generativo es lo unico impensable sin GPU: en CPU son horas
        self._solo_gpu.append(b_erase)

        hint = QLabel("La zona en rojo es donde actúa la máscara seleccionada. "
                      "Los ajustes de arriba solo afectan a esa zona.")
        hint.setStyleSheet("color: #8a8a8a;")
        hint.setWordWrap(True)
        v.addWidget(hint)

        layout.addWidget(box)
        layout.addStretch()

        scroll = QScrollArea()
        scroll.setWidget(panel)
        scroll.setWidgetResizable(True)
        return scroll

    def _build_color_box(self):
        box = QGroupBox("Mezclador de color")
        layout = QVBoxLayout(box)
        layout.setSpacing(6)

        # fila de muestras: elige la banda de color a ajustar
        band_row = QHBoxLayout()
        band_row.setSpacing(4)
        self.band_buttons = {}
        for key, label, color in HSL_BAND_INFO:
            btn = QPushButton()
            btn.setCheckable(True)
            btn.setFixedSize(26, 20)
            btn.setToolTip(label)
            btn.setStyleSheet(
                f"QPushButton {{ background: {color}; border: 1px solid #222;"
                f" border-radius: 3px; padding: 0; color: #000;"
                f" font-weight: bold; font-size: 13px; }}"
                f"QPushButton:checked {{ border: 2px solid #ffffff; }}")
            btn.clicked.connect(lambda _c=False, k=key: self.on_band_selected(k))
            band_row.addWidget(btn)
            self.band_buttons[key] = btn
        band_row.addStretch()
        # aviso de colores que se pasan: marca en la foto donde
        self.color_clip_btn = QPushButton(icon("mdi6.alert-outline"), "")
        self.color_clip_btn.setCheckable(True)
        self.color_clip_btn.setFixedWidth(34)
        self.color_clip_btn.setToolTip(
            "Ver en la foto los colores que se pasan (en amarillo):\n"
            "zonas de color intenso que han perdido su textura y se\n"
            "ven como una mancha lisa. Los colores con «!» arriba son\n"
            "los que se pasan: baja su Saturación o su Luminancia.")
        self.color_clip_btn.toggled.connect(
            lambda _on: self._update_clip_overlay())
        band_row.addWidget(self.color_clip_btn)
        self._color_clip = ({}, None)
        self.mix_target_btn = QPushButton(icon("mdi6.target"), "")
        self.mix_target_btn.setCheckable(True)
        self.mix_target_btn.setFixedWidth(34)
        self.mix_target_btn.setToolTip(
            "Elegir el color en la foto: actívalo y haz clic sobre lo que\n"
            "quieras cambiar (el cielo, una falda, la piel). Se selecciona\n"
            "solo el color que le corresponde y ya puedes mover Matiz,\n"
            "Saturación y Luminancia. Vuelve a pulsarlo para salir.")
        self.mix_target_btn.toggled.connect(self.toggle_mix_target)
        band_row.addWidget(self.mix_target_btn)
        layout.addLayout(band_row)

        self.current_band = "red"
        self.band_buttons["red"].setChecked(True)

        grid = QGridLayout()
        grid.setVerticalSpacing(8)
        self.hsl_sliders = {}
        self.hsl_value_labels = {}
        for row, (comp, label) in enumerate(
                [("h", "Matiz"), ("s", "Saturación"), ("l", "Luminancia")]):
            lab = QLabel(label)
            lab.setMinimumWidth(92)
            slider = NoWheelSlider(Qt.Horizontal)
            slider.setRange(-100, 100)
            val = QLabel("0")
            val.setFixedWidth(42)
            val.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
            slider.valueChanged.connect(lambda v, c=comp: self.on_hsl_slider(c, v))
            grid.addWidget(lab, row, 0)
            grid.addWidget(slider, row, 1)
            grid.addWidget(val, row, 2)
            self.hsl_sliders[comp] = slider
            self.hsl_value_labels[comp] = val
        layout.addLayout(grid)
        self._update_hsl_gradients()

        mix_reset = QPushButton(icon("mdi6.restore"), "Restablecer mezclador")
        mix_reset.clicked.connect(self.reset_hsl)
        layout.addWidget(mix_reset)

        # --- color de punto ---
        line = QFrame()
        line.setFrameShape(QFrame.HLine)
        line.setStyleSheet("color: #3a3a3a; background: #3a3a3a; max-height: 1px;")
        layout.addWidget(line)
        title = QLabel("COLOR DE PUNTO")
        title.setStyleSheet("color: #8a8a8a; font-size: 11px; font-weight: bold;")
        layout.addWidget(title)

        pick_row = QHBoxLayout()
        self.pick_btn = QPushButton(icon("mdi6.eyedropper-variant"), "Tomar muestra")
        self.pick_btn.setCheckable(True)
        self.pick_btn.setToolTip(
            "Actívalo y haz clic en la foto sobre el color que quieras cambiar.\n"
            "Después mueve Matiz / Saturación / Luminancia: solo afecta a ese color.\n"
            "Rango controla cuántos tonos parecidos se incluyen.")
        self.pick_btn.toggled.connect(self.toggle_picker)
        pick_row.addWidget(self.pick_btn)
        self.pc_swatch = QLabel()
        self.pc_swatch.setFixedSize(34, 24)
        pick_row.addWidget(self.pc_swatch)
        pick_row.addStretch()
        layout.addLayout(pick_row)

        pc_grid = QGridLayout()
        pc_grid.setVerticalSpacing(8)
        self._add_slider_rows(pc_grid, PC_SLIDERS, 0)
        layout.addLayout(pc_grid)

        pc_reset = QPushButton(icon("mdi6.restore"), "Restablecer color de punto")
        pc_reset.clicked.connect(self.reset_point_color)
        layout.addWidget(pc_reset)

        self._update_pc_swatch()
        return box

    def _build_section_box(self, box_title, sections):
        box = QGroupBox(box_title)
        layout = QVBoxLayout(box)
        layout.setSpacing(6)
        for i, (title, rows) in enumerate(sections):
            if i:
                line = QFrame()
                line.setFrameShape(QFrame.HLine)
                line.setStyleSheet("color: #3a3a3a; background: #3a3a3a; max-height: 1px;")
                layout.addWidget(line)
            if title:
                sec = QLabel(title.upper())
                sec.setStyleSheet("color: #8a8a8a; font-size: 11px; font-weight: bold;")
                layout.addWidget(sec)
            grid = QGridLayout()
            grid.setVerticalSpacing(8)
            self._add_slider_rows(grid, rows, 0)
            layout.addLayout(grid)
        return box

    def _add_slider_rows(self, grid, spec, start_row):
        for row, item in enumerate(spec, start=start_row):
            if item[0] == "@combo":   # desplegable, no deslizador
                self._add_combo_row(grid, row, item)
                continue
            if len(item) == 6:
                key, label, lo, hi, scale, auto = item
            else:
                key, label, lo, hi, scale = item
                auto = False
            lab = QLabel(label)
            lab.setMinimumWidth(92)  # alinea los deslizadores entre secciones
            slider = NoWheelSlider(Qt.Horizontal)
            slider.setRange(lo, hi)
            slider.setValue(0)
            # el doble clic devuelve el ajuste a fabrica, que no siempre es
            # cero (enfoque: radio 1,0 y detalle 25)
            slider.default_value = int(round(
                float(engine.DEFAULT_EDITS.get(key, 0) or 0) * scale))
            val = QLabel("0")
            val.setFixedWidth(42)
            val.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
            slider.valueChanged.connect(
                lambda v, k=key, s=scale, w=val: self.on_slider(k, v, s, w))
            grid.addWidget(lab, row, 0)
            grid.addWidget(slider, row, 1)
            grid.addWidget(val, row, 2)
            if auto:
                btn = QPushButton("A")
                btn.setFixedSize(26, 22)
                btn.setToolTip(
                    "Exposición automática (click = activar)\n"
                    "Calcula el EV óptimo analizando la imagen.\n"
                    "Se desactiva si mueves el slider manualmente.")
                self._update_auto_btn_style(btn, False)
                btn.clicked.connect(lambda _, k=key: self._auto_exposure(k))
                grid.addWidget(btn, row, 3)
                self._auto_exp_btn = btn
            self.sliders[key] = slider
            self.value_labels[key] = val

    def _add_combo_row(self, grid, row, item):
        """Fila de desplegable: el tipo de brillo, la receta de color..."""
        _tag, key, label, options = item
        lab = QLabel(label)
        lab.setMinimumWidth(92)
        combo = NoWheelCombo()
        for texto, _valor in options:
            combo.addItem(texto)
        combo.currentIndexChanged.connect(
            lambda i, k=key, o=options: self.on_effect_combo(k, o, i))
        grid.addWidget(lab, row, 0)
        grid.addWidget(combo, row, 1, 1, 2)
        self.effect_combos[key] = (combo, options)

    def on_effect_combo(self, key, options, index):
        if not self.current_path or index < 0:
            return
        valor = options[index][1]
        if self.current_edits.get(key) == valor:
            return
        if self.a_original.isChecked():
            self.a_original.setChecked(False)   # tocar algo vuelve a la edición
        self.current_edits[key] = valor
        self._last_edit_key = key
        self.store.set(self.current_path, self.current_edits)
        self._throttle_render()

    def _sync_effect_combos(self):
        for key, (combo, options) in self.effect_combos.items():
            valor = self.current_edits.get(key, engine.DEFAULT_EDITS.get(key))
            claves = [v for _t, v in options]
            idx = claves.index(valor) if valor in claves else 0
            combo.blockSignals(True)
            combo.setCurrentIndex(idx)
            combo.blockSignals(False)

    def _build_toolbar(self):
        tb = self.addToolBar("Principal")
        tb.setMovable(False)
        tb.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)

        a_open = QAction(icon("mdi6.folder-open-outline"), "Abrir carpeta", self)
        a_open.setShortcut(QKeySequence("Ctrl+O"))
        a_open.triggered.connect(self.open_folder)
        tb.addAction(a_open)

        a_export = QAction(icon("mdi6.export-variant"), "Exportar…", self)
        a_export.setShortcut(QKeySequence("Ctrl+E"))
        a_export.triggered.connect(self.export_selected)
        tb.addAction(a_export)

        a_fondo = QAction(icon("mdi6.auto-fix"), "Quitar fondo…", self)
        a_fondo.setShortcut(QKeySequence("Ctrl+Shift+B"))
        a_fondo.setToolTip(
            "Quitar fondo (Ctrl+Shift+B): varita mágica, color liso o IA.\n"
            "Se guarda en la foto y sale en PNG transparente al exportar.")
        a_fondo.triggered.connect(self.quitar_fondo)
        tb.addAction(a_fondo)

        a_hdr = QAction(icon("mdi6.hdr"), "Fusionar HDR", self)
        a_hdr.setShortcut(QKeySequence("Ctrl+H"))
        a_hdr.setToolTip(
            "Junta las tomas de un bracketing (la oscura, la normal y la\n"
            "clara) en una sola foto con detalle en todo: cielo sin quemar\n"
            "y sombras abiertas.\n\n"
            "Selecciona las tomas en la tira y pulsa aquí. Si no seleccionas\n"
            "nada, PhotoRAW busca solo las tandas de la carpeta.\n"
            "Atajo: Ctrl+H.")
        a_hdr.triggered.connect(self.merge_hdr)
        tb.addAction(a_hdr)

        tb.addSeparator()

        a_copy = QAction(icon("mdi6.content-copy"), "Copiar ajustes", self)
        a_copy.setShortcut(QKeySequence("Ctrl+Shift+C"))
        a_copy.triggered.connect(self.copy_edits)
        tb.addAction(a_copy)

        a_paste = QAction(icon("mdi6.content-paste"), "Pegar ajustes", self)
        a_paste.setShortcut(QKeySequence("Ctrl+Shift+V"))
        a_paste.triggered.connect(self.paste_edits)
        tb.addAction(a_paste)

        tb.addSeparator()

        self.a_original = QAction(icon("mdi6.compare"), "Original", self)
        self.a_original.setCheckable(True)
        self.a_original.setShortcut(QKeySequence("O"))
        self.a_original.setToolTip(
            "Antes / después: muestra la foto sin edición para comparar.\n"
            "Atajo: O. Vuelve a pulsarlo (o mueve un ajuste) para ver tu edición.")
        self.a_original.toggled.connect(self.toggle_original)
        tb.addAction(self.a_original)

        self.a_compare = QAction(icon("mdi6.compare-horizontal"),
                                 "Antes | Después", self)
        self.a_compare.setCheckable(True)
        self.a_compare.setShortcut(QKeySequence("Y"))
        self.a_compare.setToolTip(
            "Antes | Después lado a lado, como en Lightroom (atajo: Y).\n"
            "Izquierda: la foto sin editar. Derecha: tu edición, que sigues\n"
            "ajustando. El zoom y el desplazamiento van juntos.")
        self.a_compare.toggled.connect(self.toggle_compare)
        tb.addAction(self.a_compare)

        a_restore = QAction(icon("mdi6.backup-restore"), "Restaurar foto", self)
        a_restore.setToolTip(
            "Quita TODA la edición de esta foto (ajustes, recorte, corrector)\n"
            "y vuelve al original. Pide confirmación.")
        a_restore.triggered.connect(self.restore_photo)
        tb.addAction(a_restore)

        tb.addSeparator()

        self.a_brush = QAction(icon("mdi6.bandage"), "Corrector", self)
        self.a_brush.setCheckable(True)
        self.a_brush.setShortcut(QKeySequence("B"))
        self.a_brush.setToolTip("Pincel corrector: pinta sobre lo que quieras "
                                "borrar (brillos, manchas, objetos) y pulsa Borrar")
        self.a_brush.toggled.connect(self.toggle_brush)
        tb.addAction(self.a_brush)

        brush_label = QLabel(" Pincel: ")
        self._brush_widgets = [tb.addWidget(brush_label)]
        brush_slider = QSlider(Qt.Horizontal)
        brush_slider.setRange(1, 120)
        brush_slider.setValue(30)
        brush_slider.setFixedWidth(110)
        brush_slider.valueChanged.connect(
            lambda v: self.preview.set_brush_radius(v))
        self._brush_widgets.append(tb.addWidget(brush_slider))
        hint = QLabel(" pinta y suelta para borrar · Ctrl+Z deshace ")
        hint.setStyleSheet("color: #8a8a8a;")
        self._brush_widgets.append(tb.addWidget(hint))
        for w in self._brush_widgets:
            w.setVisible(False)

        # Ctrl+Z / Ctrl+Y: deshacer y rehacer CUALQUIER ajuste (antes solo
        # deshacia el pincel corrector). Con el corrector activo, Ctrl+Z
        # sigue quitando su ultimo borrado
        undo = QAction("Deshacer", self)
        undo.setShortcut(QKeySequence.Undo)
        undo.triggered.connect(self.undo_any)
        self.addAction(undo)
        redo = QAction("Rehacer", self)
        redo.setShortcuts([QKeySequence("Ctrl+Y"), QKeySequence("Ctrl+Shift+Z")])
        redo.triggered.connect(self.redo_any)
        self.addAction(redo)
        self._hist = {}            # ruta -> {"undo": [...], "redo": [...]}
        self._hist_last = None     # estado ya apuntado de la foto activa
        self._hist_restoring = False
        self._hist_timer = QTimer(self)
        self._hist_timer.setSingleShot(True)
        # un arrastre de deslizador es UN paso, no cien: se apunta cuando
        # llevas un momento sin tocar nada
        self._hist_timer.setInterval(350)
        self._hist_timer.timeout.connect(self._commit_history)

        tb.addSeparator()

        # Detener la IA: apagado mientras no hay nada calculando, y en rojo
        # cuando si lo hay (asi de un vistazo sabes si trabaja en segundo
        # plano). Lo enciende y apaga _update_busy.
        self._stop_icon_idle = icon("mdi6.stop-circle-outline")
        self._stop_icon_busy = icon("mdi6.stop-circle", color="#e0554e")
        self.a_stop_ai = QAction(self._stop_icon_idle, "Detener IA", self)
        self.a_stop_ai.setShortcut(QKeySequence("Esc"))
        self.a_stop_ai.setToolTip(
            "Detiene el trabajo de IA en marcha (ruido, rostros, corrector,\n"
            "borrado generativo, máscaras). Atajo: Esc.\n"
            "La tarjeta gráfica puede tardar unos segundos en soltar el\n"
            "último paso; lo calculado a medias se descarta.")
        self.a_stop_ai.triggered.connect(self.cancel_ai)
        tb.addAction(self.a_stop_ai)

        a_models = QAction(icon("mdi6.brain"), "Modelos de IA", self)
        a_models.setToolTip(
            "Qué IAs tiene PhotoRAW, cuáles están descargadas y cuánto\n"
            "ocupan. Desde ahí puedes bajar las que falten o borrar las\n"
            "que no uses.")
        a_models.triggered.connect(self.show_models)
        tb.addAction(a_models)

    # ---------- carpeta y miniaturas ----------

    def open_folder(self):
        folder = QFileDialog.getExistingDirectory(self, "Elige la carpeta de fotos")
        if not folder:
            return
        self.load_folder(folder)

    def load_folder(self, folder):
        self.thumb_cancel["stop"] = True
        self.thumb_cancel = {"stop": False}
        self.folder = Path(folder)
        # para reabrirla sola la proxima vez que arranques
        ajustes.guardar_carpeta(self.folder)
        self.store = EditStore(self.folder)
        self._hist = {}
        self._hist_last = None
        _set_original = self.store.set

        def _set_y_apuntar(photo_path, edits):
            _set_original(photo_path, edits)
            if (not self._hist_restoring and self.current_path
                    and str(photo_path) == str(self.current_path)):
                self._hist_timer.start()
        self.store.set = _set_y_apuntar
        self.current_path = None
        self.base_cache.clear()
        self.render_cache.clear()
        self.no_faces.clear()
        self.decoding.clear()
        self.thumb_pixmaps.clear()
        self.edited_thumbs.clear()
        self.film.clear()
        self.preview.clear_photo("Cargando miniaturas…")

        files = loader.list_photos(self.folder)
        if not files:
            self.preview.clear_photo("No hay fotos compatibles en esta carpeta")
            self.statusBar().showMessage("Carpeta sin fotos compatibles")
            return

        placeholder = QPixmap(150, 150)
        placeholder.fill(Qt.darkGray)
        for path in files:
            item = QListWidgetItem(QIcon(placeholder), path.name)
            item.setData(Qt.UserRole, str(path))
            item.setSizeHint(QSize(165, 180))
            self.film.addItem(item)

        self.setWindowTitle(f"{APP_NAME} — {self.folder.name} ({len(files)} fotos)")
        self.statusBar().showMessage(f"{len(files)} fotos encontradas")
        editadas = {str(p): self.store.get(p) for p in files
                    if self.store.get(p)}
        self.pool.start(ThumbJob(files, self.signals, self.thumb_cancel,
                                 editadas))
        self.film.setCurrentRow(0)

    def delete_photos(self):
        items = self.film.selectedItems()
        if not items:
            QMessageBox.information(self, APP_NAME,
                                    "Selecciona una o varias fotos de la tira primero.")
            return
        n = len(items)
        msg = QMessageBox(self)
        msg.setWindowTitle("Eliminar foto")
        msg.setText(f"¿Qué quieres hacer con las {n} foto(s) seleccionada(s)?")
        btn_disk = msg.addButton("Eliminar del disco", QMessageBox.DestructiveRole)
        btn_project = msg.addButton("Quitar del proyecto", QMessageBox.ActionRole)
        btn_cancel = msg.addButton("Cancelar", QMessageBox.RejectRole)
        msg.setDefaultButton(btn_cancel)
        msg.setInformativeText(
            '"Eliminar del disco" borra el archivo permanentemente.\n'
            '"Quitar del proyecto" solo la oculta de la tira.')
        msg.exec()
        clicked = msg.clickedButton()
        if clicked == btn_cancel:
            return
        delete_from_disk = (clicked == btn_disk)
        removed_paths = []
        for item in list(items):
            path = item.data(Qt.UserRole)
            removed_paths.append(path)
            row = self.film.row(item)
            self.film.takeItem(row)
            self.thumb_pixmaps.pop(path, None)
            self.edited_thumbs.pop(path, None)
            self.base_cache.pop(path, None)
            self.render_cache.pop(path, None)
            self.no_faces.discard(path)
            self.ai_cache.pop(path, None)
            self.face_cache.pop(path, None)
            self.small_cache = {k: v for k, v in self.small_cache.items()
                                if k[0] != path}
            self.healed.discard(path)
            self.erased.discard(path)
            if delete_from_disk:
                try:
                    Path(path).unlink()
                except Exception as exc:
                    QMessageBox.warning(
                        self, APP_NAME, f"No se pudo eliminar {Path(path).name}: {exc}")
                self.store.data.pop(Path(path).name, None)
        remaining = self.film.count()
        self.setWindowTitle(
            f"{APP_NAME} — {self.folder.name} ({remaining} {'foto' if remaining == 1 else 'fotos'})")
        self.statusBar().showMessage(
            f"{'Eliminadas' if delete_from_disk else 'Quitadas'} {n} foto(s)")
        if self.current_path in removed_paths:
            self.current_path = None
            if self.film.count():
                self.film.setCurrentRow(0)
            else:
                self.preview.clear_photo("No hay fotos en esta carpeta")

    def _film_context_menu(self, pos):
        item = self.film.itemAt(pos)
        if item is None:
            return
        menu = QMenu(self)
        n = len(self.film.selectedItems())
        hdr_action = menu.addAction(
            icon("mdi6.hdr"),
            f"Fusionar HDR ({n} tomas)" if n > 1 else "Fusionar HDR…")
        hdr_action.triggered.connect(self.merge_hdr)
        menu.addSeparator()
        del_action = menu.addAction(icon("mdi6.delete-outline"), "Eliminar")
        del_action.triggered.connect(self.delete_photos)
        menu.exec(self.film.viewport().mapToGlobal(pos))

    def on_thumb_ready(self, path, image):
        self._update_film_icon(path, image)

    def _film_item(self, path):
        for i in range(self.film.count()):
            item = self.film.item(i)
            if item.data(Qt.UserRole) == path:
                return item
        return None

    def _update_film_icon(self, path, image=None, rendered=False, save=True):
        """Actualiza la miniatura de la tira; si la foto tiene edicion
        guardada le pone la insignia del lapiz (como Lightroom).

        Se guardan por separado la foto **tal cual la tomo la camara** (su
        miniatura incrustada) y el revelado, y se ensena una u otra segun la
        foto tenga edicion o no. Asi una tanda de bracketing se ve como es
        —una oscura, una clara, una normal— en vez de igualarse en cuanto
        abres cada toma: el revelado corrige la exposicion de cada foto por
        su cuenta y borraba justo lo que las distingue. Guardarlas separadas
        (y no sobreescribir) es lo que permite que al quitarle la edicion a
        una foto su miniatura vuelva sola a la de la camara.
        """
        if image is not None and not image.isNull():
            pm = QPixmap.fromImage(image).scaled(
                150, 150, Qt.KeepAspectRatio, Qt.SmoothTransformation)
            if rendered:
                self.edited_thumbs[path] = pm
                edits = self.store.get(path) if self.store else None
                if save and edits:
                    # al disco, para verla al reabrir la carpeta
                    try:
                        small = image.scaled(320, 320, Qt.KeepAspectRatio,
                                             Qt.SmoothTransformation)
                        diskcache.save_edited_thumb(path, edits,
                                                    _jpeg_bytes(small))
                    except Exception:
                        pass
            else:
                self.thumb_pixmaps[path] = pm
        editada = bool(self.store and self.store.get(path))
        pm = self.edited_thumbs.get(path) if editada else None
        if pm is None:
            pm = self.thumb_pixmaps.get(path)
        item = self._film_item(path)
        if item is None or pm is None:
            return
        if self.store and self.store.get(path):
            pm = pm.copy()
            painter = QPainter(pm)
            painter.setRenderHint(QPainter.Antialiasing)
            r = 11
            cx, cy = pm.width() - r - 4, pm.height() - r - 4
            painter.setBrush(QColor(20, 20, 20, 200))
            painter.setPen(QPen(QColor(255, 255, 255, 90)))
            painter.drawEllipse(QPointF(cx, cy), r, r)
            icon("mdi6.pencil").paint(painter, cx - 7, cy - 7, 14, 14)
            painter.end()
        item.setIcon(QIcon(pm))

    # ---------- seleccion y renderizado ----------

    def on_photo_selected(self, item, _prev=None):
        if item is None:
            return
        # guardado de mascaras pendiente: al disco antes de cambiar de foto
        if self.mask_save_timer.isActive():
            self.mask_save_timer.stop()
            self._save_masks()
        path = item.data(Qt.UserRole)
        if self._hist_timer.isActive():   # lo ultimo de la foto anterior
            self._hist_timer.stop()
            self._commit_history()
        self.current_path = path
        self._preview_edits = None   # la vista previa de un preajuste era de la otra
        self.ai_paused = False   # foto nueva, la pausa del Detener no aplica
        if self.a_original.isChecked():
            self.a_original.blockSignals(True)
            self.a_original.setChecked(False)
            self.a_original.blockSignals(False)
        # la foto completa de la vista de detalle es de la anterior: 150 MB
        # que no sirven de nada aqui
        self.detail_gen += 1
        self.detail_timer.stop()
        self.preview.clear_detail()
        if not self.detail_busy:
            self._free_detail()
        # el historial de deshacer solo se conserva para la foto activa
        self.heal_undo = {path: self.heal_undo.get(path, [])}
        # las copias reducidas del borrador tambien
        self.small_cache = {k: v for k, v in self.small_cache.items()
                            if k[0] == path}
        self.fit_next = True
        self.current_edits = engine.full_edits(self.store.get(path))
        self._hist_last = self._hist_snap()
        self._sync_sliders()
        self.statusBar().showMessage(Path(path).name)

        self._refresh_mask_list()
        if path in self.base_cache:
            # Al abrir una foto se va directo a la calidad final: el borrador
            # no se guarda, asi que pedirlo primero costaria medio segundo y
            # otro tanto de espera antes de mirar el revelado ya guardado
            self.request_render(final=True)
        elif path not in self.decoding:
            self.decoding.add(path)
            self.preview.clear_photo("Cargando foto…")
            self.fast_pool.start(DecodeJob(path, self))
        else:
            self.preview.clear_photo("Cargando foto…")
        self._update_busy()

    def on_base_decoded(self, path, base):
        # Llamado desde el hilo de trabajo: solo guarda y avisa por señal.
        self.decoding.discard(path)
        if base is not None:
            self.base_cache[path] = base
            while len(self.base_cache) > 6:
                self.base_cache.popitem(last=False)
        self.signals.base_ready.emit(path)

    def on_base_ready(self, path):
        self._update_busy()
        if path == self.current_path:
            if path in self.base_cache:
                self.request_render(final=True)   # foto recien abierta
                # Trazos del corrector pendientes: primero se aplican, y al
                # terminar se relanza la IA guardada; si no hay, IA directa
                strokes = self.current_edits.get("heal_strokes")
                hb, wb = self.base_cache[path].shape[:2]
                if (strokes and path not in self.healed
                        and path not in self.heal_running
                        and (heal.model_available()
                             or not heal.needs_model(strokes, hb, wb))):
                    self.heal_running.add(path)
                    self.pool.start(HealJob(path, self.base_cache[path],
                                            strokes, self))
                elif not self._autorun_erase(path):
                    self._autorun_ai(path)
                self._update_busy()
            else:
                self.preview.clear_photo("No se pudo abrir esta foto")

    DRAFT_LONG = 1000  # lado largo del borrador de edicion rapida
    # ajustes de detalle: si se esta moviendo uno de estos, el borrador
    # no puede saltarselos
    DETAIL_KEYS = {"nr_luminance", "nr_color", "texture", "clarity", "sharp_amount",
                   "sharp_radius", "sharp_detail", "sharp_masking",
                   "grain_amount", "grain_size", "grain_rough", "ai_denoise",
                   "ai_face"}

    def _small(self, path, kind, arr):
        """Copia reducida de `arr` cacheada; se invalida sola si `arr` cambia."""
        key = (path, kind)
        hit = self.small_cache.get(key)
        if hit is not None and hit[0] is arr:
            return hit[1]
        h, w = arr.shape[:2]
        scale = self.DRAFT_LONG / max(h, w)
        if scale >= 1.0:
            small = arr
        else:
            import cv2
            small = cv2.resize(arr, (int(w * scale), int(h * scale)),
                               interpolation=cv2.INTER_AREA)
        self.small_cache[key] = (arr, small)
        return small

    # ---------- cache del revelado terminado ----------

    RENDER_CACHE_MAX = 6      # fotos con su revelado listo en memoria

    def _render_tag(self, edits, den, fac, masks):
        """Todo lo que cambia un revelado, menos la foto de partida.

        Los ingredientes de IA no hace falta resumirlos por su contenido: son
        deterministas a partir del `base` (que ya entra en la clave por su
        propia huella) y del modelo, asi que basta con apuntar cuales entran y
        con que modelo de rostros.
        """
        return json.dumps({
            "edits": edits,
            "den": den is not None,
            "fac": faces.current_model() if fac is not None else None,
            "masks": sorted(masks) if masks else None,
        }, sort_keys=True, default=str)

    def _render_from_memory(self, path, tag, base, den, fac, masks):
        """Revelado ya hecho de esta foto, si sigue valiendo.

        Los arrays se comparan por identidad, como en `_small`: si el objeto
        es el mismo, su contenido tambien. Guardar la referencia los mantiene
        vivos, asi que no hay riesgo de acertar con uno que ya no existe.
        """
        hit = self.render_cache.get(path)
        if hit is None:
            return None
        h_tag, h_base, h_den, h_fac, h_masks, image, arr = hit
        if (h_tag == tag and h_base is base and h_den is den
                and h_fac is fac and h_masks is masks):
            self.render_cache.move_to_end(path)
            return image, arr
        return None

    def _store_render(self, path, image, arr):
        """Guarda en memoria el revelado que se acaba de pintar."""
        fp = getattr(self, "_cacheable_fp", None)
        if not fp or fp[0] != path:
            return
        _p, tag, base, den, fac, masks = fp
        self.render_cache[path] = (tag, base, den, fac, masks, image, arr)
        self.render_cache.move_to_end(path)
        while len(self.render_cache) > self.RENDER_CACHE_MAX:
            self.render_cache.popitem(last=False)

    def request_render(self, final=False):
        path = self.current_path
        if not path or path not in self.base_cache:
            return
        self.gen += 1
        self._cacheable_fp = None
        self._cacheable_gen = None
        if self.a_original.isChecked():
            # vista "antes": la foto tal cual, sin ajustes ni IA ni recorte
            self._start_render(RenderJob(path, self.base_cache[path], {},
                                         self.gen, self.signals,
                                         stale=self._stale_check(self.gen)))
            return
        edits = dict(self.current_edits)
        if self._preview_edits is not None:
            # pasando el raton por un preajuste: se ensena como quedaria, sin
            # guardarlo (la bandera evita que se cachee o sea la miniatura)
            edits = dict(self._preview_edits)
            edits["_preset_preview"] = True
        if self.show_mask:
            edits["_show_mask"] = True  # solo para esta pasada, no se guarda
        if self.crop_mode:
            edits["_skip_crop"] = True  # en la pestana Recorte se ve todo el marco
        if self.a_brush.isChecked():
            # el corrector pinta sobre la foto original, sin girar ni recortar;
            # y siempre a resolucion completa para que los trazos no se pierdan
            edits["_skip_geometry"] = True
            final = True
        base = self.base_cache[path]
        den = self.ai_cache.get(path)
        fac = self.face_cache.get(path)
        if not final:
            # borrador rapido a resolucion reducida; la calidad completa
            # llega sola cuando dejas de mover los ajustes
            base = self._small(path, "base", base)
            den = self._small(path, "den", den) if den is not None else None
            fac = self._small(path, "face", fac) if fac is not None else None
            if getattr(self, "_last_edit_key", None) not in self.DETAIL_KEYS:
                edits["_draft_skip_detail"] = True
            self.final_timer.start(450)
        else:
            self.final_timer.stop()

        # Solo se guarda el revelado de calidad y "normal": los borradores no
        # valen para volver a la foto, y las pasadas especiales (ver la
        # mascara, el marco de recorte, el corrector) llevan banderas `_...`
        # que cambian la imagen y no son lo que se quiere conservar.
        masks = self.mask_ai_cache.get(path)
        cacheable = final and not any(k.startswith("_") for k in edits)
        tag = None
        if cacheable:
            tag = self._render_tag(edits, den, fac, masks)
            hit = self._render_from_memory(path, tag, base, den, fac, masks)
            if hit is not None:
                # ya revelada y nada ha cambiado: se pinta y no se calcula nada
                self.on_preview_ready(path, self.gen, hit[0], hit[1])
                return
            self._cacheable_fp = (path, tag, base, den, fac, masks)
            self._cacheable_gen = self.gen

        # huella de lo que va ANTES de las mascaras: si el siguiente revelado
        # comparte esa parte (solo cambias una mascara), esta no se corta
        firma = (id(base), json.dumps(
            {k: v for k, v in edits.items() if k != "masks"},
            sort_keys=True, default=str))
        self._pre_firma = firma
        gen = self.gen
        self._start_render(RenderJob(
            path, base, edits, gen, self.signals,
            denoised=den, faced=fac, ai_masks=masks, cache_tag=tag,
            stale=self._stale_check(gen),
            stale_pre=lambda: (self.gen != gen
                               and self._pre_firma != firma)))

    def _stale_check(self, gen):
        """Testigo para el hilo de revelado: True cuando ya has pedido otro.

        `self.gen` sube con cada peticion; leerlo desde el hilo es solo mirar
        un numero. Antes, el revelado viejo se calculaba entero y se tiraba al
        llegar (on_preview_ready ya lo descartaba); ahora se corta en cuanto
        pasa por el siguiente punto de control y el hilo queda libre para el
        nuevo, que es lo que hacia que mover un ajuste de mascara pareciera
        tardar un segundo."""
        return lambda: self.gen != gen

    # ---------- vista de detalle: pixeles reales al acercarse ----------

    # Por debajo de 1.0 la vista previa tiene mas pixeles de los que caben en
    # pantalla y no hay nada que ganar; por encima se esta estirando. Las dos
    # cifras no son la misma para que el detalle no parpadee al rozar el limite
    DETAIL_ZOOM_ON = 1.05
    DETAIL_ZOOM_OFF = 0.95

    def _detail_blocked(self, edits):
        """Motivo por el que este revelado no se puede reproducir en el trozo,
        o None si se puede. La IA de ruido y rostros se calcula sobre la vista
        previa: a resolucion completa no existe, y mezclarla estirada dejaria
        el trozo mas blando que el resto — justo lo contrario de lo que busca."""
        if edits.get("ai_denoise") or edits.get("ai_face"):
            return "ruido o rostros con IA"
        for m in (edits.get("masks") or []):
            a = m.get("adjust") or {}
            if a.get("ai_denoise") or a.get("ai_face"):
                return "una máscara con IA"
        return None

    def _touch_detail(self):
        """Algo ha cambiado (zoom, encuadre o revelado): el trozo que hubiera
        ya no vale. Se pide otro, pero sin prisa: el temporizador espera a que
        termines el gesto."""
        self.detail_gen += 1
        if self.preview.zoom_scale() < self.DETAIL_ZOOM_OFF:
            self.detail_timer.stop()
            self.preview.clear_detail()
            return
        self.detail_timer.start()

    def _start_detail(self):
        path = self.current_path
        if (not path or path not in self.base_cache
                or self.preview.zoom_scale() < self.DETAIL_ZOOM_ON):
            return
        # las pasadas especiales pintan otra cosa (el velo de la mascara, el
        # marco de recorte, la foto sin ajustes): ahi el trozo no pega
        if (self.show_mask or self.crop_mode or self.a_original.isChecked()
                or self.a_brush.isChecked()):
            return
        if self._detail_blocked(self.current_edits):
            return
        box = self.preview.visible_box()
        if box is None:
            return
        if self.detail_busy:
            self.detail_pending = True   # se relanza al terminar el anterior
            return
        self.detail_busy = True
        self.detail_pending = False
        self.detail_gen += 1
        self.fast_pool.start(DetailJob(path, box, dict(self.current_edits),
                                       self.detail_gen, self,
                                       loader.is_raw(path)))

    def detail_source(self, path, edits, is_raw):
        """La foto entera a resolucion completa (ya girada y recortada) y sus
        medidas globales. Se llama desde el hilo del trabajo.

        Se guarda entre peticiones porque abrir el archivo cuesta casi un
        segundo y al mirar de cerca se piden muchos trozos seguidos. La copia
        se tira en cuanto cambias de foto o te alejas: son 150 MB por copia."""
        if self._detail_full[0] != path:
            self._detail_full = (path, loader.load_full(path))
        full = self._detail_full[1]
        if full is None:
            return None, None
        # la firma solo lleva lo que cambia el encuadre: mover la exposicion
        # no obliga a recortar y girar 12 megapixeles otra vez
        firma = (edits.get("rot90"), edits.get("flip_h"), edits.get("flip_v"),
                 edits.get("straighten"), tuple(edits.get("crop") or ()),
                 edits.get("profile"), edits.get("tone_map"))
        if self._detail_geo[0] != path or self._detail_geo[1] != firma:
            geo = engine.detail_geometry(full, edits)
            stats = engine.detail_stats(
                cv2.resize(geo, None, fx=0.25, fy=0.25,
                           interpolation=cv2.INTER_AREA),
                edits, is_raw, camera=loader.camera_tones(path),
                base=full[::4, ::4])
            self._detail_geo = (path, firma, geo, stats)
        return self._detail_geo[2], self._detail_geo[3]

    def _free_detail(self):
        """Suelta los 150 MB (o 300, si hay recorte) de la vista de detalle."""
        self._detail_full = (None, None)
        self._detail_geo = (None, None, None, None)

    def on_detail_ready(self, path, gen, image, rect):
        if gen == self.detail_gen and path == self.current_path:
            x0, y0, full_w, full_h = rect
            self.preview.set_detail(QPixmap.fromImage(image), x0, y0,
                                    full_w, full_h)

    def _on_detail_done(self):
        self.detail_busy = False
        if self._detail_full[0] not in (None, self.current_path):
            self._free_detail()   # cambiaste de foto mientras se revelaba
        if self.detail_pending:
            self.detail_pending = False
            self.detail_timer.start()

    def _final_render(self):
        """La pasada de calidad, cuando dejas de mover. Si la vista previa
        rapida aun esta en marcha, se espera a que termine: antes la de
        calidad la cortaba, y al soltar el pincel no se veia NADA hasta que
        acababa la de calidad (2-4 s con muchos ajustes)."""
        if self._render_busy:
            self.final_timer.start(120)
            return
        self.final_timer.setInterval(450)
        self.request_render(final=True)

    def _start_render(self, job):
        """Fila india: si ya hay un render en marcha, este espera su turno.
        Solo se guarda el ultimo pedido; los intermedios se descartan porque
        de todos modos llegarian obsoletos."""
        if self._render_busy:
            self._render_next = job
            return
        self._render_busy = True
        self.fast_pool.start(job)

    def _on_render_done(self):
        self._render_busy = False
        if self._render_next is not None:
            job, self._render_next = self._render_next, None
            self._render_busy = True
            self.fast_pool.start(job)

    # ---------- reduccion de ruido IA ----------

    def run_ai_denoise(self, _checked=False, path=None):
        if path is None:
            self.ai_paused = False   # lo pides tu: se acabo la pausa
        path = path or self.current_path
        if not path or path not in self.base_cache or path in self.ai_running:
            return
        if not ai.model_available():
            answer = QMessageBox.question(
                self, APP_NAME,
                "Hace falta descargar el modelo de IA (~91 MB) una sola vez.\n¿Descargar ahora?")
            if answer == QMessageBox.Yes:
                self.ai_pending_path = path
                self.ai_btn.setEnabled(False)
                self.pool.start(AIModelDownloadJob(self))
            return
        self.ai_running.add(path)
        self.ai_btn.setEnabled(False)
        self.pool.start(AIDenoiseJob(path, self.base_cache[path], self))
        self._update_busy()

    def on_ai_model_downloaded(self):
        # Llamado desde el hilo de descarga
        pending, self.ai_pending_path = self.ai_pending_path, None
        if ai.model_available() and pending:
            self.ai_running.add(pending)
            if pending in self.base_cache:
                self.pool.start(AIDenoiseJob(pending, self.base_cache[pending], self))
                return
            self.ai_running.discard(pending)
        self.signals.ai_ready.emit("")

    def on_ai_denoised(self, path, result):
        # Llamado desde el hilo de IA: guarda y avisa por señal.
        self.ai_running.discard(path)
        if result is not None:
            self.ai_cache[path] = result
            while len(self.ai_cache) > 4:
                self.ai_cache.popitem(last=False)
            self._maybe_precompute_full_denoise(path)
        self.signals.ai_ready.emit(path)

    def _maybe_precompute_full_denoise(self, path):
        """Nada mas terminar la vista previa, adelanta en segundo plano el
        mismo calculo a resolucion completa (ver AIDenoiseFullJob) para que
        Exportar no vuelva a esperar los minutos que ya esperaste aqui."""
        if path != self.current_path or path in self.ai_full_running:
            return
        if self.current_edits.get("heal_strokes") or self.current_edits.get("erase_ops"):
            return   # esos pasos cambian los pixeles de entrada antes del
                      # ruido IA: la huella de aqui no serviria en Exportar
        if not ai.model_available():
            return
        self.ai_full_running.add(path)
        self.pool.start(AIDenoiseFullJob(path, self))
        self._update_busy()

    def on_ai_full_denoised(self, path):
        # Llamado desde el hilo de IA: la exportacion de esta foto ya tiene
        # el ruido IA listo en el cache de disco (o se detuvo/fallo, y se
        # recalculara sin drama al exportar de verdad).
        self.ai_full_running.discard(path)
        self._update_busy()

    def _on_ai_status(self, msg):
        """Estado de los trabajos en segundo plano: barra inferior + pildora."""
        self.statusBar().showMessage(msg)
        self._last_status = msg
        if self.status_chip.isVisible():
            self.status_chip.show_text(msg)

    def _ai_busy(self):
        """Trabajos de IA en marcha (el decodificado no cuenta: es corto y
        no se puede detener)."""
        return (self.ai_running or self.face_running or self.heal_running
                or self.erase_running or self.mask_ai_running
                or self.face_parse_running or self.ai_full_running)

    def cancel_ai(self):
        """Detiene la IA en marcha: ✕ de la pildora o tecla Esc.

        Marca el testigo de parada (cada trabajo aborta en su proximo punto
        de control) y libera la interfaz al momento, sin esperarlos: el aro
        deja de girar y la app vuelve a ser usable aunque la GPU tarde unos
        segundos en soltar el paso que ya tenia entre manos. Lo calculado a
        medias se descarta.

        Ademas deja la IA "en pausa" para esta foto: si no, los procesos
        guardados (ruido, rostros, mascaras) se relanzarian solos al llegar
        el resultado vacio y volveriamos a empezar."""
        if not self._ai_busy():
            # nada que parar: al menos devolvemos la tarjeta grafica, que es
            # lo otro que se suele querer al pulsar aqui
            self.free_gpu(quiet=True)
            self.statusBar().showMessage(
                "No hay ningún trabajo de IA en marcha — modelos "
                "descargados de la tarjeta gráfica")
            return
        self.ai_cancel["stop"] = True
        self.ai_cancel = {"stop": False}   # los proximos trabajos, limpios
        self.ai_paused = True
        for running in (self.ai_running, self.face_running, self.heal_running,
                        self.erase_running, self.mask_ai_running,
                        self.face_parse_running, self.ai_full_running):
            running.clear()
        self._pending_ai_mask = None
        self._pending_face_part = None
        self.ai_btn.setEnabled(True)
        self.face_btn.setEnabled(True)
        self._last_status = ""
        self._update_busy()
        # si pides parar es porque quieres tu tarjeta de vuelta: ademas de
        # cortar el trabajo, se sueltan los modelos que tenia residentes
        self.free_gpu(quiet=True)
        self.statusBar().showMessage(
            "IA detenida y tarjeta gráfica liberada — puede tardar unos "
            "segundos en soltar el último paso")

    IDLE_FREE_MIN = 5   # minutos sin IA antes de devolver la GPU sola

    def free_gpu(self, quiet=False):
        """Descarga los modelos de IA de la tarjeta grafica."""
        self.idle_free_timer.stop()
        ai.release_all_sessions()
        if not quiet:
            self.statusBar().showMessage(
                f"Sin usar la IA {self.IDLE_FREE_MIN} min: modelos "
                "descargados de la tarjeta gráfica (se recargan solos "
                "cuando los vuelvas a usar)")

    def warm_up_heal(self):
        """Deja el corrector listo ANTES de que pintes.

        Crear la sesion de LaMa tarda ~11 s (medido) y, mientras lo hace,
        bloquea el interprete: la ventana se queda congelada aunque el
        trabajo corra en segundo plano. Antes eso pasaba justo despues de
        soltar el primer trazo — pintabas y la app se moria un rato, que es
        lo mas desconcertante posible. Ahora el peaje se paga al ELEGIR la
        herramienta, avisando de lo que va a ocurrir, y el primer trazo ya
        sale en ~1 s. Una sola vez por sesion."""
        if heal._session is not None or not heal.model_available():
            return
        aviso = QProgressDialog("Preparando el corrector…\n\n"
                                "Solo la primera vez: la ventana no "
                                "responderá unos segundos.",
                                None, 0, 0, self)
        aviso.setWindowTitle(APP_NAME)
        aviso.setWindowModality(Qt.WindowModal)
        aviso.setMinimumDuration(0)
        aviso.show()
        QApplication.processEvents()   # que el aviso se pinte ANTES del bloqueo
        try:
            heal._get_session()
        except Exception as exc:
            self.statusBar().showMessage(f"Corrector: no se pudo preparar — {exc}")
        aviso.close()
        self.statusBar().showMessage("Corrector listo: pinta y suelta para borrar")

    def show_models(self):
        """Ventana con todas las IAs del proyecto: cuales estan descargadas,
        cuanto ocupan, y botones para bajarlas o borrarlas."""
        from photoraw.ui.models_dialog import ModelsDialog
        if getattr(self, "_models_dialog", None) is None:
            self._models_dialog = ModelsDialog(self)
        self._models_dialog.refrescar()
        self._models_dialog.show()
        self._models_dialog.raise_()
        self._models_dialog.activateWindow()

    def _touch_ai_idle(self):
        """Reinicia la cuenta atras para devolver la GPU. Se llama cada vez
        que termina un trabajo: mientras encadenes ediciones con IA los
        modelos siguen calientes, y solo se sueltan si de verdad los dejas
        de usar."""
        if self._ai_busy():
            self.idle_free_timer.stop()
        else:
            self.idle_free_timer.start()

    def _update_busy(self):
        working = bool(self.ai_running or self.face_running
                       or self.heal_running or self.decoding
                       or self.mask_ai_running or self.face_parse_running
                       or self.erase_running)
        self.busy_bar.setVisible(working)
        # el boton de la barra solo se puede pulsar (y se pone rojo) cuando
        # hay IA que detener; el decodificado no cuenta, no se puede parar
        # el boton se pone rojo cuando hay IA que detener, pero se puede
        # pulsar siempre: en reposo te dice que no hay nada corriendo y te
        # devuelve la tarjeta grafica (antes parecia que "no hacia nada")
        stoppable = bool(self._ai_busy())
        if getattr(self, "_stop_red", None) != stoppable:
            self._stop_red = stoppable
            self.a_stop_ai.setIcon(self._stop_icon_busy if stoppable
                                   else self._stop_icon_idle)
        if working:
            self.status_chip.show_text(self._last_status or "Procesando…")
        else:
            self._last_status = ""
            self.status_chip.hide_chip()
        self._touch_ai_idle()

    # ---------- pincel corrector ----------

    def toggle_brush(self, on):
        if on and self.pick_btn.isChecked():
            self.pick_btn.setChecked(False)
        if on and self.curve_target_btn.isChecked():
            self.curve_target_btn.setChecked(False)
        if on and self.mix_target_btn.isChecked():
            self.mix_target_btn.setChecked(False)
        if on and self.mask_brush_btn.isChecked():
            self.mask_brush_btn.setChecked(False)
        if on and self.panel_stack.currentIndex() != 0:
            self.switch_panel("revelar")
        self.preview.set_brush_mode(on)
        for w in self._brush_widgets:
            w.setVisible(on)
        if on:
            self.warm_up_heal()   # el peaje de LaMa, antes de que pintes
        if not on:
            self.preview.clear_strokes()
        # El corrector pinta sobre la foto SIN girar ni recortar. Solo hace
        # falta reencuadrar si esa geometria cambia la imagen; si la foto no
        # esta recortada ni girada es la misma de siempre y se conserva el
        # zoom donde lo tuvieras. Antes saltaba a pantalla completa siempre,
        # justo cuando te habias acercado a la mota que ibas a borrar.
        self.fit_next = self._geometry_changes_image()
        self.request_render()

    def _geometry_changes_image(self):
        """¿El recorte/giro hacen que la foto revelada no coincida con la
        original? (las claves son las de engine._apply_geometry)"""
        e = self.current_edits
        return bool(e.get("crop") or int(e.get("rot90", 0) or 0)
                    or e.get("flip_h") or e.get("flip_v")
                    or float(e.get("straighten") or 0.0))

    def _brush_feel(self):
        """(dureza, flujo) del pincel de mascaras, en 0..1, para guardarlos
        en cada trazo: cada uno se queda con los que tenia al pintarse."""
        return (self.mask_brush_hard.value() / 100.0,
                self.mask_brush_flow.value() / 100.0)

    def on_stroke_moved(self):
        if ((self.mask_refine_sign or self.mask_brush_on)
                and not self.live_veil_timer.isActive()):
            self.live_veil_timer.start()

    def _live_mask_veil(self):
        """Mientras pintas Añadir/Restar o el pincel de mascara: el velo
        rojo se recalcula con el trazo que llevas, para ver EN EL MOMENTO
        que zona entra o sale (antes no se veia nada hasta soltar y esperar
        al revelado). Se ensena aunque «Ver mascara en rojo» este apagado;
        al soltar vuelve a lo que diga la casilla."""
        if not self.preview.has_strokes() and self.preview._current is None:
            return
        feel = self._brush_feel()
        if self.mask_refine_sign:
            m = self._mask_owner()
            if m is None:
                return
            nuevos = [[r, pts, self.mask_refine_sign, *feel]
                      for r, pts in self.preview.live_strokes()]
            m = dict(m, refine=list(m.get("refine") or []) + nuevos)
        elif self.mask_brush_on:
            sign = -1 if self.mask_brush_erase.isChecked() else 1
            nuevos = [[r, pts, sign, *feel]
                      for r, pts in self.preview.live_strokes()]
            m = self._current_mask()
            if (m is None or m.get("type") != "brush"
                    or self._intersect_target is not None):
                m = {"type": "brush", "strokes": nuevos}
            else:
                m = dict(m, strokes=list(m.get("strokes") or []) + nuevos)
        else:
            return
        self._show_mask_overlay(m, force=True)

    def on_strokes_changed(self):
        """Al soltar el raton: trazo de mascara o borrado del corrector."""
        if not self.preview.has_strokes():
            return
        self.ai_paused = False   # lo pides tu: se acabo la pausa
        if self.mask_refine_sign:
            strokes = [[r, pts, self.mask_refine_sign, *self._brush_feel()]
                       for r, pts in self.preview.take_strokes()]
            m = self._mask_owner()
            if m is None:
                self.statusBar().showMessage(
                    "Crea o selecciona primero una máscara")
                return
            m["refine"] = list(m.get("refine") or []) + strokes
            self._save_masks()
            self._veil_hold = True   # el velo sigue hasta que llegue la foto
            self._update_mask_overlay()
            self.request_render()
            return
        if self.mask_brush_on:
            sign = -1 if self.mask_brush_erase.isChecked() else 1
            strokes = [[r, pts, sign, *self._brush_feel()]
                       for r, pts in self.preview.take_strokes()]
            m = self._current_mask()
            if (m is None or m.get("type") != "brush"
                    or self._intersect_target is not None):
                self._create_mask({"type": "brush", "strokes": []})
                m = self._current_mask()
            m["strokes"] = list(m.get("strokes") or []) + strokes
            self._save_masks()
            self._veil_hold = True
            self._update_mask_overlay()
            self.request_render()
            return
        path = self.current_path
        if not path or path not in self.base_cache:
            return
        if path in self.heal_running:
            return  # se aplicara al terminar el borrado en curso
        # los trazos pequenos se rellenan al instante sin modelo; LaMa solo
        # hace falta para borrar cosas grandes
        h, w = self.base_cache[path].shape[:2]
        if (not heal.model_available()
                and heal.needs_model(self.preview.peek_strokes(), h, w)):
            answer = QMessageBox.question(
                self, APP_NAME,
                "Ese trazo es grande: hace falta descargar el modelo de borrado\n"
                "(~208 MB) una sola vez. ¿Descargar ahora?")
            if answer != QMessageBox.Yes:
                self.preview.clear_strokes()
                return
            try:
                heal.download_model()
            except Exception as exc:
                QMessageBox.warning(self, APP_NAME, f"Falló la descarga: {exc}")
                self.preview.clear_strokes()
                return
        strokes = self.preview.take_strokes()
        # instantanea para Ctrl+Z: base actual y cuantos trazos habia
        stack = self.heal_undo.setdefault(path, [])
        stack.append((len(self.current_edits.get("heal_strokes", [])),
                      len(self.current_edits.get("erase_ops", [])),
                      self.base_cache[path].astype(np.float16)))
        if len(stack) > 10:
            stack.pop(0)
        self.current_edits["heal_strokes"] = (
            list(self.current_edits.get("heal_strokes", [])) + strokes)
        self.store.set(path, self.current_edits)
        self.heal_running.add(path)
        self.pool.start(HealJob(path, self.base_cache[path], strokes, self))
        self._update_busy()

    # ---------- deshacer / rehacer ----------
    # Lo que se apunta son los AJUSTES de la foto (deslizadores, curvas,
    # mascaras, recorte, perfil...). Los borrados del corrector y del borrado
    # generativo cambian la propia foto y tienen su deshacer aparte.
    _HIST_FUERA = ("heal_strokes", "erase_ops")

    def _hist_snap(self):
        return copy.deepcopy({k: v for k, v in self.current_edits.items()
                              if k not in self._HIST_FUERA})

    def _commit_history(self):
        path = self.current_path
        if not path or self._hist_last is None:
            return
        snap = self._hist_snap()
        if snap == self._hist_last:
            return
        h = self._hist.setdefault(path, {"undo": [], "redo": []})
        h["undo"].append(self._hist_last)
        del h["undo"][:-100]          # los ultimos 100 pasos
        h["redo"].clear()
        self._hist_last = snap

    def _hist_restore(self, snap):
        path = self.current_path
        geo = ("crop", "straighten", "rot90", "flip_h", "flip_v")
        cambia_geo = any(snap.get(k) != self.current_edits.get(k) for k in geo)
        nuevo = copy.deepcopy(snap)
        for k in self._HIST_FUERA:
            if k in self.current_edits:
                nuevo[k] = self.current_edits[k]
        self.current_edits = engine.full_edits(nuevo)
        self._hist_last = self._hist_snap()
        self._hist_restoring = True
        try:
            self.store.set(path, self.current_edits)
        finally:
            self._hist_restoring = False
        self._sync_sliders()
        self._refresh_mask_list()
        self._update_mask_overlay()
        if self.crop_mode:
            self.preview.set_crop_rect(self.current_edits.get("crop") or None)
        if cambia_geo:
            self.fit_next = True
        self._update_film_icon(path)
        self.request_render()

    def undo_any(self):
        if self.a_brush.isChecked():
            self.undo_heal()
            return
        if self._hist_timer.isActive():   # el ultimo cambio aun sin apuntar
            self._hist_timer.stop()
            self._commit_history()
        h = self._hist.get(self.current_path)
        if not h or not h["undo"]:
            self.statusBar().showMessage("Nada que deshacer")
            return
        h["redo"].append(self._hist_snap())
        self._hist_restore(h["undo"].pop())
        self.statusBar().showMessage(
            f"Deshecho · quedan {len(h['undo'])} pasos (Ctrl+Y rehace)")

    def redo_any(self):
        if self._hist_timer.isActive():
            self._hist_timer.stop()
            self._commit_history()
        h = self._hist.get(self.current_path)
        if not h or not h["redo"]:
            self.statusBar().showMessage("Nada que rehacer")
            return
        h["undo"].append(self._hist_snap())
        self._hist_restore(h["redo"].pop())
        self.statusBar().showMessage("Rehecho")

    def undo_heal(self):
        path = self.current_path
        stack = self.heal_undo.get(path)
        if not stack:
            self.statusBar().showMessage("Nada que deshacer")
            return
        if path in self.heal_running or path in self.erase_running:
            self.statusBar().showMessage("Espera a que termine el borrado en curso")
            return
        n_strokes, n_erase, snapshot = stack.pop()
        self.base_cache[path] = snapshot.astype(np.float32)
        self.current_edits["heal_strokes"] = \
            list(self.current_edits.get("heal_strokes", []))[:n_strokes]
        self.current_edits["erase_ops"] = \
            list(self.current_edits.get("erase_ops", []))[:n_erase]
        self.store.set(path, self.current_edits)
        self.ai_cache.pop(path, None)
        self.face_cache.pop(path, None)
        if not self.current_edits["heal_strokes"]:
            self.healed.discard(path)
        if not self.current_edits["erase_ops"]:
            self.erased.discard(path)
        self.statusBar().showMessage("Borrado deshecho")
        self.request_render()
        self._autorun_ai(path)

    # ---------- borrado generativo ----------

    def run_generative_erase(self):
        self.ai_paused = False   # lo pides tu: se acabo la pausa
        if self.erase_alive:
            # tipico tras Detener: el hilo anterior sigue en la GPU. Lanzar
            # otro cargaria dos veces el modelo (~2 GB cada uno) y la 4070
            # de 8 GB se desbordaria, que es justo lo que la vuelve lentisima
            self.statusBar().showMessage(
                "Espera unos segundos: el borrado anterior aún está "
                "soltando la tarjeta gráfica")
            return
        path = self.current_path
        m = self._mask_owner()
        if m is None:
            self.statusBar().showMessage(
                "Selecciona la máscara que cubre lo que quieres borrar")
            return
        if not path or path not in self.base_cache:
            return
        if path in self.erase_running:
            self.statusBar().showMessage("Ya hay un borrado en marcha…")
            return
        if not generative.model_available():
            if QMessageBox.question(
                    self, APP_NAME,
                    "Hace falta descargar el modelo generativo (~2 GB) una "
                    "sola vez.\nPuede tardar bastante. ¿Descargar ahora?") \
                    != QMessageBox.Yes:
                return
            dl = QProgressDialog("Descargando modelo generativo…",
                                 None, 0, 100, self)
            dl.setWindowModality(Qt.WindowModal)
            dl.setMinimumDuration(0)
            try:
                generative.download_model(
                    lambda p: (dl.setValue(int(p * 100)),
                               QApplication.processEvents()))
            except Exception as exc:
                dl.close()
                QMessageBox.warning(self, APP_NAME, f"Falló la descarga: {exc}")
                return
            dl.close()
        base = self.base_cache[path]
        h, w = base.shape[:2]
        e = engine.full_edits(self.current_edits)
        wmap = engine.mask_weight_base(m, e, h, w,
                                       self.mask_ai_cache.get(path))
        if wmap is None:
            self.statusBar().showMessage(
                "La máscara IA aún se está calculando — prueba en un momento")
            return
        if float(wmap.max()) <= 0.5:
            self.statusBar().showMessage("La máscara no cubre nada que borrar")
            return
        # instantanea para Ctrl+Z, como el corrector
        stack = self.heal_undo.setdefault(path, [])
        stack.append((len(self.current_edits.get("heal_strokes", [])),
                      len(self.current_edits.get("erase_ops", [])),
                      base.astype(np.float16)))
        if len(stack) > 10:
            stack.pop(0)
        op = {"map": generative.encode_map(wmap),
              "seed": int(np.random.default_rng().integers(1, 2**31))}
        self.current_edits["erase_ops"] = (
            list(self.current_edits.get("erase_ops", [])) + [op])
        self.store.set(path, self.current_edits)
        self.erase_running.add(path)
        self.erase_alive += 1
        # la base ya lleva los borrados anteriores: solo se aplica el nuevo.
        # drop_on_cancel: si lo detienes, este borrado no debe quedar guardado
        self.pool.start(EraseJob(path, base, [op], self, drop_on_cancel=True))
        self._update_busy()
        self.statusBar().showMessage(
            "Borrado generativo en marcha… (unos segundos · Esc o ✕ para parar)")

    def _autorun_erase(self, path):
        """Re-aplica los borrados generativos guardados al reabrir la foto.
        Devuelve True si lanzo el trabajo (encadena la demas IA al acabar)."""
        if self.ai_paused or self.erase_alive:
            return False   # detenida a proposito (o el hilo anterior sigue
                           # soltando la GPU): el borrado guardado espera
        ops = self.current_edits.get("erase_ops")
        if (ops and path not in self.erased
                and path not in self.erase_running
                and path in self.base_cache
                and generative.model_available()):
            self.erase_running.add(path)
            self.erase_alive += 1
            self.pool.start(EraseJob(path, self.base_cache[path],
                                     list(ops), self))
            self._update_busy()
            return True
        return False

    def on_erased(self, path, result, union_map):
        # Llamado desde el hilo de trabajo: guarda y avisa por señal.
        # Aqui acaba el trabajo de verdad (tambien si se detuvo): a partir
        # de ahora la GPU esta libre para otro borrado.
        self.erase_alive = max(self.erase_alive - 1, 0)
        self.erase_running.discard(path)
        if result is not None:
            self.base_cache[path] = result
            self.erased.add(path)
            # igual que el corrector: la zona borrada se copia a las caches
            # IA en vez de recalcularlas enteras
            if union_map is not None:
                blend = cv2.GaussianBlur(union_map, (0, 0), 4)[..., None]
                for cache in (self.ai_cache, self.face_cache):
                    arr = cache.get(path)
                    if arr is not None and arr.shape == result.shape:
                        cache[path] = arr * (1.0 - blend) + result * blend
            self.small_cache = {k: v for k, v in self.small_cache.items()
                                if k[0] != path}
        self.signals.erase_ready.emit(path)

    def _drop_heal_strokes(self, path, strokes):
        """Igual que _drop_erase_ops, para los trazos del corrector que se
        quedaron sin aplicar al detener el trabajo."""
        if path != self.current_path or not self.store:
            return
        self.current_edits["heal_strokes"] = [
            s for s in self.current_edits.get("heal_strokes", [])
            if not any(s is dropped for dropped in strokes)]
        self.store.set(path, self.current_edits)
        stack = self.heal_undo.get(path)
        if stack:
            stack.pop()

    def _drop_erase_ops(self, path, ops):
        """Quita del historial un borrado generativo que se detuvo a medias:
        no llego a aplicarse, asi que no debe quedar guardado ni reintentarse
        al reabrir la foto. Tambien sobra su instantanea de Ctrl+Z."""
        if path != self.current_path or not self.store:
            return
        self.current_edits["erase_ops"] = [
            o for o in self.current_edits.get("erase_ops", [])
            if not any(o is dropped for dropped in ops)]
        self.store.set(path, self.current_edits)
        stack = self.heal_undo.get(path)
        if stack:
            stack.pop()

    def on_erase_ready(self, path):
        req, self.erase_undo_request = self.erase_undo_request, None
        if req is not None and req[0] == path:
            self._drop_erase_ops(path, req[1])
        self._update_busy()
        if path != self.current_path or self.ai_paused:
            return   # detenido: ni mensaje de "listo" ni encadenar mas IA
        self.statusBar().showMessage("Borrado generativo: listo")
        self.request_render()
        self._autorun_ai(path)

    def on_healed(self, path, result, strokes):
        # Llamado desde el hilo de trabajo: guarda y avisa por señal.
        self.heal_running.discard(path)
        if result is not None:
            self.base_cache[path] = result
            self.healed.add(path)
            # en vez de recalcular la IA de ruido/rostros (varios segundos),
            # se copia la zona corregida a sus caches: el relleno ya sale
            # limpio y el resto de la foto no cambio
            h, w = result.shape[:2]
            mask = heal.rasterize_strokes(strokes, h, w)
            blend = cv2.GaussianBlur((mask > 0).astype(np.float32),
                                     (0, 0), 4)[..., None]
            for cache in (self.ai_cache, self.face_cache):
                arr = cache.get(path)
                if arr is not None and arr.shape == result.shape:
                    cache[path] = arr * (1.0 - blend) + result * blend
            # las copias reducidas del borrador quedan obsoletas
            self.small_cache = {k: v for k, v in self.small_cache.items()
                                if k[0] != path}
        self.signals.heal_ready.emit(path)

    def on_heal_ready(self, path):
        req, self.heal_undo_request = self.heal_undo_request, None
        if req is not None and req[0] == path:
            self._drop_heal_strokes(path, req[1])
        self._update_busy()
        if path != self.current_path or self.ai_paused:
            return   # detenido: ni mensaje de "listo" ni encadenar mas IA
        self.statusBar().showMessage("Corrector: listo")
        self.request_render()
        if not self._autorun_erase(path):
            self._autorun_ai(path)
        # si el usuario pinto mas trazos mientras se procesaba, van ahora
        if self.preview.has_strokes():
            self.on_strokes_changed()

    def _autorun_ai(self, path):
        """Relanza los procesos IA guardados de la foto si aun no hay cache."""
        if self.ai_paused:
            return   # acabas de pulsar Detener: no volver a arrancarla sola
        masks = self.current_edits.get("masks") or []
        tipos = set().union(*(engine.mask_kinds(m) for m in masks))
        adj = [m.get("adjust") or {} for m in masks]
        need_den = any(a.get("ai_denoise") for a in adj)
        need_fac = any(a.get("ai_face") for a in adj)
        if ((self.current_edits.get("ai_denoise") or need_den)
                and path not in self.ai_cache
                and path not in self.ai_running
                and ai.model_available()):
            if not self.current_edits.get("ai_denoise"):
                self._ai_from_mask.add((path, "ai_denoise"))
            self.run_ai_denoise(path=path)
        if ((self.current_edits.get("ai_face") or need_fac)
                and path not in self.face_cache
                and path not in self.no_faces
                and path not in self.face_running
                and faces.models_available()):
            if not self.current_edits.get("ai_face"):
                self._ai_from_mask.add((path, "ai_face"))
            self.run_ai_faces(path=path)
        # mapas de las mascaras IA guardadas (sujeto/fondo y retrato)
        cache = self.mask_ai_cache.get(path) or {}
        if (tipos & {"subject", "background"}
                and cache.get("subject") is None
                and path not in self.mask_ai_running
                and masks_ai.model_available()):
            self.mask_ai_running.add(path)
            self.pool.start(MaskAIJob(path, self.base_cache[path], self))
        if ("sky" in tipos
                and cache.get("sky") is None
                and (path, "sky") not in self.mask_ai_running
                and masks_ai.sky_available()):
            self.mask_ai_running.add((path, "sky"))
            self.pool.start(MaskAIJob(path, self.base_cache[path], self, "sky"))
        if ("depth" in tipos
                and cache.get("depth") is None
                and (path, "depth") not in self.mask_ai_running
                and masks_ai.depth_available()):
            self.mask_ai_running.add((path, "depth"))
            self.pool.start(MaskAIJob(path, self.base_cache[path], self, "depth"))
        if ("face_part" in tipos
                and cache.get("face_labels") is None
                and path not in self.face_parse_running
                and face_parse.model_available()):
            self.face_parse_running.add(path)
            self.pool.start(FaceParseJob(path, self.base_cache[path], self))

    # ---------- retoque de rostros IA ----------

    def on_face_model_changed(self, index):
        faces.set_model("CodeFormer" if index == 0 else "GFPGAN")
        self.face_cache.clear()  # los resultados del otro modelo ya no valen
        self.statusBar().showMessage(
            f"Modelo de rostros: {faces.current_model()} — vuelve a pulsar Retocar")

    def run_ai_faces(self, _checked=False, path=None):
        if path is None:
            self.ai_paused = False   # lo pides tu: se acabo la pausa
        path = path or self.current_path
        if not path or path not in self.base_cache or path in self.face_running:
            return
        if not faces.models_available():
            answer = QMessageBox.question(
                self, APP_NAME,
                "Hace falta descargar los modelos de rostros (~90 MB) una sola vez.\n"
                "¿Descargar ahora?")
            if answer != QMessageBox.Yes:
                return
            try:
                faces.download_models()
            except Exception as exc:
                QMessageBox.warning(self, APP_NAME, f"Falló la descarga: {exc}")
                return
        self.face_running.add(path)
        self.face_btn.setEnabled(False)
        self.pool.start(AIFaceJob(path, self.base_cache[path], self))
        self._update_busy()

    def on_ai_faces_done(self, path, result, n_faces):
        # Llamado desde el hilo de IA: guarda y avisa por señal.
        self.face_running.discard(path)
        if result is not None:
            self.face_cache[path] = result
            while len(self.face_cache) > 4:
                self.face_cache.popitem(last=False)
        elif n_faces == 0:
            # sin caras: se anota para no volver a buscarlas cada vez que se
            # abre esta foto (el ajuste de rostros sigue guardado en ella)
            self.no_faces.add(path)
        self._last_face_count = n_faces
        self.signals.face_ready.emit(path)

    def on_face_ready(self, path):
        self.face_btn.setEnabled(True)
        self._update_busy()
        if not path or path != self.current_path:
            return
        if path in self.face_cache:
            from_mask = (path, "ai_face") in self._ai_from_mask
            self._ai_from_mask.discard((path, "ai_face"))
            if not self.current_edits.get("ai_face") and not from_mask:
                self.current_edits["ai_face"] = 100.0
                self.store.set(path, self.current_edits)
                self._sync_sliders()
            n = getattr(self, "_last_face_count", 0)
            self.statusBar().showMessage(f"IA rostros: {n} cara(s) retocada(s)")
            self.request_render()

    def on_ai_ready(self, path):
        self.ai_btn.setEnabled(True)
        self._update_busy()
        if not path or path != self.current_path:
            return
        if path in self.ai_cache:
            from_mask = (path, "ai_denoise") in self._ai_from_mask
            self._ai_from_mask.discard((path, "ai_denoise"))
            if not self.current_edits.get("ai_denoise") and not from_mask:
                self.current_edits["ai_denoise"] = 100.0
                self.store.set(path, self.current_edits)
                self._sync_sliders()
            device = "GPU" if ai.gpu_in_use() else "CPU"
            self.statusBar().showMessage(f"IA: listo ({device})")
            self.request_render()

    # ---- histograma / vectorscopio ----

    def _toggle_scope(self, on):
        self.vectorscope.setVisible(on)
        if on and self._hist_arr is not None:
            self.vectorscope.set_image(self._hist_arr)

    def _pixel_at(self, fx, fy):
        arr = self._hist_arr
        if arr is None:
            return None
        h, w = arr.shape[:2]
        x = min(max(int(fx * w), 0), w - 1)
        y = min(max(int(fy * h), 0), h - 1)
        v = arr[y, x, :3].astype(np.float32)
        return v / 255.0 if arr.dtype == np.uint8 else v

    def _on_photo_hover(self, fx, fy):
        rgb = self._pixel_at(fx, fy)
        if rgb is None:
            return
        r, g, b = (f"{v * 100:.1f}".replace(".", ",") for v in rgb)
        self.rgb_readout.setText(f"R  {r}    G  {g}    B  {b}  %")
        self.histogram.set_marker(rgb)
        if self.vectorscope.isVisible():
            self.vectorscope.set_hover(rgb)

    def _on_photo_leave(self):
        self.rgb_readout.setText(" ")
        self.histogram.set_marker(None)
        self.vectorscope.set_hover(None)

    def _update_color_clip(self, arr):
        """Marca con «!» los colores del mezclador que se estan pasando."""
        a = arr[..., :3]
        if a.dtype != np.uint8:
            a = (np.clip(a, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
        informe, mapa = engine.color_clip(a)
        self._color_clip = (informe, mapa)
        avisos = engine.color_clip_warns(informe)
        for key, label, _color in HSL_BAND_INFO:
            btn = self.band_buttons[key]
            if key in avisos:
                pz, _pf = avisos[key]
                btn.setText("!")
                btn.setToolTip(
                    f"{label}: SE ESTÁ PASANDO\n"
                    f"El {pz:.0f} % de lo que es {label.lower()} en la foto ha "
                    f"perdido su textura\n(se ve como una mancha lisa).\n"
                    f"Baja su Saturación o su Luminancia. Con ⚠ ves dónde.")
            else:
                btn.setText("")
                btn.setToolTip(label)

    def _update_clip_overlay(self):
        """Marca en la foto lo recortado: azul lo que se va a negro puro,
        rojo lo quemado (algun canal al tope), como la J de Lightroom."""
        arr = self._hist_arr
        on = self.histogram.clip_on
        ver_color = (self.color_clip_btn.isChecked()
                     and self._color_clip[1] is not None)
        if arr is None or not (on["low"] or on["high"] or ver_color):
            self.preview.set_clip_overlay(None)
            return
        a = arr[..., :3]
        if a.dtype != np.uint8:
            a = (np.clip(a, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
        h, w = a.shape[:2]
        bgra = np.zeros((h, w, 4), np.uint8)
        # fuerte: los TRES canales perdidos (negro o blanco sin detalle).
        # Suave: solo algun canal; en un rojo intenso el azul a 0 no es
        # una sombra perdida, y pintarlo entero confundia
        if on["low"]:
            bgra[a.min(-1) == 0] = (255, 90, 30, 70)
            bgra[a.max(-1) == 0] = (255, 90, 30, 255)
        if on["high"]:
            bgra[a.max(-1) == 255] = (40, 40, 255, 70)
            bgra[a.min(-1) == 255] = (40, 40, 255, 255)
        if ver_color:
            mapa = cv2.resize(self._color_clip[1].astype(np.uint8), (w, h),
                              interpolation=cv2.INTER_NEAREST).astype(bool)
            bgra[mapa] = (0, 230, 255, 255)   # amarillo
        # QImage con alfa sin premultiplicar
        self._clip_buf = np.ascontiguousarray(bgra)
        self._clip_buf = np.ascontiguousarray(bgra)
        img = QImage(self._clip_buf.data, w, h, w * 4,
                     QImage.Format_ARGB32).copy()
        pw = self.preview._item.pixmap().width()
        self.preview.set_clip_overlay(img, pw / w if w else 1.0)

    def on_preview_ready(self, path, gen, image, arr=None):
        if gen == self.gen and path == self.current_path:
            # Mismo `gen` = nada ha cambiado desde que se pidio, asi que este
            # revelado sigue siendo el que toca y se puede guardar
            if self._cacheable_gen == gen and arr is not None:
                self._store_render(path, image, arr)
            self.preview.set_photo(QPixmap.fromImage(image), fit=self.fit_next)
            self.fit_next = False
            if self.a_compare.isChecked():
                self._request_before()
                self._sync_before()
            # el revelado es nuevo: si estabas mirando de cerca, hay que
            # rehacer tambien el trozo a resolucion completa
            self._touch_detail()
            if arr is not None:
                self.histogram.set_image(arr)
                self._hist_arr = arr
                self._update_color_clip(arr)
                if self.vectorscope.isVisible():
                    self.vectorscope.set_image(arr)
                self._update_clip_overlay()
                self._sync_curve_hist()
            if self.crop_mode:
                self.preview.set_crop_rect(self.current_edits.get("crop") or None)
            elif not (self.show_mask or self.a_original.isChecked()
                      or self.a_brush.isChecked()
                      or self._preview_edits is not None):
                # se guarda como miniatura del revelado; _update_film_icon
                # decide si toca ensenarla o dejar la de la camara
                self._update_film_icon(path, image, rendered=True)
            # ya se ve la foto con el trazo aplicado: el velo de apoyo se va
            self._veil_hold = False
            if self.panel_stack.currentIndex() == 2:
                self._throttle_overlay()

    # ---------- ajustes ----------

    _STYLE_BTN_OFF = (
        "QPushButton { background: #3a3a3a; color: #888; border: 1px solid #555;"
        " border-radius: 3px; font-weight: bold; font-size: 11px; }"
        "QPushButton:hover { background: #4a6a8a; color: #fff; }")
    _STYLE_BTN_ON = (
        "QPushButton { background: #2a6aa8; color: #fff; border: 1px solid #4a9ae8;"
        " border-radius: 3px; font-weight: bold; font-size: 11px; }"
        "QPushButton:hover { background: #3a7ab8; }")

    def _update_auto_btn_style(self, btn, active):
        btn.setStyleSheet(self._STYLE_BTN_ON if active else self._STYLE_BTN_OFF)

    def _auto_exposure(self, key):
        """Calcula la exposicion optima y aplica al slider."""
        if key != "exposure" or not self.current_path:
            return
        base = self.base_cache.get(self.current_path)
        if base is None:
            return
        btn = self._auto_exp_btn
        # Toggle: si ya esta activo, desactivar (volver a 0)
        if btn and getattr(self, '_auto_exp_active', False):
            self.current_edits["exposure"] = 0.0
            slider = self.sliders.get("exposure")
            if slider:
                slider.blockSignals(True)
                slider.setValue(0)
                slider.blockSignals(False)
            vl = self.value_labels.get("exposure")
            if vl:
                vl.setText("0")
            self._auto_exp_active = False
            if btn:
                self._update_auto_btn_style(btn, False)
            if self.current_path:
                self.store.set(self.current_path, self.current_edits)
            self._throttle_render()
            return
        
        # Calcular EV optimo sobre la foto YA renderizada con tus ajustes
        # actuales (perfil, correccion automatica del RAW al abrir, etc.)
        # con la propia exposicion en 0: mide cuanto le falta o le sobra
        # DESPUES de esas correcciones, para no aplicarlas dos veces.
        probe_edits = {**self.current_edits, "exposure": 0.0,
                       "_draft_skip_detail": True}
        is_raw = loader.is_raw(self.current_path)
        rendered = engine.apply_edits(
            base, probe_edits, is_raw=is_raw,
            camera=loader.camera_tones(self.current_path),
            wb_color=wb.camera_color(self.current_path))
        ev = engine.auto_exposure(rendered.astype(np.float32) / 255.0)
        
        # Aplicar al slider de exposicion
        self.current_edits["exposure"] = ev
        slider = self.sliders.get("exposure")
        if slider:
            slider.blockSignals(True)
            slider.setValue(int(round(ev * 100.0)))
            slider.blockSignals(False)
        vl = self.value_labels.get("exposure")
        if vl:
            vl.setText(f"{ev:.2f}".rstrip("0").rstrip("."))
        
        # Activar boton
        self._auto_exp_active = True
        if btn:
            self._update_auto_btn_style(btn, True)
        if self.current_path:
            self.store.set(self.current_path, self.current_edits)
        self._throttle_render()

    def on_slider(self, key, value, scale, val_label):
        if self.a_original.isChecked():
            self.a_original.setChecked(False)  # mover un ajuste vuelve a la edición
        self._last_edit_key = key
        if key in ("temperature", "tint") and getattr(self, "_wb_color", None):
            self._on_wb_slider(key, value)
            return
        if key == "straighten":
            real = _straighten_from_pos(value)
            self.current_edits[key] = real
            val_label.setText(_straighten_text(real))
            slider = self.sliders.get("straighten")
            if slider is not None and slider.isSliderDown():
                # arrastrando: solo se gira lo que ya se ve; se revela al soltar
                a0 = getattr(self, "_straighten_drag0", 0.0)
                self.preview.set_live_rotation(-(real - a0))
                return
            if self.current_path:
                self.store.set(self.current_path, self.current_edits)
            self.fit_next = True      # cambia el encuadre: la foto entera a la vista
            self._throttle_render()
            return
        real = value / scale
        self.current_edits[key] = real
        val_label.setText(f"{real:.2f}".rstrip("0").rstrip(".") if scale != 1.0 else str(int(real)))
        if key == "exposure" and self._auto_exp_btn and getattr(self, '_auto_exp_active', False):
            self._auto_exp_active = False
            self._update_auto_btn_style(self._auto_exp_btn, False)
        if key == "sharp_masking":
            self.show_mask = bool(QApplication.keyboardModifiers() & Qt.AltModifier)
        if key.startswith("p_"):
            self._sync_parametric_view()
        if self.current_path:
            self.store.set(self.current_path, self.current_edits)
        self._throttle_render()

    def _end_mask_view(self):
        if self.show_mask:
            self.show_mask = False
            self.request_render()

    # --- Balance de blancos en Kelvin (RAW) -----------------------------
    # En un RAW los deslizadores de Temperatura y Matiz dejan de ser un tinte
    # relativo (-100..100) y pasan a mostrar el balance REAL: arrancan en el
    # que uso la camara al disparar (ver wb.py). Se guardan en wb_temp /
    # wb_tint; wb_temp 0 = "como se disparo". En JPG siguen siendo relativos,
    # igual que en Lightroom.
    # Posicion del deslizador de temperatura: lineal en mireds (1e6/K), que
    # es como el ojo nota los cambios — con Kelvin lineales, de 2000 a 6000 K
    # (donde esta todo lo interesante) cabria en una decima parte del recorrido
    @staticmethod
    def _kelvin_to_pos(k):
        return int(round((500.0 - 1e6 / k) / 0.48))

    @staticmethod
    def _pos_to_kelvin(p):
        return int(round(1e6 / (500.0 - p * 0.48) / 10.0) * 10)

    def _wb_now(self):
        """(Kelvin, matiz) actuales de la foto: los elegidos o los de disparo."""
        e = self.current_edits
        if e.get("wb_temp"):
            return int(e["wb_temp"]), int(round(e.get("wb_tint", 0.0)))
        return self._wb_color.as_shot

    def _on_wb_slider(self, key, value):
        temp, tint = self._wb_now()
        if key == "temperature":
            temp = self._pos_to_kelvin(value)
        else:
            tint = int(value)
        ts = self.sliders["temperature"]
        if ts.value() == ts.default_value and tint == self._wb_color.as_shot[1]:
            # de vuelta al punto de disparo (doble clic): "como se disparo"
            # exacto, no el Kelvin redondeado de la posicion del deslizador
            self.current_edits["wb_temp"] = self.current_edits["wb_tint"] = 0.0
            temp, tint = self._wb_color.as_shot
        else:
            self.current_edits["wb_temp"] = float(temp)
            self.current_edits["wb_tint"] = float(tint)
        self._show_wb_labels(temp, tint)
        if self.current_path:
            self.store.set(self.current_path, self.current_edits)
        self._throttle_render()

    def _show_wb_labels(self, temp, tint):
        self.value_labels["temperature"].setText(f"{temp}K")
        self.value_labels["tint"].setText(f"{tint:+d}" if tint else "0")

    def _sync_wb_mode(self):
        """Pone los dos deslizadores en Kelvin (RAW con datos de color) o en
        relativo (el resto). Va ANTES de dar valores: setValue recorta al
        rango que tenga el deslizador en ese momento."""
        path = self.current_path
        c = wb.camera_color(path) if path and loader.is_raw(path) else None
        self._wb_color = c
        ts, ns = self.sliders["temperature"], self.sliders["tint"]
        # "50000K" no cabe en los 42 px del resto; mas ancho saca una barra
        # de desplazamiento horizontal en el panel
        self.value_labels["temperature"].setFixedWidth(48 if c else 42)
        # Cambiar el rango RECORTA el valor y Qt lo avisa como si lo hubieras
        # movido tu: al pasar de un RAW (Temperatura en la posicion ~400 de la
        # escala Kelvin) a un JPG (-100..100) quedaba en +100 y se GUARDABA en
        # el JPG. Por eso los rangos se cambian sin avisar a nadie.
        ts.blockSignals(True); ns.blockSignals(True)
        if c is None:
            ts.setRange(-100, 100); ns.setRange(-100, 100)
            ts.blockSignals(False); ns.blockSignals(False)
            ts.default_value = ns.default_value = 0
            ts.setToolTip(""); ns.setToolTip("")
            return
        e = self.current_edits
        # ediciones de antes, con el tinte relativo: se pasan a Kelvin a ojo
        # (+100 era como calentar un paso) para no perderlas
        if not e.get("wb_temp") and (e.get("temperature") or e.get("tint")):
            k0, t0 = c.as_shot
            e["wb_temp"] = float(round(k0 * 2.0 ** (e.get("temperature", 0.0) / 100.0)))
            e["wb_tint"] = float(round(t0 + e.get("tint", 0.0) * 0.6))
            e["temperature"] = e["tint"] = 0.0
            self.store.set(path, e)
        ts.setRange(0, 1000); ns.setRange(-150, 150)
        ts.blockSignals(False); ns.blockSignals(False)
        ts.default_value = self._kelvin_to_pos(c.as_shot[0])
        ns.default_value = c.as_shot[1]
        disparo = f"Al disparar: {c.as_shot[0]} K, matiz {c.as_shot[1]:+d}\n" \
                  "Doble clic para volver a él."
        ts.setToolTip(disparo); ns.setToolTip(disparo)
        temp, tint = self._wb_now()
        for s, v in ((ts, self._kelvin_to_pos(temp)), (ns, tint)):
            s.blockSignals(True)
            s.setValue(v)
            s.blockSignals(False)
        self._show_wb_labels(temp, tint)

    def _sync_sliders(self):
        self._sync_wb_mode()
        self._sync_logo_controls()
        for item in (SLIDERS + PARAM_SLIDERS + PC_SLIDERS + CROP_SLIDERS):
            key = item[0]
            if self._wb_color and key in ("temperature", "tint"):
                continue
            scale = item[4]
            slider = self.sliders[key]
            if key == "straighten":
                v = float(self.current_edits.get(key, 0.0) or 0.0)
                slider.blockSignals(True)
                slider.setValue(_straighten_to_pos(v))
                slider.blockSignals(False)
                self.value_labels[key].setText(_straighten_text(v))
                continue
            slider.blockSignals(True)
            slider.setValue(int(round(self.current_edits.get(key, 0.0) * scale)))
            slider.blockSignals(False)
            v = self.current_edits.get(key, 0.0)
            self.value_labels[key].setText(
                f"{v:.2f}".rstrip("0").rstrip(".") if scale != 1.0 else str(int(v)))
        self._sync_curve_widget()
        if hasattr(self, "hsl_sliders"):
            self._sync_hsl_sliders()
            self._update_pc_swatch()
        if hasattr(self, "profile_combo"):
            keys = [k for _l, k in PROFILE_OPTIONS]
            # el alias deja el menu de acuerdo con lo que se revela de verdad
            # (una foto guardada con el viejo "Plano" marca ahora RAW)
            perfil = self.current_edits.get("profile", "standard")
            perfil = engine.PROFILE_ALIASES.get(perfil, perfil)
            idx = keys.index(perfil) if perfil in keys else 0
            self.profile_combo.blockSignals(True)
            self.profile_combo.setCurrentIndex(idx)
            self.profile_combo.blockSignals(False)
        if getattr(self, "effect_combos", None):
            self._sync_effect_combos()
        if hasattr(self, "_lens_info"):
            self._update_lens_info()

    def _sync_curve_widget(self):
        key, _label, color = CURVE_CHANNELS[self.channel_combo.currentIndex()]
        self.curve_widget.set_curve(self.current_edits.get(key, engine.DEFAULT_CURVE), color)
        self._sync_parametric_view()
        self._sync_curve_hist()

    def _sync_curve_hist(self):
        """De fondo, el histograma del canal que se esta editando: en Rojo,
        el del rojo (antes siempre salia el de luminancia y un tinte se
        corregia a ciegas)."""
        key = CURVE_CHANNELS[self.channel_combo.currentIndex()][0]
        canal = {"curve_r": "r", "curve_g": "g", "curve_b": "b"}.get(key)
        self.curve_widget.set_histogram(self.histogram.channel_hist(canal))
        # la curva de las mascaras tambien: es el mismo control
        if hasattr(self, "mask_curve"):
            self.mask_curve.set_histogram(self.histogram.lum_hist)

    def _sync_parametric_view(self):
        """Dibuja en el grafico la curva de los deslizadores parametricos."""
        e = self.current_edits
        par = [e.get(k, 0.0) / 100.0
               for k in ("p_shadows", "p_darks", "p_lights", "p_highlights")]
        self.curve_widget.set_parametric(
            engine._parametric_lut(*par, n=256) if any(par) else None)

    def on_channel_changed(self, _index):
        self.curve_widget.clear_selection()
        self._sync_curve_widget()

    def toggle_curve_target(self, on):
        """Apuntar en la foto: cada clic marca en la curva el tono pulsado."""
        self._picker_toggled(
            self.curve_target_btn, on,
            "Haz clic en la foto sobre el tono que quieras mover; "
            "luego súbelo o bájalo en la curva (flechas ↑ ↓)")

    def toggle_mix_target(self, on):
        """Mezclador: cada clic en la foto elige el color pulsado."""
        self._picker_toggled(
            self.mix_target_btn, on,
            "Haz clic en la foto sobre el color que quieras cambiar")

    def _picker_toggled(self, btn, on, mensaje):
        """Los tres botones de «clic en la foto» (muestra del color de
        punto, diana de la curva y diana del mezclador) usan el mismo modo
        de la vista: al encender uno se apagan los otros, y el modo solo se
        suelta cuando no queda ninguno."""
        botones = (self.pick_btn, self.curve_target_btn, self.mix_target_btn,
                   self.range_pick_btn, self.depth_pick_btn)
        if on:
            if self.a_brush.isChecked():
                self.a_brush.setChecked(False)
            # el pincel de mascara y el de refinar tambien pintan con clic:
            # si siguieran encendidos, no se sabria quien atiende el clic
            self._uncheck_refine()
            if self.mask_brush_btn.isChecked():
                self.mask_brush_btn.setChecked(False)
            for otro in botones:
                if otro is not btn and otro.isChecked():
                    otro.setChecked(False)
            self.preview.set_picker_mode(True)
            self.statusBar().showMessage(mensaje)
        elif not any(b.isChecked() for b in botones):
            self.preview.set_picker_mode(False)

    def on_curve_changed(self, points):
        key = CURVE_CHANNELS[self.channel_combo.currentIndex()][0]
        self.current_edits[key] = points
        if self.current_path:
            self.store.set(self.current_path, self.current_edits)
        self._throttle_render()

    # ---------- recorte y transformacion ----------

    def switch_panel(self, key):
        for k, btn in self.tab_buttons.items():
            btn.setChecked(k == key)
        self.panel_stack.setCurrentIndex(
            {"revelar": 0, "recorte": 1, "mascaras": 2}[key])
        on = key == "recorte"
        if key != "revelar":
            if self.a_brush.isChecked():
                self.a_brush.setChecked(False)
            if self.pick_btn.isChecked():
                self.pick_btn.setChecked(False)
        if key != "mascaras":
            if self.mask_brush_btn.isChecked():
                self.mask_brush_btn.setChecked(False)
            self._uncheck_refine()
            self.preview.set_mask_draw_mode(None)
        self.crop_mode = on
        self.preview.set_crop_mode(on)
        if on:
            self.preview.set_crop_rect(self.current_edits.get("crop") or None)
            self.preview.set_crop_aspect(
                ASPECT_RATIOS[self.aspect_combo.currentIndex()][1], reshape=False)
            self.statusBar().showMessage(
                "Recorte: arrastra el marco sobre la foto")
        elif key == "revelar" and self.current_edits.get("crop"):
            self.statusBar().showMessage("Recorte aplicado")
        self._update_mask_overlay()
        # reencuadrar siempre: las dimensiones cambian entre pestañas
        self.fit_next = True
        path = self.current_path
        if path and path not in self.base_cache and path not in self.decoding:
            # la foto salio de la cache: decodificar de nuevo para renderizar
            self.decoding.add(path)
            self.fast_pool.start(DecodeJob(path, self))
            self._update_busy()
        else:
            self.request_render()

    def _update_aspect_hint(self, index):
        """Texto de ayuda con el uso típico de la proporción elegida."""
        self.aspect_hint.setText(ASPECT_RATIOS[index][3])
        self.aspect_combo.setToolTip(ASPECT_RATIOS[index][3])

    def on_aspect_changed(self, index):
        self._update_aspect_hint(index)
        self.preview.set_crop_aspect(ASPECT_RATIOS[index][1])

    def on_crop_changed(self, norm):
        self.current_edits["crop"] = list(norm)
        if self.current_path:
            self.store.set(self.current_path, self.current_edits)

    def rotate90(self, clockwise):
        e = self.current_edits
        e["rot90"] = (int(e.get("rot90", 0)) + (1 if clockwise else 3)) % 4
        crop = e.get("crop")
        if crop:
            x0, y0, x1, y1 = crop
            # el marco gira con la foto
            e["crop"] = ([1 - y1, x0, 1 - y0, x1] if clockwise
                         else [y0, 1 - x1, y1, 1 - x0])
        self._after_geometry_change()

    def flip_photo(self, horizontal):
        e = self.current_edits
        key = "flip_h" if horizontal else "flip_v"
        e[key] = 0 if e.get(key) else 1
        crop = e.get("crop")
        if crop:
            x0, y0, x1, y1 = crop
            e["crop"] = ([1 - x1, y0, 1 - x0, y1] if horizontal
                         else [x0, 1 - y1, x1, 1 - y0])
        self._after_geometry_change()

    def _straighten_pressed(self):
        self._straighten_drag0 = float(
            self.current_edits.get("straighten", 0.0) or 0.0)

    def _straighten_released(self):
        if self.current_path:
            self.store.set(self.current_path, self.current_edits)
        self.fit_next = True
        self.request_render()

    def _toggle_level(self, on):
        self.preview.set_level_mode(on)
        if on:
            self.statusBar().showMessage(
                "Arrastra sobre la foto a lo largo de algo que debería estar recto")
        elif self.crop_mode:
            self.preview.set_crop_mode(True)   # vuelve al marco de recorte

    def _on_level_drawn(self, x1, y1, x2, y2):
        self.level_btn.setChecked(False)
        delta = level_correction(x1, y1, x2, y2)
        if delta is None:
            return
        actual = float(self.current_edits.get("straighten", 0.0) or 0.0)
        nuevo = max(-STRAIGHTEN_MAX, min(STRAIGHTEN_MAX, actual + delta))
        self.current_edits["straighten"] = round(nuevo, 2)
        self._sync_sliders()
        self.statusBar().showMessage(f"Enderezado a {_straighten_text(nuevo)}")
        if self.current_path:
            self.store.set(self.current_path, self.current_edits)
        self.fit_next = True
        self.request_render()

    def reset_crop(self):
        for key, value in (("crop", []), ("straighten", 0.0),
                           ("rot90", 0), ("flip_h", 0), ("flip_v", 0)):
            self.current_edits[key] = value
        self._sync_sliders()
        self.preview.set_crop_rect(None)
        self._after_geometry_change()

    def _after_geometry_change(self):
        if self.current_path:
            self.store.set(self.current_path, self.current_edits)
        self.fit_next = True  # las dimensiones cambian: reencuadrar la vista
        self.request_render()

    # ---------- mascaras con ajustes locales ----------

    def _masks(self):
        return self.current_edits.setdefault("masks", [])

    def _mask_row(self):
        """(mascara, componente) de la fila elegida. Componente None = la
        mascara en si; un numero = uno de sus componentes de interseccion."""
        fila = self.mask_list.currentRow()
        filas = getattr(self, "_mask_rows", None) or []
        return filas[fila] if 0 <= fila < len(filas) else (None, None)

    def _current_mask(self):
        """Lo que se edita: la mascara o el componente elegido en la lista
        (sus tiradores, su rango, su cuentagotas)."""
        i, j = self._mask_row()
        masks = self._masks()
        if i is None or not 0 <= i < len(masks):
            return None
        if j is None:
            return masks[i]
        subs = masks[i].get("intersect") or []
        return subs[j] if 0 <= j < len(subs) else None

    def _mask_owner(self):
        """La mascara entera de la fila elegida: dueña de los ajustes
        (exposicion, curva...) y del refinado a mano."""
        i, _j = self._mask_row()
        masks = self._masks()
        return masks[i] if i is not None and 0 <= i < len(masks) else None

    @staticmethod
    def _mask_name(m):
        if m.get("name"):
            return m["name"]        # el nombre que le puso el fotografo
        if m.get("type") == "face_part":
            return FACE_PART_LABELS.get(m.get("part"), "Retrato")
        return MASK_TYPE_NAMES.get(m.get("type"), "Máscara")

    def _save_masks(self):
        if self.current_path:
            self.store.set(self.current_path, self.current_edits)

    def _refresh_mask_list(self, select=None, sub=None):
        """`select` = numero de mascara (None = la ultima); `sub` = uno de
        sus componentes de interseccion."""
        self.mask_list.blockSignals(True)
        self.mask_list.clear()
        self._mask_rows = []
        masks = self._masks()
        if masks:
            select = (len(masks) - 1 if select is None
                      else min(max(select, 0), len(masks) - 1))
        fila = None
        for i, m in enumerate(masks):
            if i == select and sub is None:
                fila = len(self._mask_rows)
            self.mask_list.addItem(f"{i + 1}. {self._mask_name(m)}")
            self._mask_rows.append((i, None))
            for j, c in enumerate(m.get("intersect") or []):
                if i == select and j == sub:
                    fila = len(self._mask_rows)
                op = c.get("op", "intersect")
                signo, color, pista = {
                    "add": ("+", QColor(140, 220, 150),
                            "Se SUMA a la máscara"),
                    "subtract": ("−", QColor(240, 150, 140),
                                 "Se RESTA de la máscara"),
                }.get(op, ("∩", QColor(150, 190, 235),
                           "Intersección: la máscara solo deja lo que\n"
                           "también está aquí"))
                item = QListWidgetItem(f"      {signo}  {self._mask_name(c)}")
                item.setForeground(color)
                item.setToolTip(pista)
                self.mask_list.addItem(item)
                self._mask_rows.append((i, j))
        if fila is not None:
            self.mask_list.setCurrentRow(fila)
        self.mask_list.blockSignals(False)
        self._sync_mask_controls()

    def _mask_slider_rows(self, grid, rows):
        """Filas de deslizadores de mascara (guardan en `adjust`)."""
        for row, (key, label, lo, hi, scale) in enumerate(rows):
            lab = QLabel(label)
            lab.setMinimumWidth(92)
            slider = NoWheelSlider(Qt.Horizontal)
            slider.setRange(lo, hi)
            slider.default_value = 0
            val = QLabel("0")
            val.setFixedWidth(42)
            val.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
            slider.valueChanged.connect(
                lambda value, k=key, s=scale, wdg=val:
                self.on_mask_slider(k, value, s, wdg))
            slider.sliderPressed.connect(self._suspend_mask_overlay)
            slider.sliderReleased.connect(self._resume_mask_overlay)
            grid.addWidget(lab, row, 0)
            grid.addWidget(slider, row, 1)
            grid.addWidget(val, row, 2)
            self.mask_sliders[key] = slider
            self.mask_value_labels[key] = val

    def _sync_mask_controls(self):
        m = self._current_mask()
        adjust = (self._mask_owner() or {}).get("adjust") or {}
        for key, _label, _lo, _hi, scale in MASK_SLIDERS:
            slider = self.mask_sliders[key]
            slider.blockSignals(True)
            v = adjust.get(key, 0.0)
            slider.setValue(int(round(v * scale)))
            slider.blockSignals(False)
            self.mask_value_labels[key].setText(
                f"{v:.2f}".rstrip("0").rstrip(".") if scale != 1.0 else str(int(v)))
        for key, (combo, options) in self.mask_combos.items():
            valores = [v for _t, v in options]
            actual = adjust.get(key) or valores[0]
            combo.blockSignals(True)
            combo.setCurrentIndex(
                valores.index(actual) if actual in valores else 0)
            combo.blockSignals(False)
        self.mask_invert.blockSignals(True)
        self.mask_invert.setChecked(bool((m or {}).get("invert")))
        self.mask_invert.blockSignals(False)
        self._sync_range_controls(m)
        con_feather = bool(m) and m.get("type") in ("radial", "poly")
        self.mask_feather.setEnabled(con_feather)
        self.mask_feather.blockSignals(True)
        self.mask_feather.setValue(int((m or {}).get("feather", 50.0))
                                   if con_feather else 50)
        self.mask_feather.blockSignals(False)
        # la curva es de cada mascara: al cambiar de una a otra hay que
        # ensenar la suya, y sin disparar la senal (si no, seleccionar una
        # mascara le escribiria encima la curva de la anterior)
        self._sync_mask_curve()
        self.mask_curve.setEnabled(m is not None)
        for key, _label, _lo, _hi, scale in MASK_PARAM_SLIDERS:
            slider = self.mask_sliders[key]
            slider.blockSignals(True)
            v = adjust.get(key, 0.0)
            slider.setValue(int(round(v * scale)))
            slider.blockSignals(False)
            self.mask_value_labels[key].setText(str(int(v)))
        self._sync_mask_hsl()

    def on_mask_selected(self, _row):
        self._intersect_target = None
        self._sync_mask_controls()
        self._update_mask_overlay()

    def on_mask_slider(self, key, value, scale, val_label):
        m = self._mask_owner()
        if m is None:
            self.statusBar().showMessage("Crea primero una máscara")
            return
        real = value / scale
        m.setdefault("adjust", {})[key] = real
        val_label.setText(
            f"{real:.2f}".rstrip("0").rstrip(".") if scale != 1.0 else str(int(real)))
        self._last_edit_key = "mask"
        if key.startswith("p_"):
            self._sync_mask_curve()
        if key in engine.MASK_AI_KEYS and real > 0:
            self._ensure_mask_ai(key)
        self.mask_save_timer.start()
        self._throttle_render()

    def on_mask_combo(self, key, options, index):
        m = self._mask_owner()
        if m is None or index < 0:
            return
        m.setdefault("adjust", {})[key] = options[index][1]
        self._last_edit_key = "mask"
        self.mask_save_timer.start()
        self._throttle_render()

    def _ensure_mask_ai(self, key):
        """Un deslizador IA de mascara necesita el analisis IA de la foto;
        si aun no esta calculado ni en marcha, se lanza una sola vez."""
        self.ai_paused = False   # mover el deslizador ya es pedirla
        path = self.current_path
        if not path or path not in self.base_cache:
            return
        if key == "ai_denoise":
            have = path in self.ai_cache
            running = path in self.ai_running or bool(self.ai_pending_path)
            available = ai.model_available()
        else:
            have = path in self.face_cache
            running = path in self.face_running
            available = faces.models_available()
        if have or running:
            return
        if not available and key in self._mask_ai_prompted:
            return  # la descarga ya se pregunto en esta sesion
        self._mask_ai_prompted.add(key)
        self._ai_from_mask.add((path, key))
        if key == "ai_denoise":
            self.run_ai_denoise(path=path)
        else:
            self.run_ai_faces(path=path)
        self.statusBar().showMessage(
            "IA calculando… el efecto aparecerá en la zona de la máscara al terminar")

    def on_mask_curve_changed(self, points):
        """La curva de la mascara seleccionada. Se guarda dentro de `adjust`,
        con los demas ajustes locales, para que viaje con ella al copiar y
        pegar la edicion."""
        m = self._mask_owner()
        if m is None:
            return
        m.setdefault("adjust", {})[self._mask_curve_key()] = points
        self._save_masks()
        self._throttle_render()

    def _mask_curve_key(self):
        return MASK_CURVE_CHANNELS[self.mask_curve_channel.currentIndex()][0]

    def _sync_mask_curve(self):
        """Ensena la curva del canal elegido de la mascara elegida, sin
        disparar la senal (si no, le escribiria encima la de otra)."""
        adjust = (self._mask_owner() or {}).get("adjust") or {}
        key, _label, color = MASK_CURVE_CHANNELS[
            self.mask_curve_channel.currentIndex()]
        self.mask_curve.blockSignals(True)
        self.mask_curve.set_curve(adjust.get(key) or engine.DEFAULT_CURVE,
                                  color)
        par = [adjust.get(k, 0.0) / 100.0
               for k in ("p_shadows", "p_darks", "p_lights", "p_highlights")]
        self.mask_curve.set_parametric(
            engine._parametric_lut(*par, n=256) if any(par) else None)
        self.mask_curve.blockSignals(False)

    def reset_mask_curve(self):
        m = self._mask_owner()
        if m is None:
            return
        m.setdefault("adjust", {})[self._mask_curve_key()] = \
            [list(p) for p in engine.DEFAULT_CURVE]
        self._sync_mask_curve()
        self._save_masks()
        self.request_render()

    # --- mezclador de color de la mascara ---

    def on_mask_band_selected(self, band):
        self.mask_band = band
        for key, btn in self.mask_band_buttons.items():
            btn.setChecked(key == band)
        self._sync_mask_hsl()
        self._update_mask_hsl_gradients()

    def _update_mask_hsl_gradients(self):
        h = BAND_HUES[self.mask_band]
        set_slider_gradient(self.mask_hsl_sliders["h"],
                            [hue_color(h - 30), hue_color(h), hue_color(h + 30)])
        set_slider_gradient(self.mask_hsl_sliders["s"],
                            [hue_color(h, s=0.04, v=0.60), hue_color(h, s=1.0)])
        set_slider_gradient(self.mask_hsl_sliders["l"],
                            [hue_color(h, s=0.90, v=0.15),
                             hue_color(h, s=0.45, v=1.0)])

    def _sync_mask_hsl(self):
        adjust = (self._mask_owner() or {}).get("adjust") or {}
        for comp in "hsl":
            v = adjust.get(f"hsl_{self.mask_band}_{comp}", 0.0)
            sl = self.mask_hsl_sliders[comp]
            sl.blockSignals(True)
            sl.setValue(int(round(v)))
            sl.blockSignals(False)
            self.mask_hsl_labels[comp].setText(str(int(v)))
        # un punto en los colores que esta mascara ya toca
        for band, btn in self.mask_band_buttons.items():
            usado = any(adjust.get(f"hsl_{band}_{c}") for c in "hsl")
            btn.setText("•" if usado else "")

    def on_mask_hsl(self, comp, value):
        m = self._mask_owner()
        if m is None:
            self.statusBar().showMessage("Crea primero una máscara")
            return
        m.setdefault("adjust", {})[f"hsl_{self.mask_band}_{comp}"] = float(value)
        self.mask_hsl_labels[comp].setText(str(int(value)))
        btn = self.mask_band_buttons[self.mask_band]
        btn.setText("•" if any(m["adjust"].get(f"hsl_{self.mask_band}_{c}")
                               for c in "hsl") else "")
        self._last_edit_key = "mask"
        self.mask_save_timer.start()
        self._throttle_render()

    def reset_mask_hsl(self):
        m = self._mask_owner()
        if m is None:
            return
        for k in engine.MASK_HSL_KEYS:
            m.setdefault("adjust", {})[k] = 0.0
        self._sync_mask_hsl()
        self._save_masks()
        self.request_render()

    def on_mask_invert(self, on):
        m = self._current_mask()
        if m is None:
            return
        m["invert"] = 1 if on else 0
        self._save_masks()
        self._update_mask_overlay()
        self.request_render()

    def delete_mask(self):
        i, j = self._mask_row()
        masks = self._masks()
        if i is None or not 0 <= i < len(masks):
            return
        if j is not None:
            subs = masks[i].get("intersect") or []
            if 0 <= j < len(subs):
                subs.pop(j)
            if not subs:
                masks[i].pop("intersect", None)
            self._save_masks()
            self._refresh_mask_list(select=i)
        else:
            masks.pop(i)
            self._save_masks()
            self._refresh_mask_list(select=i - 1)
        self._update_mask_overlay()
        self.request_render()

    def duplicate_mask(self, invertir=False):
        m = self._mask_owner()
        if m is None:
            return
        i, _j = self._mask_row()
        copia = copy.deepcopy(m)
        if invertir:
            copia["invert"] = 0 if copia.get("invert") else 1
        self._masks().insert(i + 1, copia)
        self._save_masks()
        self._refresh_mask_list(select=i + 1)
        self._update_mask_overlay()
        self.request_render()

    def _cancel_intersect(self):
        self._intersect_target = None
        self._intersect_op = "intersect"

    def _intersect_with(self, i, que, op="intersect"):
        """Menu «Intersectar máscara con»: la siguiente mascara que se cree
        (con su flujo de siempre: dibujar, cuentagotas, esperar a la IA) no
        es nueva, se anade como componente de la mascara `i`."""
        self._intersect_target = i
        self._intersect_op = op
        if que in ("linear", "radial", "poly"):
            self.start_mask_draw(que)
        elif que == "brush":
            self.mask_brush_btn.setChecked(True)
        elif que in ("subject", "background"):
            self.add_ai_mask(que)
        elif que == "sky":
            self.add_sky_mask()
        elif que == "depth":
            self.add_depth_mask()
        elif que in ("color_range", "lum_range"):
            self.add_range_mask(que)
        elif que.startswith("face:"):
            self.add_face_mask(que[5:])

    def _mask_context_menu(self, pos):
        fila = self.mask_list.indexAt(pos).row()
        if fila < 0:
            return
        self.mask_list.setCurrentRow(fila)
        i, j = self._mask_row()
        comp = self._current_mask()
        if comp is None:
            return
        nombre = self._mask_name(comp)
        menu = QMenu(self)
        menu.addAction(icon("mdi6.rename-outline"), "Cambiar nombre…",
                       self.rename_mask)
        menu.addAction(icon("mdi6.invert-colors"), f"Invertir «{nombre}»",
                       lambda: self.mask_invert.setChecked(
                           not self.mask_invert.isChecked()))
        if j is None:
            menu.addAction(icon("mdi6.content-copy"), "Duplicar",
                           self.duplicate_mask)
            menu.addAction("Duplicar e invertir",
                           lambda: self.duplicate_mask(invertir=True))
            menu.addSeparator()
            for op, ic_op, titulo in (
                    ("add", "mdi6.plus-circle-outline", "Añadir a la máscara"),
                    ("subtract", "mdi6.minus-circle-outline",
                     "Restar de la máscara"),
                    ("intersect", "mdi6.set-center", "Intersectar máscara con")):
                self._component_menu(menu.addMenu(icon(ic_op), titulo), i, op)
        menu.addSeparator()
        menu.addAction(icon("mdi6.delete-outline"), f"Eliminar «{nombre}»",
                       self.delete_mask)
        menu.exec(self.mask_list.mapToGlobal(pos))

    def rename_mask(self):
        """Ponerle nombre a la mascara (o componente) elegida: «Cara Ana»,
        «Cielo», «Viñeta»... Vacio = vuelve al nombre de su tipo."""
        m = self._current_mask()
        if m is None:
            return
        texto, ok = QInputDialog.getText(
            self, "Nombre de la máscara", "Nombre:", text=self._mask_name(m))
        if not ok:
            return
        texto = texto.strip()
        if texto:
            m["name"] = texto
        else:
            m.pop("name", None)
        i, j = self._mask_row()
        self._save_masks()
        self._refresh_mask_list(select=i, sub=j)

    def _fill_combine_menu(self, menu, op):
        """Menu de los botones Añadir / Restar / Intersectar: una forma
        nueva o una mascara que ya tienes."""
        menu.clear()
        i, _j = self._mask_row()
        masks = self._masks()
        if i is None or not masks:
            menu.addAction("Elige primero una máscara de la lista").setEnabled(False)
            return
        self._component_menu(menu, i, op)
        otras = [(k, m) for k, m in enumerate(masks) if k != i]
        if otras:
            menu.addSeparator()
            sub = menu.addMenu(icon("mdi6.layers-outline"),
                               "Con una máscara que ya tengo")
            for k, m in otras:
                sub.addAction(f"{k + 1}. {self._mask_name(m)}",
                              lambda kk=k, o=op: self._merge_masks(i, kk, o))

    def _merge_masks(self, i, k, op):
        """Mete la mascara `k` dentro de la `i` como componente (sus ajustes
        dejan de contar: manda la receta de `i`)."""
        masks = self._masks()
        if not (0 <= i < len(masks) and 0 <= k < len(masks)) or i == k:
            return
        padre = masks[i]
        comp = masks.pop(k)
        comp.pop("adjust", None)
        if op != "intersect":
            comp["op"] = op
        else:
            comp.pop("op", None)
        padre.setdefault("intersect", []).append(comp)
        i = masks.index(padre)
        self._save_masks()
        self._refresh_mask_list(select=i, sub=len(padre["intersect"]) - 1)
        self._update_mask_overlay()
        self.request_render()
        a, b = self._mask_name(padre), self._mask_name(comp)
        self.statusBar().showMessage({
            "add": f"«{b}» añadida a «{a}»",
            "subtract": f"«{b}» restada de «{a}»",
        }.get(op, f"«{a}» ahora solo deja lo que también está en «{b}»"))

    def _component_menu(self, sub, i, op):
        """Submenu con los tipos de mascara; el elegido se crea como
        componente `op` (añadir / restar / intersectar) de la mascara `i`."""
        if sub is not None:
            for fila_menu in (
                    ("Sujeto (IA)", "mdi6.account-outline", "subject"),
                    ("Fondo (IA)", "mdi6.image-outline", "background"),
                    ("Cielo (IA)", "mdi6.weather-partly-cloudy", "sky"),
                    None,
                    ("Pincel", "mdi6.brush", "brush"),
                    ("Degradado lineal", "mdi6.gradient-horizontal", "linear"),
                    ("Degradado radial", "mdi6.circle-outline", "radial"),
                    ("Rectángulo", "mdi6.vector-square", "poly"),
                    None,
                    ("Rango de color", "mdi6.eyedropper-variant", "color_range"),
                    ("Rango de luz", "mdi6.brightness-6", "lum_range"),
                    ("Rango de profundidad (IA)", "mdi6.image-filter-hdr", "depth")):
                if fila_menu is None:
                    sub.addSeparator()
                    continue
                texto, ic, que = fila_menu
                sub.addAction(icon(ic), texto,
                              lambda q=que: self._intersect_with(i, q, op))
            cara = sub.addMenu(icon("mdi6.face-recognition"), "Retrato (IA)")
            for part, label in FACE_PART_NAMES:
                cara.addAction(label, lambda p=part: self._intersect_with(
                    i, "face:" + p, op))

    def start_mask_draw(self, kind):
        if not self.current_path:
            return
        self.mask_brush_btn.setChecked(False)
        self._uncheck_refine()
        self.preview.set_mask_draw_mode(kind)
        self.statusBar().showMessage(
            "Degradado lineal: arrastra desde donde empieza el efecto hacia "
            "donde termina" if kind == "linear"
            else "Degradado radial: arrastra del centro hacia afuera")

    def on_mask_drawn(self, kind, params):
        self.preview.set_mask_draw_mode(None)
        self._create_mask({"type": kind, **params})

    # ---------- mascaras de rango (color / luz) ----------

    def add_range_mask(self, kind):
        if not self.current_path:
            return
        self.mask_brush_btn.setChecked(False)
        self._uncheck_refine()
        self.preview.set_mask_draw_mode(None)
        if kind == "color_range":
            self._create_mask({"type": "color_range", "samples": [],
                               "amount": 50.0})
            self.range_pick_btn.setChecked(True)
        else:
            self._create_mask({"type": "lum_range", "lo": 70.0, "hi": 100.0,
                               "soft": 15.0})
            self.statusBar().showMessage(
                "Rango de luz: elige con Desde / Hasta qué tonos entran")

    def toggle_range_pick(self, on):
        self._picker_toggled(
            self.range_pick_btn, on,
            "Haz clic en la foto sobre el color que quieras seleccionar "
            "(Mayús + clic añade otro color)")

    def _mask_fuente(self, h, w):
        """La foto sin ajustes, con el recorte y giro actuales, a h x w:
        lo que miran las mascaras de rango para el velo y el cuentagotas."""
        path = self.current_path
        base = self.base_cache.get(path) if path else None
        if base is None:
            return None
        geo = {k: v for k, v in self.current_edits.items() if k != "masks"}
        key = (path, id(base), h, w,
               json.dumps(geo, sort_keys=True, default=str))
        cache = getattr(self, "_fuente_cache", None)
        if cache and cache[0] == key:
            return cache[1]
        bh, bw = base.shape[:2]
        f = min(1.0, 1600.0 / max(bh, bw))
        small = (cv2.resize(base, (int(bw * f), int(bh * f)),
                            interpolation=cv2.INTER_AREA) if f < 1 else base)
        geo_img = engine._apply_geometry(np.ascontiguousarray(small, np.float32),
                                         {**engine.DEFAULT_EDITS, **geo})
        fuente = engine.mask_source(geo_img, loader.is_raw(path))
        fuente = cv2.resize(fuente, (w, h), interpolation=cv2.INTER_AREA)
        self._fuente_cache = (key, fuente)
        return fuente

    def on_point_picked(self, x, y):
        if self.depth_pick_btn.isChecked():
            m = self._current_mask()
            if m is None or m.get("type") != "depth":
                self.depth_pick_btn.setChecked(False)
                return
            prof = self._depth_view(400, 400)
            if prof is None:
                self.statusBar().showMessage("Profundidad: aún calculando…")
                return
            ph, pw = prof.shape[:2]
            yy = min(max(int(y * ph), 0), ph - 1)
            xx = min(max(int(x * pw), 0), pw - 1)
            # mediana de un entorno pequeño: un pixel suelto puede ser borde
            zona = prof[max(yy - 3, 0):yy + 4, max(xx - 3, 0):xx + 4]
            v = float(np.median(zona))
            m["range"] = engine.depth_range_at(v)
            self.depth_range.set_range(m["range"])
            self._save_masks()
            self._update_mask_overlay()
            self.request_render()
            self.statusBar().showMessage(
                f"Distancia elegida: {int(round(v * 100))} de 100 (0 = cerca). "
                "Ajusta la caja y los triángulos para afinar")
            return
        if not self.range_pick_btn.isChecked():
            return
        m = self._current_mask()
        if m is None or m.get("type") != "color_range":
            self.range_pick_btn.setChecked(False)
            return
        pm = self.preview._item.pixmap()
        scale = min(800.0 / max(pm.height(), pm.width(), 1), 1.0)
        fuente = self._mask_fuente(max(int(pm.height() * scale), 1),
                                   max(int(pm.width() * scale), 1))
        if fuente is None:
            return
        muestra = engine.sample_lab(fuente, x, y)
        sumar = bool(QApplication.keyboardModifiers() & Qt.ShiftModifier)
        if sumar and m.get("samples"):
            m["samples"].append(muestra)
        else:
            m["samples"] = [muestra]
        self._save_masks()
        self._sync_range_controls(m)
        self._update_mask_overlay()
        self.request_render()
        n = len(m["samples"])
        self.statusBar().showMessage(
            f"Color elegido ({n} en la máscara). Mayús + clic añade otro; "
            "Amplitud decide cuánto se parece lo que entra")

    def on_range_slider(self, key, value, numero):
        numero.setText(str(value))
        m = self._current_mask()
        if m is None or m.get("type") not in engine.RANGE_TYPES:
            return
        m[key] = float(value)
        self.mask_save_timer.start()
        self._throttle_overlay()
        self._throttle_render()

    def _sync_range_controls(self, m):
        tipo = (m or {}).get("type")
        es_prof = tipo == "depth"
        self.depth_box.setVisible(es_prof)
        if not es_prof and self.depth_pick_btn.isChecked():
            self.depth_pick_btn.setChecked(False)
        if es_prof:
            self.depth_range.set_range(m.get("range")
                                       or engine.DEPTH_DEFAULT_RANGE)
            self.depth_range.set_depth(self._depth_view(300, 300))
        es = tipo in engine.RANGE_TYPES
        self.range_box.setVisible(es)
        if tipo != "color_range" and self.range_pick_btn.isChecked():
            self.range_pick_btn.setChecked(False)
        if not es:
            return
        visibles = (("amount",) if tipo == "color_range"
                    else ("lo", "hi", "soft"))
        self.range_pick_row.setVisible(tipo == "color_range")
        defecto = {"amount": 50, "lo": 70, "hi": 100, "soft": 15}
        for key, (fila, slider, numero) in self.range_sliders.items():
            fila.setVisible(key in visibles)
            val = int(round(float(m.get(key, defecto[key]))))
            slider.blockSignals(True)
            slider.setValue(val)
            slider.default_value = defecto[key]
            slider.blockSignals(False)
            numero.setText(str(val))
        if tipo == "color_range":
            cuadros = ""
            for L, a, b in m.get("samples") or []:
                rgb = cv2.cvtColor(np.array([[[L, a, b]]], np.float32),
                                   cv2.COLOR_Lab2RGB)[0, 0]
                c = QColor.fromRgbF(*[float(min(max(v, 0.0), 1.0)) for v in rgb])
                cuadros += (f'<span style="background:{c.name()};">'
                            '&nbsp;&nbsp;&nbsp;&nbsp;</span>&nbsp;')
            self.range_swatches.setText(cuadros or
                                        '<span style="color:#8a8a8a;">'
                                        'Sin color: usa el cuentagotas</span>')

    def _create_mask(self, mask):
        mask.setdefault("invert", 0)
        destino, self._intersect_target = self._intersect_target, None
        masks = self._masks()
        if destino is not None and 0 <= destino < len(masks):
            padre = masks[destino]
            op, self._intersect_op = self._intersect_op, "intersect"
            if op != "intersect":
                mask["op"] = op
            padre.setdefault("intersect", []).append(mask)
            self._save_masks()
            self._refresh_mask_list(select=destino,
                                    sub=len(padre["intersect"]) - 1)
            self._update_mask_overlay()
            self.request_render()
            a, b = self._mask_name(padre), self._mask_name(mask)
            self.statusBar().showMessage({
                "add": f"«{b}» añadido a «{a}»",
                "subtract": f"«{b}» restado de «{a}»: esa zona ya no se toca",
            }.get(op, f"Intersección: «{a}» ahora solo deja lo que también "
                      f"está en «{b}»"))
            return
        mask.setdefault("adjust", {k: 0.0 for k in engine.MASK_ADJUST_KEYS})
        self._masks().append(mask)
        self._save_masks()
        self._refresh_mask_list(select=len(self._masks()) - 1)
        self._update_mask_overlay()
        self.request_render()
        self.statusBar().showMessage(
            "Máscara creada — mueve sus ajustes para ver el efecto en la zona roja")

    def toggle_mask_brush(self, on):
        if on:
            self.preview.set_mask_draw_mode(None)
            if self.a_brush.isChecked():
                self.a_brush.setChecked(False)
            self._uncheck_refine()
            self._uncheck_pickers()
        self.mask_brush_on = on
        self.preview.stroke_ink = not (on or self.mask_refine_sign)
        self.preview.set_brush_mode(on or self.mask_refine_sign != 0)
        self._update_mask_overlay()
        if on:
            self.statusBar().showMessage(
                "Pinta la zona a ajustar; con «Quitar» activado el pincel borra")

    def _uncheck_pickers(self):
        """Apaga los cuentagotas (profundidad, rango, color...): al pintar,
        el clic tiene que ser del pincel. Antes el de profundidad seguia
        encendido tras crear la mascara y «Restar» solo movia el rango."""
        for btn in (self.pick_btn, self.curve_target_btn, self.mix_target_btn,
                    self.range_pick_btn, self.depth_pick_btn):
            if btn.isChecked():
                btn.setChecked(False)

    def _uncheck_refine(self):
        for btn in (self.mask_refine_add, self.mask_refine_sub):
            if btn.isChecked():
                btn.setChecked(False)

    def toggle_mask_refine(self, sign, on):
        """Pincel de refinado: anade (+1) o quita (-1) zonas pintando sobre
        la mascara seleccionada, sea del tipo que sea."""
        btn = self.mask_refine_add if sign > 0 else self.mask_refine_sub
        if on and self._current_mask() is None:
            btn.blockSignals(True)
            btn.setChecked(False)
            btn.blockSignals(False)
            self.statusBar().showMessage("Crea o selecciona primero una máscara")
            return
        if on:
            other = self.mask_refine_sub if sign > 0 else self.mask_refine_add
            if other.isChecked():
                other.setChecked(False)
            if self.mask_brush_btn.isChecked():
                self.mask_brush_btn.setChecked(False)
            if self.a_brush.isChecked():
                self.a_brush.setChecked(False)
            self._uncheck_pickers()
            self.preview.set_mask_draw_mode(None)
            self.mask_refine_sign = sign
        else:
            self.mask_refine_sign = (1 if self.mask_refine_add.isChecked()
                                     else -1 if self.mask_refine_sub.isChecked()
                                     else 0)
        self.preview.stroke_ink = not (self.mask_refine_sign
                                       or self.mask_brush_on)
        self.preview.set_brush_mode(self.mask_refine_sign != 0
                                    or self.mask_brush_on)
        self._update_mask_overlay()
        if on:
            self.statusBar().showMessage(
                "Pinta sobre la foto para AÑADIR esa zona a la máscara"
                if sign > 0 else
                "Pinta sobre la foto para QUITAR esa zona de la máscara")

    def add_ai_mask(self, kind):
        self.ai_paused = False   # lo pides tu: se acabo la pausa
        path = self.current_path
        if not path or path not in self.base_cache:
            return
        if not masks_ai.best_available():
            bajar = QMessageBox.question(
                self, APP_NAME,
                "Hace falta descargar los modelos de segmentación "
                "(~340 MB) una sola vez.\n¿Descargar ahora?") == QMessageBox.Yes
            if not bajar and not masks_ai.model_available():
                return      # sin ninguno no hay mascara que hacer
            if bajar:
                dl = QProgressDialog("Descargando modelos…", None, 0, 100, self)
                dl.setWindowModality(Qt.WindowModal)
                dl.setMinimumDuration(0)
                try:
                    masks_ai.download_model(
                        lambda p: (dl.setValue(int(p * 100)),
                                   QApplication.processEvents()))
                except Exception as exc:
                    dl.close()
                    QMessageBox.warning(self, APP_NAME,
                                        f"Falló la descarga: {exc}")
                    return
                dl.close()
        cache = self.mask_ai_cache.get(path) or {}
        if cache.get("subject") is not None:
            self._create_mask({"type": kind})
            return
        if path in self.mask_ai_running:
            self._pending_ai_mask = kind
            return
        self._pending_ai_mask = kind
        self.mask_ai_running.add(path)
        self.pool.start(MaskAIJob(path, self.base_cache[path], self))
        self._update_busy()

    def add_sky_mask(self):
        self.ai_paused = False   # lo pides tu: se acabo la pausa
        path = self.current_path
        if not path or path not in self.base_cache:
            return
        if not masks_ai.sky_available():
            if QMessageBox.question(
                    self, APP_NAME,
                    "Hace falta descargar el modelo de cielo (~170 MB) "
                    "una sola vez.\n¿Descargar ahora?") != QMessageBox.Yes:
                return
            dl = QProgressDialog("Descargando modelo…", None, 0, 100, self)
            dl.setWindowModality(Qt.WindowModal)
            dl.setMinimumDuration(0)
            try:
                masks_ai.download_sky(
                    lambda p: (dl.setValue(int(p * 100)),
                               QApplication.processEvents()))
            except Exception as exc:
                dl.close()
                QMessageBox.warning(self, APP_NAME, f"Falló la descarga: {exc}")
                return
            dl.close()
        sky = (self.mask_ai_cache.get(path) or {}).get("sky")
        if sky is not None:
            if sky.max() > 0.5:
                self._create_mask({"type": "sky"})
            else:
                self.statusBar().showMessage("No se encontró cielo en la foto")
            return
        self._pending_ai_mask = "sky"
        # el cielo comparte el conjunto de trabajos del sujeto, con su
        # propia clave, para que cuente como IA en marcha (aro, Detener IA)
        if (path, "sky") in self.mask_ai_running:
            return
        self.mask_ai_running.add((path, "sky"))
        self.pool.start(MaskAIJob(path, self.base_cache[path], self, "sky"))
        self._update_busy()

    def add_depth_mask(self):
        self.ai_paused = False   # lo pides tu: se acabo la pausa
        path = self.current_path
        if not path or path not in self.base_cache:
            return
        self.mask_brush_btn.setChecked(False)
        self._uncheck_refine()
        self.preview.set_mask_draw_mode(None)
        if not masks_ai.depth_available():
            if QMessageBox.question(
                    self, APP_NAME,
                    "Hace falta descargar el modelo de profundidad (~100 MB) "
                    "una sola vez.\n¿Descargar ahora?") != QMessageBox.Yes:
                return
            dl = QProgressDialog("Descargando modelo…", None, 0, 100, self)
            dl.setWindowModality(Qt.WindowModal)
            dl.setMinimumDuration(0)
            try:
                masks_ai.download_depth(
                    lambda p: (dl.setValue(int(p * 100)),
                               QApplication.processEvents()))
            except Exception as exc:
                dl.close()
                QMessageBox.warning(self, APP_NAME, f"Falló la descarga: {exc}")
                return
            dl.close()
        self._pending_ai_mask = "depth"
        if (self.mask_ai_cache.get(path) or {}).get("depth") is not None:
            self.on_mask_ai_ready(path)
            return
        if (path, "depth") in self.mask_ai_running:
            return
        self.mask_ai_running.add((path, "depth"))
        self.pool.start(MaskAIJob(path, self.base_cache[path], self, "depth"))
        self._update_busy()

    def toggle_depth_pick(self, on):
        self._picker_toggled(
            self.depth_pick_btn, on,
            "Haz clic en la foto sobre lo que quieras: se marca todo lo que "
            "esté a esa distancia")

    def _depth_view(self, h, w):
        """Mapa de profundidad con el recorte y giro actuales, a h x w."""
        cache = self.mask_ai_cache.get(self.current_path) or {}
        prof = cache.get("depth")
        if prof is None:
            return None
        return engine.transform_ai_map(prof, self.current_edits, h, w)

    def on_depth_range(self, rango):
        m = self._current_mask()
        if m is None or m.get("type") != "depth":
            return
        m["range"] = [float(x) for x in rango]
        self.mask_save_timer.start()
        self._throttle_overlay()
        self._throttle_render()

    def _store_mask_ai(self, path, key, result):
        """Guarda un mapa IA en la cache por foto sin pisar los demas
        (sujeto y retrato conviven en la misma entrada)."""
        entry = self.mask_ai_cache.pop(path, None) or {}
        entry[key] = result
        self.mask_ai_cache[path] = entry
        while len(self.mask_ai_cache) > 4:
            self.mask_ai_cache.pop(next(iter(self.mask_ai_cache)))

    def add_face_mask(self, part):
        self.ai_paused = False   # lo pides tu: se acabo la pausa
        path = self.current_path
        if not path or path not in self.base_cache:
            return
        if not face_parse.model_available():
            if QMessageBox.question(
                    self, APP_NAME,
                    "Hace falta descargar el modelo de retrato (~90 MB) "
                    "una sola vez.\n¿Descargar ahora?") != QMessageBox.Yes:
                return
            dl = QProgressDialog("Descargando modelo…", None, 0, 100, self)
            dl.setWindowModality(Qt.WindowModal)
            dl.setMinimumDuration(0)
            try:
                face_parse.download_model(
                    lambda p: (dl.setValue(int(p * 100)),
                               QApplication.processEvents()))
            except Exception as exc:
                dl.close()
                QMessageBox.warning(self, APP_NAME, f"Falló la descarga: {exc}")
                return
            dl.close()
        labels = (self.mask_ai_cache.get(path) or {}).get("face_labels")
        if labels is not None:
            if labels.any():
                self._create_mask({"type": "face_part", "part": part})
            else:
                QMessageBox.information(
                    self, APP_NAME,
                    "No se encontró ninguna cara en esta foto.\n\n"
                    "Pasa cuando la cara está muy tapada (una mano delante),\n"
                    "muy de perfil o muy pequeña. Para la piel puedes usar el\n"
                    "Pincel o Rango de color.")
            return
        self._pending_face_part = part
        if path in self.face_parse_running:
            return
        self.face_parse_running.add(path)
        self.pool.start(FaceParseJob(path, self.base_cache[path], self))
        self._update_busy()

    def on_mask_ai_done(self, path, result, kind="subject"):
        # Llamado desde el hilo de trabajo: guarda y avisa por señal.
        self.mask_ai_running.discard((path, kind) if kind in ("sky", "depth")
                                     else path)
        if result is not None:
            self._store_mask_ai(path, kind, result)
        self.signals.mask_ai_ready.emit(path)

    def on_face_parse_done(self, path, result):
        # Llamado desde el hilo de trabajo: guarda y avisa por señal.
        self.face_parse_running.discard(path)
        if result is not None:
            self._store_mask_ai(path, "face_labels", result)
        self.signals.face_parse_ready.emit(path)

    def on_face_parse_ready(self, path):
        self._update_busy()
        if path != self.current_path:
            return
        pending, self._pending_face_part = self._pending_face_part, None
        labels = (self.mask_ai_cache.get(path) or {}).get("face_labels")
        if labels is None:
            return
        if not labels.any():
            QMessageBox.information(
                self, APP_NAME,
                "No se encontró ninguna cara en esta foto.\n\n"
                "Pasa cuando la cara está muy tapada (una mano delante),\n"
                "muy de perfil o muy pequeña. Para la piel puedes usar el\n"
                "Pincel o Rango de color.")
            return
        if pending:
            self._create_mask({"type": "face_part", "part": pending})
            self.statusBar().showMessage("Máscara de retrato lista")
        else:
            # mascara guardada de otra sesion: aplicar el mapa recien llegado
            self.request_render()
            self._throttle_overlay()

    def on_mask_ai_ready(self, path):
        self._update_busy()
        if path != self.current_path:
            return
        cache = self.mask_ai_cache.get(path) or {}
        pending = self._pending_ai_mask
        clave = pending if pending in ("sky", "depth") else "subject"
        if pending and cache.get(clave) is None:
            return      # llego el otro mapa; este sigue calculandose
        if (not pending and cache.get("subject") is None
                and cache.get("sky") is None and cache.get("depth") is None):
            return
        self._pending_ai_mask = None
        if pending == "sky" and cache["sky"].max() <= 0.5:
            self.statusBar().showMessage("No se encontró cielo en la foto")
            return
        if pending == "depth":
            self._create_mask({"type": "depth",
                               "range": list(engine.DEPTH_DEFAULT_RANGE)})
            self.depth_pick_btn.setChecked(True)
            self.statusBar().showMessage(
                "Rango de profundidad: haz clic en la foto sobre lo que "
                "quieras marcar")
        elif pending:
            self._create_mask({"type": pending})
            self.statusBar().showMessage("Máscara IA lista")
        else:
            # mascara guardada de otra sesion: aplicar el mapa recien llegado
            self.request_render()
            self._throttle_overlay()

    def on_mask_feather(self, value):
        m = self._current_mask()
        if m is None or m.get("type") not in ("radial", "poly"):
            return
        m["feather"] = float(value)
        self.mask_save_timer.start()
        self._throttle_overlay()
        self._throttle_render()

    def _throttle_render(self):
        """Renderiza a ritmo fijo MIENTRAS te mueves (estilo videojuego),
        en vez de esperar a que sueltes."""
        if not self.render_timer.isActive():
            self.render_timer.start()

    def _throttle_overlay(self):
        if not self.overlay_timer.isActive():
            self.overlay_timer.start()

    def on_mask_edited(self, dragging):
        """El usuario mueve un tirador de la mascara. Mientras arrastra solo
        se actualiza el velo rojo (barato y fluido); la foto se revela una
        sola vez al soltar, como en Lightroom."""
        self._last_edit_key = "mask"  # el borrador puede saltarse el detalle
        m = self._current_mask()
        if m and m.get("type") in ("radial", "poly"):
            # el tirador de dureza mueve tambien el deslizador Desvanecido
            self.mask_feather.blockSignals(True)
            self.mask_feather.setValue(int(round(m.get("feather", 50.0))))
            self.mask_feather.blockSignals(False)
        self.mask_save_timer.start()
        self._throttle_overlay()
        if not dragging:
            self._throttle_render()

    def _suspend_mask_overlay(self):
        self._overlay_suspended = True
        self.preview.set_mask_overlay(None)

    def _resume_mask_overlay(self):
        self._overlay_suspended = False
        self._update_mask_overlay()

    def _update_mask_overlay(self):
        if self.panel_stack.currentIndex() != 2 or not self.preview._has_photo:
            self.preview.set_mask_overlay(None)
            self.preview.set_mask_handles(None)
            return
        m = self._current_mask()
        # tiradores de edicion (solo lineal/radial y sin pinceles activos)
        self.preview.set_mask_handles(
            None if (m is None or self.mask_brush_on
                     or self.mask_refine_sign) else m)
        if m is None:
            self.preview.set_mask_overlay(None)
            return
        self._show_mask_overlay(self._mask_owner() or m)

    def on_mask_dragging(self, _kind, mask):
        """Velo azul en vivo mientras arrastras una mascara nueva."""
        if self.panel_stack.currentIndex() == 2 and self.preview._has_photo:
            self._show_mask_overlay(mask)

    def _show_mask_overlay(self, m, force=False):
        """Pinta el velo azul de la mascara `m` sobre la foto. `force`: aunque
        la casilla este apagada (velo en vivo mientras pintas)."""
        force = force or getattr(self, "_veil_hold", False)
        if not force and (not self.mask_show_overlay.isChecked()
                          or getattr(self, "_overlay_suspended", False)):
            self.preview.set_mask_overlay(None)
            return
        pm = self.preview._item.pixmap()
        full_h, full_w = pm.height(), pm.width()
        if not full_h or not full_w:
            self.preview.set_mask_overlay(None)
            return
        # el velo se calcula a resolucion reducida: 10x mas rapido y la
        # diferencia no se ve (es un tinte suave escalado por la GPU)
        scale = min(800.0 / max(full_h, full_w), 1.0)
        h = max(int(full_h * scale), 1)
        w = max(int(full_w * scale), 1)

        def get_ai(kind):
            cache = self.mask_ai_cache.get(self.current_path) or {}
            base_map = engine.ai_source_map(cache, kind)
            if base_map is None:
                return None
            return engine.transform_ai_map(base_map, self.current_edits, h, w)

        get_rango = None
        if engine.mask_kinds(m) & set(engine.RANGE_TYPES):
            fuente = self._mask_fuente(h, w)
            if fuente is None:
                self.preview.set_mask_overlay(None)
                return
            get_rango = engine.range_getter(fuente, h, w)
        if "depth" in engine.mask_kinds(m) and self.depth_show_map.isChecked():
            prof = self._depth_view(h, w)
            if prof is not None:
                g = (prof * 255).astype(np.uint8)   # oscuro = cerca, claro = lejos
                rgba = np.empty((h, w, 4), np.uint8)
                rgba[..., 0] = rgba[..., 1] = rgba[..., 2] = g
                rgba[..., 3] = 255
                qimg = QImage(rgba.data, w, h, w * 4,
                              QImage.Format_ARGB32).copy()
                self.preview.set_mask_overlay(qimg, full_w / w)
                return
        wmap = engine.mask_weight(m, h, w, get_ai, get_rango)
        if wmap is None:
            self.preview.set_mask_overlay(None)
            self.statusBar().showMessage("Máscara IA: calculando…")
            return
        rgba = np.zeros((h, w, 4), np.uint8)  # memoria BGRA
        rgba[..., 0] = 40
        rgba[..., 1] = 60
        rgba[..., 2] = 235
        rgba[..., 3] = (wmap * 110.0).astype(np.uint8)
        qimg = QImage(rgba.data, w, h, w * 4, QImage.Format_ARGB32).copy()
        self.preview.set_mask_overlay(qimg, full_w / w)

    # ---------- mezclador HSL y color de punto ----------

    def on_band_selected(self, band):
        self.current_band = band
        for key, btn in self.band_buttons.items():
            btn.setChecked(key == band)
        self._sync_hsl_sliders()
        self._update_hsl_gradients()

    def _update_hsl_gradients(self):
        """Degradados de las pistas segun la banda elegida: indican hacia
        donde se mueve el color en cada direccion."""
        h = BAND_HUES[self.current_band]
        set_slider_gradient(self.hsl_sliders["h"],
                            [hue_color(h - 30), hue_color(h), hue_color(h + 30)])
        set_slider_gradient(self.hsl_sliders["s"],
                            [hue_color(h, s=0.04, v=0.60), hue_color(h, s=1.0)])
        set_slider_gradient(self.hsl_sliders["l"],
                            [hue_color(h, s=0.90, v=0.15),
                             hue_color(h, s=0.45, v=1.0)])

    def _sync_hsl_sliders(self):
        for comp in "hsl":
            v = self.current_edits.get(f"hsl_{self.current_band}_{comp}", 0.0)
            slider = self.hsl_sliders[comp]
            slider.blockSignals(True)
            slider.setValue(int(round(v)))
            slider.blockSignals(False)
            self.hsl_value_labels[comp].setText(str(int(v)))

    def on_hsl_slider(self, comp, value):
        self.current_edits[f"hsl_{self.current_band}_{comp}"] = float(value)
        self.hsl_value_labels[comp].setText(str(int(value)))
        if self.current_path:
            self.store.set(self.current_path, self.current_edits)
        self._throttle_render()

    def on_profile_changed(self, index):
        if self.a_original.isChecked():
            self.a_original.setChecked(False)
        self.current_edits["profile"] = PROFILE_OPTIONS[index][1]
        if self.current_path:
            self.store.set(self.current_path, self.current_edits)
        self.render_timer.start()

    def reset_lens(self):
        for key in engine.LENS_KEYS:
            self.current_edits[key] = 0.0
        self._sync_sliders()
        if self.current_path:
            self.store.set(self.current_path, self.current_edits)
        self.request_render()

    def _update_lens_info(self):
        """Dice, bajo el titulo de la seccion Lente, que corrigio el programa
        por su cuenta en esta foto (para que no haya que adivinarlo)."""
        path = self.current_path
        texto = ""
        if path and loader.is_raw(path):
            try:
                from photoraw import lens
                vin = lens.dng_vignette(path) is not None
                dis = lens.dng_warp(path) is not None
            except Exception:
                vin = dis = False
            if dis and vin:
                texto = ("Automático: distorsión y viñeteado ya corregidos "
                         "con los datos que trae este RAW.")
            elif dis:
                texto = ("Automático: distorsión ya corregida con los datos "
                         "que trae este RAW.")
            elif vin:
                texto = ("Automático: viñeteado corregido con los datos de "
                         "este RAW. No trae datos de distorsión (esta lente "
                         "casi no deforma); si hace falta, a mano.")
            else:
                texto = "Este RAW no trae datos de corrección: ajústalo a mano."
        elif path:
            texto = "Foto ya revelada por la cámara: ajusta a mano si hace falta."
        self._lens_info.setText(texto)
        self._lens_info.setVisible(bool(texto))

    def reset_calibration(self):
        for key in ("cal_shadow_tint", "cal_red_hue", "cal_red_sat",
                    "cal_green_hue", "cal_green_sat", "cal_blue_hue",
                    "cal_blue_sat"):
            self.current_edits[key] = 0.0
        self._sync_sliders()
        if self.current_path:
            self.store.set(self.current_path, self.current_edits)
        self.request_render()

    def reset_hsl(self):
        for band in engine.HSL_BANDS:
            for comp in "hsl":
                self.current_edits[f"hsl_{band}_{comp}"] = 0.0
        self._sync_hsl_sliders()
        if self.current_path:
            self.store.set(self.current_path, self.current_edits)
        self.request_render()

    def toggle_picker(self, on):
        self._picker_toggled(
            self.pick_btn, on,
            "Haz clic en la foto sobre el color que quieras ajustar")

    def on_color_picked(self, color):
        if self.range_pick_btn.isChecked() or self.depth_pick_btn.isChecked():
            return      # lo atiende on_point_picked
        if self.mix_target_btn.isChecked():
            h, sat, _v, _a = color.getHsvF()
            if sat < 0.06 or h < 0:
                self.statusBar().showMessage(
                    "Ese punto es gris, blanco o negro: no tiene un color "
                    "que mover. Prueba sobre algo con color")
                return
            grados = h * 360.0
            dist = [abs((grados - c + 180.0) % 360.0 - 180.0)
                    for c in engine.HSL_CENTERS]
            banda = engine.HSL_BANDS[dist.index(min(dist))]
            self.on_band_selected(banda)
            nombre = {k: lab for k, lab, _c in HSL_BAND_INFO}.get(banda, banda)
            self.statusBar().showMessage(
                f"Color elegido: {nombre} — mueve Matiz, Saturación o "
                "Luminancia")
            return
        if self.curve_target_btn.isChecked():
            key = CURVE_CHANNELS[self.channel_combo.currentIndex()][0]
            x = engine.curve_input_at(
                self.current_edits, key,
                (color.redF(), color.greenF(), color.blueF()))
            self.curve_widget.add_point_at(x)
            self.statusBar().showMessage(
                f"Tono {round(x * 255)} marcado en la curva — súbelo o bájalo "
                "arrastrando o con las flechas ↑ ↓")
            return
        self.pick_btn.setChecked(False)
        h, s, v, _a = color.getHsvF()
        self.current_edits["pc_sample"] = [max(h, 0.0) * 360.0, s, v]
        self._update_pc_swatch()
        if self.current_path:
            self.store.set(self.current_path, self.current_edits)
        self.request_render()
        self.statusBar().showMessage(
            "Muestra tomada — mueve Matiz / Saturación / Luminancia")

    def _update_pc_swatch(self):
        sample = self.current_edits.get("pc_sample")
        if sample:
            c = QColor.fromHsvF(sample[0] / 360.0, sample[1], sample[2])
            self.pc_swatch.setStyleSheet(
                f"background: {c.name()}; border: 1px solid #666; border-radius: 3px;")
            self.pc_swatch.setToolTip(f"Color muestreado: {c.name()}")
            # el deslizador de matiz recorre toda la rueda desde la muestra
            h0 = float(sample[0])
            set_slider_gradient(self.sliders["pc_hue"],
                                [hue_color(h0 + t) for t in range(-180, 181, 45)])
            set_slider_gradient(self.sliders["pc_sat"],
                                [hue_color(h0, s=0.04, v=0.60),
                                 hue_color(h0, s=1.0)])
            set_slider_gradient(self.sliders["pc_lum"],
                                [hue_color(h0, s=0.90, v=0.15),
                                 hue_color(h0, s=0.45, v=1.0)])
        else:
            self.pc_swatch.setStyleSheet(
                "background: #2c2c2c; border: 1px dashed #555; border-radius: 3px;")
            self.pc_swatch.setToolTip("Sin muestra")
            for key in ("pc_hue", "pc_sat", "pc_lum"):
                set_slider_gradient(self.sliders[key], None)

    def reset_point_color(self):
        self.current_edits["pc_sample"] = []
        for key in ("pc_hue", "pc_sat", "pc_lum"):
            self.current_edits[key] = 0.0
        self.current_edits["pc_range"] = 30.0
        self._sync_sliders()
        if self.current_path:
            self.store.set(self.current_path, self.current_edits)
        self.request_render()

    def reset_current_curve(self):
        key = CURVE_CHANNELS[self.channel_combo.currentIndex()][0]
        self.current_edits[key] = [list(p) for p in engine.DEFAULT_CURVE]
        self._sync_curve_widget()
        if self.current_path:
            self.store.set(self.current_path, self.current_edits)
        self.request_render()

    # ---------- Antes | Despues ----------

    def _before_edits(self):
        """El encuadre que tiene ahora la mitad editada, sin ningun ajuste."""
        e = self.current_edits
        if self.a_brush.isChecked():
            return {}
        geo = {k: e[k] for k in ("rot90", "straighten", "flip_h", "flip_v")
               if e.get(k)}
        if e.get("crop") and not self.crop_mode:
            geo["crop"] = e["crop"]
        return geo

    def _build_ab_bar(self):
        """Herramientas de la vista Antes | Despues, para entrenar el ojo."""
        bar = QWidget()
        h = QHBoxLayout(bar)
        h.setContentsMargins(6, 2, 6, 2)
        h.setSpacing(6)
        self.ab_link = QPushButton(icon("mdi6.link-variant"), "Zoom unido")
        self.ab_link.setCheckable(True)
        self.ab_link.setChecked(True)
        self.ab_link.setToolTip(
            "Unido: las dos mitades hacen zoom y se mueven juntas.\n"
            "Suelto: cada mitad tiene su zoom; arrastra la izquierda por\n"
            "su cuenta (o déjala quieta mientras te mueves por la otra).")
        self.ab_link.toggled.connect(self._ab_link_toggled)
        h.addWidget(self.ab_link)
        self.ab_left = QComboBox()
        self.ab_left.addItems(["Comparar con: original sin editar",
                               "Comparar con: foto de referencia…"])
        self.ab_left.setToolTip(
            "Referencia: pon a la izquierda una foto que te guste (tuya ya\n"
            "terminada o de otro fotógrafo, JPG o RAW) y edita la tuya hasta\n"
            "que se sienta igual. Se queda aunque cambies de foto.")
        self.ab_left.activated.connect(self._ab_left_changed)
        h.addWidget(self.ab_left)
        b_swap = QPushButton(icon("mdi6.swap-horizontal"), "Cambiar lados")
        b_swap.setToolTip("Pasa tu edición a la izquierda y el antes a la derecha")
        b_swap.clicked.connect(self._ab_swap_sides)
        h.addWidget(b_swap)
        b_half = QPushButton(icon("mdi6.arrow-split-vertical"), "Mitad y mitad")
        b_half.setToolTip("Vuelve a poner el divisor al centro.\n"
                          "Arrastra la barra del medio para dar más sitio a un lado.")
        b_half.clicked.connect(self._ab_half)
        h.addWidget(b_half)
        h.addSpacing(12)
        h.addWidget(QLabel("Fondo:"))
        self.ab_bg = QComboBox()
        self.ab_bg.addItems(["Gris oscuro", "Negro", "Gris medio", "Blanco"])
        self.ab_bg.setToolTip(
            "El color alrededor de la foto engaña al ojo: sobre negro todo\n"
            "parece más claro y saturado; sobre blanco, más oscuro.\n"
            "Gris medio es el más honesto para juzgar luz y color.\n"
            "Blanco ayuda a imaginar la foto impresa en papel.")
        self.ab_bg.currentIndexChanged.connect(self._ab_bg_changed)
        h.addWidget(self.ab_bg)
        h.addStretch(1)
        return bar

    def _ab_link_toggled(self, on):
        self.before_view.linked = on
        self.ab_link.setText("Zoom unido" if on else "Zoom suelto")
        self.ab_link.setIcon(icon("mdi6.link-variant" if on
                                  else "mdi6.link-variant-off"))
        self.before_view.setDragMode(QGraphicsView.NoDrag if on
                                     else QGraphicsView.ScrollHandDrag)
        if on:
            self._sync_before()

    def _ab_left_changed(self, idx):
        if idx == 1:
            path, _f = QFileDialog.getOpenFileName(
                self, "Foto de referencia",
                os.path.dirname(self.current_path or ""),
                "Fotos (*.jpg *.jpeg *.png *.tif *.tiff *.dng *.cr2 *.cr3"
                " *.nef *.arw *.raf *.orf *.rw2 *.heic)")
            if not path:
                self.ab_left.setCurrentIndex(0 if not self._ab_ref else 1)
                return
            self._ab_ref = path
            self.ab_left.setItemText(1, "Comparar con: "
                                     + os.path.basename(path) + " (cambiar…)")
            # una referencia es otra foto: su zoom no puede ir unido
            self.ab_link.setChecked(False)
        else:
            self._ab_ref = None
            self.ab_left.setItemText(1, "Comparar con: foto de referencia…")
        self._before = None
        self._ab_labels()
        self._request_before()

    def _ab_labels(self):
        self._lab_antes.setText("REFERENCIA" if self._ab_ref else "ANTES")
        self._lab_antes.adjustSize()

    def _ab_swap_sides(self):
        self._ab_swap = not self._ab_swap
        a, b = self.ab_split.sizes()
        if self._ab_swap:
            self.ab_split.insertWidget(0, self.preview)
        else:
            self.ab_split.insertWidget(0, self.before_view)
        self.ab_split.setSizes([b, a])

    def _ab_half(self):
        w = sum(self.ab_split.sizes())
        self.ab_split.setSizes([w // 2, w - w // 2])

    _AB_FONDOS = ["#1e1e1e", "#000000", "#777777", "#ffffff"]

    def _ab_bg_changed(self, idx):
        c = QColor(self._AB_FONDOS[idx])
        self.preview.setBackgroundBrush(c)
        self.before_view.setBackgroundBrush(c)

    def toggle_compare(self, on):
        self.ab_bar.setVisible(on)
        if not on:
            self._ab_bg_changed(0)       # fuera de la comparacion, lo de siempre
        else:
            self._ab_bg_changed(self.ab_bg.currentIndex())
            self._ab_half()
        self.before_view.setVisible(on)
        self._lab_antes.setVisible(on)
        self._lab_despues.setVisible(on)
        if on:
            self.preview._fit = True   # las dos mitades enteras al empezar
            QTimer.singleShot(0, self.preview._refit)
            self._request_before()
            self.statusBar().showMessage(
                "Antes | Después — pulsa Y para volver a la vista normal")
        else:
            QTimer.singleShot(0, lambda: self.preview._fit
                              and self.preview._refit())

    def _request_before(self):
        path = self.current_path
        if not path or path not in self.base_cache:
            return
        if self._ab_ref:
            # foto de referencia: como la abriria la camara, y se queda
            # aunque cambies de foto
            key = ("ref", self._ab_ref)
            if key in (self._before, self._before_pedido):
                return
            self.before_view.clear_photo("Cargando referencia…")
            self._before_pedido = key
            self.fast_pool.start(BeforeJob(self._ab_ref, None, {}, key,
                                           self.signals))
            return
        geo = self._before_edits()
        key = (path, id(self.base_cache[path]),
               json.dumps(geo, sort_keys=True))
        if key in (self._before, self._before_pedido):
            return
        if self._before is None or self._before[0] != path:
            self.before_view.clear_photo("Cargando…")
        self._before_pedido = key
        self.fast_pool.start(BeforeJob(path, self.base_cache[path], geo, key,
                                       self.signals))

    def on_before_ready(self, path, key, image):
        if key != self._before_pedido:
            return       # llego tarde: ya se pidio otro encuadre u otra foto
        self._before = key
        self._before_pedido = None
        self.before_view.set_photo(QPixmap.fromImage(image), fit=True)
        self._sync_before()

    def _sync_before(self):
        """La mitad «Antes» copia el zoom y el punto mirado de la editada.
        Las dos pueden tener distinta resolucion (borrador / calidad
        completa), asi que se iguala en proporcion a la foto, no en pixeles."""
        bv, pv = self.before_view, self.preview
        if (not bv.linked or not bv.isVisible() or not bv._has_photo
                or not pv._has_photo):
            return
        pp, bp = pv._item.pixmap(), bv._item.pixmap()
        if pp.isNull() or bp.isNull() or not bp.width():
            return
        if pv._fit:
            bv._fit = True
            bv._refit()
            return
        bv._fit = False
        k = pv.transform().m11() * pp.width() / float(bp.width())
        c = pv.mapToScene(pv.viewport().rect().center())
        bv.resetTransform()
        bv.scale(k, k)
        bv.centerOn(c.x() / pp.width() * bp.width(),
                    c.y() / pp.height() * bp.height())

    def toggle_original(self, on):
        if not self.current_path:
            return
        e = self.current_edits
        if (e.get("crop") or e.get("rot90") or e.get("straighten")
                or e.get("flip_h") or e.get("flip_v")):
            self.fit_next = True  # el original no esta recortado: reencuadrar
        self.statusBar().showMessage(
            "Mostrando la foto original — pulsa O para volver a tu edición"
            if on else "Mostrando tu edición")
        self.request_render()

    def restore_photo(self):
        if not self.current_path:
            return
        if QMessageBox.question(
                self, APP_NAME,
                "¿Quitar toda la edición de esta foto y volver al original?\n"
                "(ajustes, curvas, color, recorte y corrector)") != QMessageBox.Yes:
            return
        self.reset_edits()
        self.statusBar().showMessage("Foto restaurada al original")

    def reset_edits(self):
        had_strokes = bool(self.current_edits.get("heal_strokes")
                           or self.current_edits.get("erase_ops"))
        self.current_edits = engine.full_edits()
        self._sync_sliders()
        path = self.current_path
        if path:
            self.store.set(path, self.current_edits)
            if had_strokes:
                # la base en cache ya tenia el borrado aplicado: recargar
                self.base_cache.pop(path, None)
                self.render_cache.pop(path, None)
                self.no_faces.discard(path)
                self.ai_cache.pop(path, None)
                self.face_cache.pop(path, None)
                self.healed.discard(path)
                self.erased.discard(path)
                if path not in self.decoding:
                    self.decoding.add(path)
                    self.preview.clear_photo("Cargando foto…")
                    self.fast_pool.start(DecodeJob(path, self))
                return
        self.request_render()

    def copy_edits(self):
        self.copied_edits = engine.full_edits(self.current_edits)
        self.copied_edits["heal_strokes"] = []  # los trazos son de cada foto
        self.copied_edits["erase_ops"] = []     # los borrados IA tambien
        self.statusBar().showMessage("Ajustes copiados")

    def paste_edits(self):
        if not self.copied_edits:
            self.statusBar().showMessage("No hay ajustes copiados")
            return
        self._apply_to_selection(self.copied_edits, "Ajustes pegados")

    def _apply_to_selection(self, edits, message, groups=None):
        """`groups` (preajustes nuevos) limita lo que se toca a esos bloques;
        sin el se sustituye el revelado entero, que es lo que hacen copiar y
        pegar ajustes y los preajustes de antes."""
        items = self.film.selectedItems()
        if not items:
            return
        for item in items:
            path = item.data(Qt.UserRole)
            # cada foto conserva sus propios trazos del corrector y borrados
            saved = self.store.get(path)
            merged = self._merge_preset(saved, edits, groups)
            self.store.set(path, merged)
            self._update_film_icon(path)  # insignia de edicion al dia
            if path == self.current_path:
                self.current_edits = merged
                self._sync_sliders()
                self.request_render()
        self.statusBar().showMessage(f"{message} en {len(items)} foto(s)")

    # ---------- preajustes ----------
    #
    # Antes vivian al fondo del panel Revelar, en una lista de dos lineas de
    # alto: con muchos preajustes no habia forma comoda de llegar ni de
    # encontrarlos. Ahora tienen un panel propio junto a la foto que se abre
    # y cierra con el boton "Preajustes" (o la tecla P), con buscador y vista
    # previa al pasar el raton, como en Lightroom.

    def _build_preset_drawer(self):
        drawer = QFrame()
        drawer.setObjectName("presetDrawer")
        drawer.setStyleSheet(
            "#presetDrawer { background: #202020; border-left: 1px solid #333;"
            " border-right: 1px solid #333; }"
            "")
        drawer.setMinimumWidth(200)
        drawer.setMaximumWidth(300)
        v = QVBoxLayout(drawer)
        v.setContentsMargins(8, 8, 8, 8)
        v.setSpacing(6)

        head = QHBoxLayout()
        title = QLabel("Preajustes")
        title.setStyleSheet("font-size: 15px; font-weight: bold;")
        head.addWidget(title)
        head.addStretch()
        close = QPushButton(icon("mdi6.close"), "")
        close.setFlat(True)
        close.setFixedSize(26, 26)
        close.setToolTip("Cerrar (P)")
        close.clicked.connect(lambda: self.preset_toggle.setChecked(False))
        head.addWidget(close)
        v.addLayout(head)

        self.preset_search = QLineEdit()
        self.preset_search.setPlaceholderText("Buscar…")
        self.preset_search.setClearButtonEnabled(True)
        self.preset_search.textChanged.connect(self._filter_presets)
        v.addWidget(self.preset_search)

        self.preset_list = QListWidget()
        self.preset_list.setItemDelegate(PresetDelegate(self.preset_list))
        self.preset_list.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.preset_list.setMouseTracking(True)
        self.preset_list.itemDoubleClicked.connect(lambda _: self.apply_preset())
        self.preset_list.itemEntered.connect(self._hover_preset)
        self.preset_list.viewport().installEventFilter(self)
        self.preset_list.setToolTip(
            "Pasa el ratón por encima para ver cómo queda la foto.\n"
            "Doble clic (o Aplicar) para ponerlo.")
        v.addWidget(self.preset_list, 1)

        self.preset_empty = QLabel(
            "Aún no tienes preajustes.\nRevela una foto a tu gusto y pulsa "
            "«Guardar» para usar esos ajustes en otras.")
        self.preset_empty.setWordWrap(True)
        self.preset_empty.setAlignment(Qt.AlignCenter)
        self.preset_empty.setStyleSheet("color: #8a8a8a; padding: 12px;")
        v.addWidget(self.preset_empty)

        b_apply = QPushButton(icon("mdi6.check"), "Aplicar")
        b_apply.setToolTip("Pone el preajuste en las fotos seleccionadas")
        b_apply.clicked.connect(self.apply_preset)
        v.addWidget(b_apply)
        row = QHBoxLayout()
        b_save = QPushButton(icon("mdi6.plus"), "Guardar")
        b_save.setToolTip("Crea un preajuste con los ajustes de esta foto")
        b_save.clicked.connect(self.save_preset)
        b_update = QPushButton(icon("mdi6.refresh"), "Actualizar")
        b_update.setToolTip(
            "Vuelve a guardar el preajuste seleccionado con los ajustes de "
            "ahora, con los mismos bloques que ya llevaba (para cambiar "
            "cuales lleva, usa Guardar con el mismo nombre)")
        b_update.clicked.connect(self.update_preset)
        b_del = QPushButton(icon("mdi6.delete-outline"), "")
        b_del.setToolTip("Eliminar el preajuste seleccionado")
        b_del.setFixedWidth(34)
        b_del.clicked.connect(self.delete_preset)
        row.addWidget(b_save)
        row.addWidget(b_update)
        row.addWidget(b_del)
        v.addLayout(row)

        # la vista previa espera un instante: pasar el raton de largo por la
        # lista no debe lanzar un revelado por cada preajuste que cruzas
        self._preset_hover_timer = QTimer(self)
        self._preset_hover_timer.setSingleShot(True)
        self._preset_hover_timer.setInterval(120)
        self._preset_hover_timer.timeout.connect(self._show_preset_preview)
        self._preset_hover_name = None
        self._preview_edits = None
        return drawer

    def _toggle_preset_drawer(self, on):
        self.preset_drawer.setVisible(on)
        if on:
            self.preset_search.setFocus()
        else:
            self._end_preset_preview()

    def _filter_presets(self, text):
        t = text.strip().lower()
        for i in range(self.preset_list.count()):
            it = self.preset_list.item(i)
            it.setHidden(bool(t) and t not in it.data(Qt.UserRole).lower())

    def eventFilter(self, obj, event):
        # el raton sale de la lista: vuelve la foto como esta de verdad
        if (hasattr(self, "preset_list") and obj is self.preset_list.viewport()
                and event.type() == event.Type.Leave):
            self._end_preset_preview()
        return super().eventFilter(obj, event)

    def _hover_preset(self, item):
        self._preset_hover_name = item.data(Qt.UserRole)
        self._preset_hover_timer.start()

    def _show_preset_preview(self):
        name = self._preset_hover_name
        if not name or not self.current_path:
            return
        edits = presets.load_preset(name)
        if edits is None:
            return
        self._preview_edits = self._merge_preset(
            self.current_edits, edits, presets.load_groups(name))
        self.request_render()

    def _end_preset_preview(self):
        self._preset_hover_timer.stop()
        self._preset_hover_name = None
        if self._preview_edits is not None:
            self._preview_edits = None
            self.request_render(final=True)

    @staticmethod
    def _merge_preset(saved, edits, groups):
        """Como quedan los ajustes de una foto al ponerle `edits`: con
        `groups` (preajustes nuevos) solo esos bloques; sin el, el revelado
        entero. Los trazos del corrector y los borrados son de cada foto."""
        if groups is None:
            merged = engine.full_edits(edits)
        else:
            merged = presets.apply_to(engine.full_edits(saved), edits, groups)
        merged["heal_strokes"] = saved.get("heal_strokes", [])
        merged["erase_ops"] = saved.get("erase_ops", [])
        return merged

    def refresh_presets(self):
        self.preset_list.clear()
        for name in presets.list_presets():
            # el resumen de "que lleva" (incluidas las mascaras, si se
            # guardaron) va en el propio texto, no solo en el tooltip: de un
            # vistazo, sin pasar el raton por cada uno
            resumen = presets.summary(name)
            it = QListWidgetItem(name)
            it.setData(Qt.UserRole, name)
            it.setData(Qt.UserRole + 1, resumen)
            it.setToolTip(f"<b>{name}</b><br>{resumen}")
            self.preset_list.addItem(it)
        vacia = self.preset_list.count() == 0
        self.preset_list.setVisible(not vacia)
        self.preset_empty.setVisible(vacia)
        self._filter_presets(self.preset_search.text())

    def save_preset(self):
        from photoraw.ui.preset_dialog import PresetSaveDialog
        dlg = PresetSaveDialog(self.current_edits, EDIT_LABELS, self,
                               existing=presets.list_presets())
        if dlg.exec() != QDialog.Accepted:
            return
        presets.save_preset(dlg.name, self.current_edits, dlg.groups)
        self.refresh_presets()
        self.statusBar().showMessage(
            f"Preajuste «{dlg.name}» guardado — {presets.summary(dlg.name)}")

    def update_preset(self):
        """Vuelve a guardar el preajuste seleccionado con los ajustes
        actuales, con los mismos bloques que ya llevaba -- sin volver a
        escribir el nombre ni marcar de nuevo las casillas. Para cambiar QUE
        bloques lleva, se usa Guardar con ese mismo nombre (el dialogo
        avisa y deja reelegir)."""
        item = self.preset_list.currentItem()
        if not item:
            self.statusBar().showMessage(
                "Elige un preajuste de la lista para actualizarlo")
            return
        name = item.data(Qt.UserRole)
        groups = presets.load_groups(name)
        if groups is None:   # preajuste antiguo: se guardaba entero
            groups = presets.ALL_GROUPS
        presets.save_preset(name, self.current_edits, groups)
        self.refresh_presets()
        # reseleccionar: si vas a ir ajustando y actualizando varias veces
        # seguidas, que no toque volver a elegirlo de la lista cada vez
        for i in range(self.preset_list.count()):
            it = self.preset_list.item(i)
            if it.data(Qt.UserRole) == name:
                self.preset_list.setCurrentItem(it)
                break
        self.statusBar().showMessage(
            f"Preajuste «{name}» actualizado — {presets.summary(name)}")

    def apply_preset(self):
        item = self.preset_list.currentItem()
        if not item:
            self.statusBar().showMessage("Elige un preajuste de la lista")
            return
        name = item.data(Qt.UserRole)
        edits = presets.load_preset(name)
        self._preset_hover_timer.stop()
        self._preview_edits = None   # ya no es una prueba: pasa a ser de verdad
        self._apply_to_selection(edits, f"Preajuste «{name}» aplicado",
                                 groups=presets.load_groups(name))

    def delete_preset(self):
        item = self.preset_list.currentItem()
        if not item:
            return
        name = item.data(Qt.UserRole)
        if QMessageBox.question(self, "Eliminar", f"¿Eliminar el preajuste «{name}»?") \
                == QMessageBox.Yes:
            presets.delete_preset(name)
            self.refresh_presets()

    # ---------- fusion HDR (bracketing) ----------

    def merge_hdr(self):
        """Junta las tomas de un bracketing en una sola foto.

        Con varias fotos seleccionadas en la tira, esas son la tanda. Sin
        seleccion (o con una sola), se buscan las tandas de la carpeta.
        """
        from photoraw.ui.hdr_dialog import HdrDialog

        if not self.folder:
            QMessageBox.information(self, APP_NAME,
                                    "Abre primero una carpeta de fotos.")
            return

        paths = [Path(i.data(Qt.UserRole)) for i in self.film.selectedItems()]
        auto = len(paths) < 2
        if auto:
            groups = self._detect_hdr_groups()
            if not groups:
                QMessageBox.information(
                    self, APP_NAME,
                    "No he encontrado ninguna tanda de bracketing en esta "
                    "carpeta.\n\nUna tanda son varias fotos disparadas "
                    "seguidas con exposiciones distintas. Si sabes cuáles "
                    "son, selecciónalas en la tira (Ctrl+clic) y vuelve a "
                    "pulsar Fusionar HDR.")
                return
        else:
            groups = [paths]

        dlg = HdrDialog(groups, self, auto_detected=auto)
        if dlg.exec() != QDialog.Accepted:
            return
        self._run_hdr_merge(dlg.groups_to_merge, dlg.params)

    def _detect_hdr_groups(self):
        """Busca tandas de bracketing entre las fotos de la tira."""
        files = [Path(self.film.item(i).data(Qt.UserRole))
                 for i in range(self.film.count())]
        # los HDR ya fusionados no son material de partida
        files = [f for f in files if not f.stem.endswith(hdr.SUFFIX)]
        progress = QProgressDialog("Buscando tandas de bracketing…", None,
                                   0, 100, self)
        progress.setWindowModality(Qt.WindowModal)
        progress.setMinimumDuration(400)
        try:
            return hdr.detect_groups(
                files, progress_cb=lambda p: (progress.setValue(int(p * 100)),
                                              QApplication.processEvents()))
        except Exception as exc:
            self.statusBar().showMessage(f"No se pudo buscar el bracketing: {exc}")
            return []
        finally:
            progress.close()

    def _run_hdr_merge(self, groups, params):
        """Fusiona las tandas a resolucion completa y las mete en la tira."""
        progress = QProgressDialog("Fusionando…", "Cancelar", 0, len(groups), self)
        progress.setWindowModality(Qt.WindowModal)
        progress.setMinimumDuration(0)

        done, reduced, errors, sin_exif = [], [], [], []
        for i, group in enumerate(groups):
            if progress.wasCanceled():
                break
            name = hdr.describe_group(group)
            # se pidio HDR real pero a estas tomas les falta el dato de
            # exposicion: se fusionan con el metodo natural (lo hace fuse_paths)
            if params.get("method") == hdr.HDR and hdr.exposures(group) is None:
                sin_exif.append(name)
            progress.setValue(i)
            progress.setLabelText(f"Fusionando {name}… (puede tardar un rato)")
            QApplication.processEvents()
            try:
                out, was_reduced = self._fuse_full(group, params, progress, name)
                fmt = params.get("format", hdr.DEFAULT_FORMAT)
                dest = hdr.save(out, hdr.output_path(group, self.folder, fmt),
                                fmt)
                del out
                done.append(dest)
                if was_reduced:
                    reduced.append(dest.name)
            except Exception as exc:
                errors.append(f"{name}: {exc}")
        progress.setValue(len(groups))

        for dest in done:
            self._add_photo_to_film(dest)
        if done:
            self.pool.start(ThumbJob(done, self.signals, self.thumb_cancel))
            item = self._film_item(str(done[-1]))
            if item is not None:
                self.film.setCurrentItem(item)   # abre el HDR recien hecho
            self.statusBar().showMessage(
                f"{len(done)} foto(s) HDR creada(s) en {self.folder}")

        msg = []
        if done:
            msg.append("HDR creado(s):\n" + "\n".join(f"• {d.name}" for d in done))
        if reduced:
            msg.append("A media resolución por falta de memoria:\n"
                       + "\n".join(f"• {n}" for n in reduced))
        if sin_exif:
            msg.append("Fusionadas con el método natural porque no traen los "
                       "datos de exposición en el EXIF:\n"
                       + "\n".join(f"• {n}" for n in sin_exif))
        if errors:
            msg.append("No se pudieron fusionar:\n" + "\n".join(errors))
        if msg:
            QMessageBox.information(self, APP_NAME, "\n\n".join(msg))

    def _fuse_full(self, group, params, progress, name):
        """Fusiona una tanda a resolucion completa.

        Tres RAW de muchos megapixeles a la vez son varios GB de pirámides
        en memoria, asi que si no cabe se reintenta a media resolucion en vez
        de dejar al usuario sin su HDR. Devuelve (imagen, se_redujo).
        """
        def report(p):
            progress.setLabelText(
                f"Leyendo las tomas de {name}… {int(p * 100)} %")
            QApplication.processEvents()

        try:
            return hdr.fuse_paths(group, params, progress_cb=report), False
        except (MemoryError, cv2.error):
            progress.setLabelText(
                f"{name}: no cabe en memoria, probando a media resolución…")
            QApplication.processEvents()
            return hdr.fuse_paths(group, params, half_size=True), True

    def _add_photo_to_film(self, path):
        """Mete una foto nueva en la tira, en su sitio segun el nombre."""
        path = Path(path)
        existing = self._film_item(str(path))
        if existing is not None:
            return existing
        placeholder = QPixmap(150, 150)
        placeholder.fill(Qt.darkGray)
        item = QListWidgetItem(QIcon(placeholder), path.name)
        item.setData(Qt.UserRole, str(path))
        item.setSizeHint(QSize(165, 180))
        row = self.film.count()
        for i in range(self.film.count()):
            other = Path(self.film.item(i).data(Qt.UserRole)).name.lower()
            if other > path.name.lower():
                row = i
                break
        self.film.insertItem(row, item)
        return item

    # ---------- exportar ----------

    def _export_ai_step(self, path, key, work, label, progress, meta=False):
        """Un paso de IA de la exportacion, con memoria en el disco.

        Los modelos trabajan aqui sobre la foto ENTERA (no sobre la vista
        previa reducida), y eso son minutos: ~1 s por cada mosaico de 512 px,
        117 mosaicos en una foto de 24 MP. Guardar el resultado hace que la
        segunda exportacion de la misma foto -- reexportar a otra carpeta,
        cambiar de tamano de salida, repetir el lote -- salga al instante.

        La clave lleva la huella de la imagen de entrada y de los ajustes, asi
        que si tocas el revelado el resultado guardado deja de valer solo."""
        hit = diskcache.load_result(path, key)
        if hit is not None:
            return hit if meta else hit[0]
        progress.setLabelText(label)
        QApplication.processEvents()
        result = work()
        if meta:
            diskcache.save_result(path, key, result[0], meta=result[1])
        else:
            diskcache.save_result(path, key, result)
        return result

    @staticmethod
    def _q8(arr):
        """Redondea como se guarda en el cache (16 bits). Sin esto la
        huella de los pasos siguientes cambiaria entre la exportacion que
        calcula y la que lee de cache, y ya nunca acertarian."""
        return diskcache.quantize(arr)

    @staticmethod
    def _export_progress(progress, label):
        """Callback de porcentaje para los modelos: ademas de mover la barra,
        atiende al boton Cancelar (antes la ventana se quedaba clavada en 0 %
        durante los minutos que tardaba la IA)."""
        def cb(p):
            if progress.wasCanceled():
                raise ai.Cancelled()
            progress.setLabelText(f"{label} {min(int(p * 100), 99)} %")
            QApplication.processEvents()
        return cb

    def quitar_fondo(self):
        """Ventana de la varita magica sobre la foto revelada actual."""
        if not self.current_path or self._hist_arr is None:
            QMessageBox.information(self, APP_NAME, "Abre una foto primero.")
            return
        alfa = loader.load_alpha(self.current_path)
        if alfa is not None:
            # la transparencia del archivo, girada y recortada como la foto
            alfa = engine.detail_geometry(
                np.repeat(alfa[..., None], 3, axis=2),
                self.current_edits)[..., 0]
        dlg = QuitarFondoDialog(self, self._hist_arr,
                                self.current_edits.get("bg_remove"), alfa)
        dlg.resize(1400, 860)
        if dlg.exec() != QDialog.Accepted:
            return
        cfg = dlg.resultado()
        if cfg:
            self.current_edits["bg_remove"] = cfg
            self.statusBar().showMessage(
                "Fondo quitado: se aplica al exportar (sale en PNG transparente)", 8000)
        else:
            self.current_edits.pop("bg_remove", None)
            self.statusBar().showMessage("Sin quitar fondo", 5000)
        self.store.set(self.current_path, self.current_edits)

    def export_selected(self):
        items = self.film.selectedItems()
        if not items:
            QMessageBox.information(self, APP_NAME, "Selecciona al menos una foto en la tira.")
            return
        dlg = ExportDialog(self, self._hist_arr, len(items),
                           (ajustes.get("exportar") or {}).get("carpeta", ""))
        if dlg.exec() != QDialog.Accepted:
            return
        out_dir = Path(dlg.carpeta.text().strip())
        sr_scale = dlg.escala()
        self._export_cfg = dlg.config()
        if sr_scale > 1 and not upscale.model_available():
            if QMessageBox.question(
                    self, APP_NAME,
                    "Hace falta descargar el modelo de superresolución (~64 MB) "
                    "una sola vez.\n¿Descargar ahora?") != QMessageBox.Yes:
                return
            dl = QProgressDialog("Descargando modelo…", None, 0, 100, self)
            dl.setWindowModality(Qt.WindowModal)
            dl.setMinimumDuration(0)
            try:
                upscale.download_model(
                    lambda p: (dl.setValue(int(p * 100)),
                               QApplication.processEvents()))
            except Exception as exc:
                dl.close()
                QMessageBox.warning(self, APP_NAME, f"Falló la descarga: {exc}")
                return
            dl.close()

        progress = QProgressDialog("Exportando…", "Cancelar", 0, len(items), self)
        progress.setWindowModality(Qt.WindowModal)
        progress.setMinimumDuration(0)
        # el adelanto de Ruido IA en segundo plano se aparta mientras tanto
        self.exporting = True
        try:
            self._export_items(items, out_dir, sr_scale, progress)
        finally:
            self.exporting = False

    def _export_items(self, items, out_dir, sr_scale, progress):

        import cv2
        done = 0
        for i, item in enumerate(items):
            if progress.wasCanceled():
                break
            path = Path(item.data(Qt.UserRole))
            progress.setLabelText(f"Exportando {path.name}…")
            progress.setValue(i)
            QApplication.processEvents()
            try:
                base = loader.load_full(path)
                edits = engine.full_edits(self.store.get(path))
                strokes = edits.get("heal_strokes")
                if strokes and heal.model_available():
                    def do_heal(b=base, s=strokes):
                        mask = heal.rasterize_strokes(s, *b.shape[:2])
                        return self._q8(heal.inpaint(
                            b, mask,
                            progress_cb=self._export_progress(
                                progress, f"Corrector en {path.name}…")))
                    base = self._export_ai_step(
                        path, "heal5-" + diskcache.result_key(base, strokes),
                        do_heal, f"Corrector en {path.name}…", progress)
                erase_ops = edits.get("erase_ops")
                if erase_ops and generative.model_available():
                    def do_erase(b=base, ops=erase_ops):
                        out = b
                        for j, op in enumerate(ops):
                            hb, wb = out.shape[:2]
                            wmap = generative.decode_map(op["map"], hb, wb)
                            if wmap is None:
                                continue
                            out = generative.erase(
                                out, wmap, seed=int(op.get("seed", 0)),
                                progress_cb=self._export_progress(
                                    progress,
                                    f"Borrado generativo en {path.name}… "
                                    f"({j + 1}/{len(ops)})"))
                        return self._q8(out)
                    base = self._export_ai_step(
                        path,
                        "erase3-" + diskcache.result_key(
                            base, json.dumps(erase_ops, sort_keys=True,
                                             default=str)),
                        do_erase,
                        f"Borrado generativo en {path.name}… (puede tardar)",
                        progress)
                ai_masks = {}
                mask_types = set().union(*(engine.mask_kinds(m)
                                           for m in (edits.get("masks") or [])))
                if (mask_types & {"subject", "background"}
                        and masks_ai.model_available()):
                    ai_masks["subject"] = self._export_ai_step(
                        path, "subj2-" + diskcache.result_key(base),
                        lambda b=base: masks_ai.subject_mask(b),
                        f"Máscara IA en {path.name}…", progress)
                if "sky" in mask_types and masks_ai.sky_available():
                    ai_masks["sky"] = self._export_ai_step(
                        path, "sky1-" + diskcache.result_key(base),
                        lambda b=base: masks_ai.sky_mask(b),
                        f"Cielo IA en {path.name}…", progress)
                if "depth" in mask_types and masks_ai.depth_available():
                    ai_masks["depth"] = self._export_ai_step(
                        path, "dep1-" + diskcache.result_key(base),
                        lambda b=base: masks_ai.depth_map(b),
                        f"Profundidad IA en {path.name}…", progress)
                if "face_part" in mask_types and face_parse.model_available():
                    ai_masks["face_labels"] = self._export_ai_step(
                        path, "fpl3-" + diskcache.result_key(base),
                        lambda b=base: face_parse.parse_labels(b),
                        f"Retrato IA en {path.name}…", progress)
                ai_masks = ai_masks or None
                original = base
                mask_adj = [m.get("adjust") or {}
                            for m in (edits.get("masks") or [])]
                need_den = any(a.get("ai_denoise") for a in mask_adj)
                need_fac = any(a.get("ai_face") for a in mask_adj)
                denoised = faced = None
                amount = edits.get("ai_denoise", 0.0) / 100.0
                if (amount > 0 or need_den) and ai.model_available():
                    denoised = self._export_ai_step(
                        path, "den2-" + diskcache.result_key(base),
                        lambda b=base: ai.denoise(
                            b, progress_cb=self._export_progress(
                                progress, f"Ruido IA en {path.name}…")),
                        f"IA en {path.name}… (puede tardar un rato)", progress)
                    if amount > 0:
                        base = base * (1.0 - amount) + denoised * amount
                f_amount = edits.get("ai_face", 0.0) / 100.0
                if (f_amount > 0 or need_fac) and faces.models_available():
                    def do_faces(b=original):
                        arr, n = faces.enhance_faces(
                            b, progress_cb=self._export_progress(
                                progress, f"IA rostros en {path.name}…"))
                        # "no hay caras" tambien se guarda (array de mentira y
                        # meta=0), si no se rebuscarian en cada exportacion
                        return (arr, n) if n else (np.zeros((1, 1, 3), np.uint8), 0)
                    faced, n = self._export_ai_step(
                        path,
                        f"fac2-{faces.current_model()}-"
                        + diskcache.result_key(original),
                        do_faces, f"IA rostros en {path.name}…",
                        progress, meta=True)
                    if not n:
                        faced = None
                    elif f_amount > 0:
                        base = np.clip(base + (faced - original) * f_amount, 0.0, 1.0)
                out = engine.apply_edits(base, edits, ai_masks=ai_masks,
                                         denoised=denoised, faced=faced,
                                         is_raw=loader.is_raw(path),
                                         camera=loader.camera_tones(path),
                                         wb_color=wb.camera_color(path))
                if sr_scale > 1:
                    progress.setLabelText(
                        f"Superresolución {sr_scale}× en {path.name}…")
                    QApplication.processEvents()
                    out = upscale.upscale(
                        out.astype(np.float32) / 255.0, scale=sr_scale,
                        progress_cb=self._export_progress(
                            progress,
                            f"Superresolución {sr_scale}× en {path.name}…"))
                cfg = self._export_cfg
                propio = (self.store.get(path) or {}).get("bg_remove")
                alfa_origen = None
                if cfg["formato"] == "PNG" or fondo.activo(propio):
                    alfa_origen = loader.load_alpha(path)
                    if alfa_origen is not None:
                        alfa_origen = engine.detail_geometry(
                            np.repeat(alfa_origen[..., None], 3, axis=2),
                            edits)[..., 0]
                        alfa_origen = cv2.resize(
                            alfa_origen, (out.shape[1], out.shape[0]),
                            interpolation=cv2.INTER_LINEAR)
                png = (cfg["formato"] == "PNG" or cfg["quitar_fondo"]
                       or fondo.activo(propio))
                dest = out_dir / (path.stem + (".png" if png else ".jpg"))
                if fondo.activo(propio) or (alfa_origen is not None
                                            and not cfg["quitar_fondo"]):
                    # lo hecho en «Quitar fondo» manda sobre lo de la ventana
                    # de exportar; y un PNG transparente sigue transparente
                    alfa_ia = None
                    if fondo.necesita_ia(propio):
                        progress.setLabelText(f"Quitando fondo en {path.name}…")
                        QApplication.processEvents()
                        alfa_ia = fondo.alfa_por_ia(out)
                    out = fondo.aplicar_edicion(out, propio, alfa_ia, alfa_origen)
                    out = cv2.cvtColor(out, cv2.COLOR_RGBA2BGRA)
                elif cfg["quitar_fondo"]:
                    alfa_ia = None
                    if cfg["metodo"] == "ia":
                        progress.setLabelText(f"Quitando fondo en {path.name}…")
                        QApplication.processEvents()
                        alfa_ia = fondo.alfa_por_ia(out)
                    out = fondo.quitar(out, dict(cfg, recortar=False),
                                       alfa_ia=alfa_ia)
                    if alfa_origen is not None:
                        out[..., 3] = (out[..., 3] * alfa_origen + 0.5).astype(np.uint8)
                    if cfg.get("recortar"):
                        out = fondo.recortar(out)
                    out = cv2.cvtColor(out, cv2.COLOR_RGBA2BGRA)
                else:
                    out = cv2.cvtColor(out, cv2.COLOR_RGB2BGR)
                # cv2.imwrite falla en Windows con rutas con tildes o enes
                # (p.ej. "Héctor") sin avisar: no escribe nada y no lanza
                # excepcion, asi que la exportacion se daba por buena sin
                # serlo. Codificar en memoria y escribir con Path si
                # funciona con cualquier ruta.
                if png:
                    ok, buf = cv2.imencode(".png", out,
                                           [cv2.IMWRITE_PNG_COMPRESSION, 3])
                else:
                    ok, buf = cv2.imencode(
                        ".jpg", out,
                        [cv2.IMWRITE_JPEG_QUALITY, int(cfg["calidad"])])
                if not ok:
                    raise OSError(f"no se pudo generar el archivo de {path.name}")
                dest.write_bytes(buf.tobytes())
                done += 1
            except ai.Cancelled:
                break    # pulsaste Cancelar mientras trabajaba un modelo
            except Exception as exc:
                self.statusBar().showMessage(f"Error con {path.name}: {exc}")
        progress.setValue(len(items))
        QMessageBox.information(self, APP_NAME,
                                f"Exportadas {done} de {len(items)} fotos a:\n{out_dir}")

    def closeEvent(self, event):
        self.thumb_cancel["stop"] = True
        # Detener la IA al cerrar. Sin esto, Qt espera educadamente a que el
        # trabajo en curso termine antes de acabar el proceso: cerrabas la
        # ventana, desaparecia de la pantalla... y PhotoRAW seguia vivo e
        # invisible quemando la GPU hasta acabar el borrado (asi aparecio un
        # proceso fantasma con 10 minutos de CPU y sin ninguna ventana).
        self.ai_cancel["stop"] = True
        self.pool.clear()        # los trabajos que aun no habian empezado
        self.fast_pool.clear()
        if self.mask_save_timer.isActive():
            self.mask_save_timer.stop()
            self._save_masks()
        if self.store:
            self.store.save()
        super().closeEvent(event)


class StartupSplash(QWidget):
    """Pantalla de carga del arranque.

    Abrir los modelos de IA bloquea el programa unos segundos (el del
    corrector, ~11 s), asi que en vez de enseñar la ventana principal
    congelada se enseña esto: una pantalla que dice en que va. El programa
    aparece cuando ya esta todo listo.

    Va por pasos y no lleva animacion a proposito: mientras un modelo se
    abre no se puede repintar nada, asi que un aro girando se quedaria
    clavado y pareceria colgado. El texto se cambia ANTES de cada paso."""

    ANCHO, ALTO = 460, 210

    def __init__(self):
        super().__init__(None, Qt.FramelessWindowHint | Qt.WindowStaysOnTopHint)
        self.setFixedSize(self.ANCHO, self.ALTO)
        pantalla = QApplication.primaryScreen().geometry()
        self.move(pantalla.center().x() - self.ANCHO // 2,
                  pantalla.center().y() - self.ALTO // 2)

        caja = QVBoxLayout(self)
        caja.setContentsMargins(34, 28, 34, 26)
        caja.setSpacing(6)

        titulo = QLabel(APP_NAME)
        titulo.setStyleSheet("font-size: 30px; font-weight: 600; color: #f0f0f0;")
        caja.addWidget(titulo)
        lema = QLabel("Revelado RAW con IA en tu propia tarjeta gráfica")
        lema.setStyleSheet("color: #8a8a8a;")
        caja.addWidget(lema)
        caja.addStretch(1)

        self.paso_txt = QLabel("Iniciando…")
        self.paso_txt.setStyleSheet("color: #d8d8d8;")
        caja.addWidget(self.paso_txt)
        self.barra = QProgressBar()
        self.barra.setFixedHeight(6)
        self.barra.setTextVisible(False)
        caja.addWidget(self.barra)

    def paso(self, texto, hecho, total):
        self.paso_txt.setText(texto)
        self.barra.setRange(0, total)
        self.barra.setValue(hecho)
        # repintar AHORA: en cuanto empiece el paso, el programa se queda
        # sordo hasta que termine
        QApplication.processEvents()

    def paintEvent(self, _event):
        pt = QPainter(self)
        pt.setRenderHint(QPainter.Antialiasing)
        pt.setPen(QPen(QColor(70, 70, 70), 1))
        pt.setBrush(QColor(30, 30, 30))
        pt.drawRoundedRect(QRectF(0.5, 0.5, self.width() - 1, self.height() - 1),
                           10, 10)
        pt.end()


def _cargar_ia(splash):
    """Mira el equipo y abre los modelos antes de enseñar el programa."""
    splash.paso("Buscando tarjeta gráfica…", 0, 5)
    info = hardware.detectar()
    splash.paso(hardware.resumen(), 1, 5)

    tareas = [("el corrector", heal), ("las máscaras de sujeto", masks_ai),
              ("la superresolución", upscale)]
    tareas = [(n, m) for n, m in tareas if m.model_available()]
    total = len(tareas) + 2
    primera = None
    for i, (nombre, modulo) in enumerate(tareas):
        splash.paso(f"Cargando {nombre}…", i + 1, total)
        try:
            sesion = modulo._get_session()
            primera = primera or sesion
        except Exception:
            pass   # sin esa IA se arranca igual; ya avisara al usarla
    if primera is not None:
        # la prueba de fuego: ver que proveedor uso de verdad un modelo ya
        # cargado (CUDA puede estar listado y luego caer a CPU sin avisar)
        info = hardware.confirmar_con_sesion(primera)
    splash.paso("Abriendo PhotoRAW…", total - 1, total)


def main():
    app = QApplication(sys.argv)
    app.setApplicationName(APP_NAME)
    app.setStyleSheet(DARK_STYLE)
    splash = StartupSplash()
    splash.show()
    app.processEvents()
    _cargar_ia(splash)
    win = MainWindow()
    win.show()
    splash.close()
    # se vuelve a donde lo dejaste: la carpeta de la ultima sesion. Va
    # despues de show() para que la ventana ya este en pantalla mientras se
    # leen las miniaturas, en vez de dejarte mirando el vacio.
    ultima = ajustes.ultima_carpeta()
    if ultima is not None:
        app.processEvents()
        win.load_folder(ultima)
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
