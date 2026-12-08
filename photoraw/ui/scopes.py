"""Vectorscopio: la rueda de color de los editores de video, como el de
Lightroom.

Cada pixel de la foto se coloca segun su COLOR: el angulo es el tono (rojo
arriba a la izquierda, amarillo a la izquierda, verde abajo, cian abajo a la
derecha, azul a la derecha, magenta arriba a la derecha) y la distancia al
centro es la saturacion. Una nube pegada al centro es una foto apagada; una
que se va hacia un lado es una foto con dominante de ese color.

La linea de la piel: casi todas las pieles, de cualquier tono, caen sobre
esa misma linea (cambia la distancia, no el angulo). Si la nube de una cara
se tuerce hacia el amarillo o el magenta de la linea, la piel tiene un
tinte que corregir.

Se usa la convencion de los vectorscopios de video (YCbCr BT.709): asi las
posiciones de los colores y la linea de piel son las que se ven en
cualquier tutorial."""
import math

import numpy as np
from PySide6.QtCore import Qt, QPointF, QRectF
from PySide6.QtGui import (QColor, QConicalGradient, QImage, QPainter, QPen,
                           QBrush)
from PySide6.QtWidgets import QWidget

KR, KB = 0.2126, 0.0722
KG = 1.0 - KR - KB
# magnitud de croma que llega al aro (los primarios puros quedan cerca)
RING = 0.62
BINS = 160          # resolucion de la nube
SKIN_DEG = 123.0    # linea de la piel de los vectorscopios de video

TARGETS = [("R", (1, 0, 0)), ("Mg", (1, 0, 1)), ("B", (0, 0, 1)),
           ("Cy", (0, 1, 1)), ("G", (0, 1, 0)), ("Yl", (1, 1, 0))]


def chroma(rgb):
    """rgb 0..1 (N, 3) -> (cb, cr), cada uno en -0,5..0,5."""
    rgb = np.asarray(rgb, np.float32)
    y = rgb @ np.array([KR, KG, KB], np.float32)
    cb = (rgb[..., 2] - y) / (2.0 * (1.0 - KB))
    cr = (rgb[..., 0] - y) / (2.0 * (1.0 - KR))
    return cb, cr


class VectorscopeWidget(QWidget):
    def __init__(self):
        super().__init__()
        self.setMinimumHeight(200)
        self._cloud = None        # QImage BINS x BINS con la nube
        self._hover = None        # (cb, cr) del pixel bajo el raton
        self.setToolTip(
            "Vectorscopio: cada punto es un color de la foto.\n"
            "El ángulo es el tono y la distancia al centro, la saturación.\n"
            "Nube pegada al centro = foto apagada; corrida hacia un lado =\n"
            "dominante de ese color.\n\n"
            "La línea blanca es la línea de la piel: las pieles bien\n"
            "equilibradas, claras u oscuras, caen sobre ella.\n"
            "Pasa el ratón por la foto y la + marca ese punto en la rueda.")

    def heightForWidth(self, w):
        return w

    def hasHeightForWidth(self):
        return True

    def set_image(self, img):
        """img: la foto revelada, uint8 o float 0..1 (H, W, 3)."""
        if img is None or img.size == 0:
            self._cloud = None
            self.update()
            return
        flat = img.reshape(-1, 3)
        paso = max(1, flat.shape[0] // 160_000)   # de sobra para la nube
        flat = flat[::paso]
        rgb = flat.astype(np.float32)
        if flat.dtype == np.uint8:
            rgb /= 255.0
        cb, cr = chroma(rgb)
        half = BINS / 2.0
        ix = np.clip((cb / RING * half + half).astype(np.int32), 0, BINS - 1)
        iy = np.clip((-cr / RING * half + half).astype(np.int32), 0, BINS - 1)
        idx = iy * BINS + ix
        n = np.bincount(idx, minlength=BINS * BINS).astype(np.float32)
        suma = np.stack([np.bincount(idx, weights=rgb[:, c],
                                     minlength=BINS * BINS)
                         for c in range(3)], 1).astype(np.float32)
        hay = n > 0
        color = np.zeros_like(suma)
        color[hay] = suma[hay] / n[hay, None]
        # color medio de cada casilla llevado a brillo pleno, mezclado con
        # blanco: se reconoce el tono y la nube se ve sobre el fondo oscuro
        color /= np.maximum(color.max(1, keepdims=True), 1e-3)
        color = 0.55 * color + 0.45
        # densidad en escala logaritmica: si no, solo se veria el pico
        dens = np.log1p(n) / max(np.log1p(n.max()), 1e-6)
        alpha = np.clip(dens ** 0.6 * 1.15, 0.0, 1.0)
        alpha[hay] = np.maximum(alpha[hay], 0.25)
        rgba = np.empty((BINS * BINS, 4), np.uint8)
        # QImage Format_ARGB32 en memoria: B, G, R, A
        rgba[:, 0] = color[:, 2] * 255
        rgba[:, 1] = color[:, 1] * 255
        rgba[:, 2] = color[:, 0] * 255
        rgba[:, 3] = alpha * 255
        rgba = rgba.reshape(BINS, BINS, 4)
        self._buf = np.ascontiguousarray(rgba)
        self._cloud = QImage(self._buf.data, BINS, BINS, BINS * 4,
                             QImage.Format_ARGB32).copy()
        self.update()

    def set_hover(self, rgb):
        """rgb 0..1 del pixel bajo el raton, o None."""
        if rgb is None:
            self._hover = None
        else:
            cb, cr = chroma(np.asarray(rgb, np.float32)[None])
            self._hover = (float(cb[0]), float(cr[0]))
        self.update()

    # ---- dibujo ----

    def _geom(self):
        lado = min(self.width(), self.height())
        r = lado / 2.0 - 14
        c = QPointF(self.width() / 2.0, self.height() / 2.0)
        return c, r

    def _pt(self, c, r, cb, cr):
        return QPointF(c.x() + cb / RING * r, c.y() - cr / RING * r)

    def paintEvent(self, _event):
        pt = QPainter(self)
        pt.setRenderHint(QPainter.Antialiasing)
        pt.fillRect(self.rect(), QColor(30, 30, 30))
        c, r = self._geom()

        # disco de fondo
        pt.setPen(Qt.NoPen)
        pt.setBrush(QColor(22, 22, 22))
        pt.drawEllipse(c, r, r)

        # aro de tonos: cada angulo con el color que de verdad le toca
        grad = QConicalGradient(c, 0.0)
        for k in range(37):
            ang = k * 10.0
            # color puro cuyo croma apunta a este angulo
            rad = math.radians(ang)
            cb, cr = math.cos(rad), math.sin(rad)
            # de (cb, cr) a RGB con luz media
            y = 0.5
            rr = y + 2 * (1 - KR) * cr * 0.25
            bb = y + 2 * (1 - KB) * cb * 0.25
            gg = (y - KR * rr - KB * bb) / KG
            col = np.clip([rr, gg, bb], 0, 1)
            col = col / max(col.max(), 1e-3)
            grad.setColorAt(k / 36.0, QColor.fromRgbF(*col))
        pen = QPen(QBrush(grad), 5)
        pt.setPen(pen)
        pt.setBrush(Qt.NoBrush)
        pt.drawEllipse(c, r, r)

        # cruces y diagonales punteadas, como en Lightroom
        pt.setPen(QPen(QColor(85, 85, 85), 1, Qt.DashLine))
        for _n, rgb in TARGETS:
            cb, cr = chroma(np.array([rgb], np.float32))
            ang = math.atan2(float(cr[0]), float(cb[0]))
            pt.drawLine(c, QPointF(c.x() + math.cos(ang) * r,
                                   c.y() - math.sin(ang) * r))

        # nube de la foto
        if self._cloud is not None:
            pt.setRenderHint(QPainter.SmoothPixmapTransform)
            pt.drawImage(QRectF(c.x() - r, c.y() - r, 2 * r, 2 * r),
                         self._cloud)

        # linea de la piel
        rad = math.radians(SKIN_DEG)
        pt.setPen(QPen(QColor(235, 235, 235, 170), 1.4))
        pt.drawLine(c, QPointF(c.x() + math.cos(rad) * r,
                               c.y() - math.sin(rad) * r))
        f = pt.font()
        f.setPointSizeF(7.5)
        pt.setFont(f)
        pt.setPen(QColor(200, 200, 200))
        lx = c.x() + math.cos(rad) * (r + 2) - 22
        ly = c.y() - math.sin(rad) * (r + 2) - 4
        pt.drawText(QRectF(lx, ly - 8, 30, 12), Qt.AlignCenter, "piel")

        # objetivos de los colores puros: punto en el aro y marca al 75 %
        for _n, rgb in TARGETS:
            cb, cr = chroma(np.array([rgb], np.float32))
            cb, cr = float(cb[0]), float(cr[0])
            ang = math.atan2(cr, cb)
            p_aro = QPointF(c.x() + math.cos(ang) * r,
                            c.y() - math.sin(ang) * r)
            pt.setPen(QPen(QColor(20, 20, 20), 1.5))
            pt.setBrush(QColor.fromRgbF(*rgb))
            pt.drawEllipse(p_aro, 5.5, 5.5)
            p75 = self._pt(c, r, cb * 0.75, cr * 0.75)
            nx, ny = -math.sin(ang) * 4, -math.cos(ang) * 4
            pt.setPen(QPen(QColor(150, 150, 150), 1.2))
            pt.drawLine(QPointF(p75.x() - nx, p75.y() - ny),
                        QPointF(p75.x() + nx, p75.y() + ny))

        # centro
        pt.setPen(QPen(QColor(120, 120, 120), 1))
        pt.drawLine(QPointF(c.x() - 4, c.y()), QPointF(c.x() + 4, c.y()))
        pt.drawLine(QPointF(c.x(), c.y() - 4), QPointF(c.x(), c.y() + 4))

        # el pixel bajo el raton
        if self._hover is not None:
            p = self._pt(c, r, *self._hover)
            for col, w in ((QColor(0, 0, 0, 200), 3.5),
                           (QColor(255, 255, 255), 1.5)):
                pt.setPen(QPen(col, w))
                pt.drawLine(QPointF(p.x() - 7, p.y()), QPointF(p.x() + 7, p.y()))
                pt.drawLine(QPointF(p.x(), p.y() - 7), QPointF(p.x(), p.y() + 7))
        pt.end()
