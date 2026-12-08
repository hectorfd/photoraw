"""Barra del Rango de profundidad, como la de Lightroom.

    [  fundido  |   CAJA: entra entero   |  fundido  ]
    ^ triangulo a   ^ borde b       borde c ^    triangulo d ^

De izquierda (cerca) a derecha (lejos). Se arrastra:
  - el centro de la caja: mueve todo el rango a otra distancia;
  - un borde de la caja: ensancha o estrecha lo que entra entero (el
    triangulo de ese lado le acompaña, el degradado no cambia);
  - un triangulo: solo el degradado de ese lado (mas corto = corte seco).
Dentro de la barra se dibuja cuanta foto hay a cada distancia, para ver
donde estan los "montones" (el primer plano, la casa, el monte del fondo).

Los numeros de los lados son los de Lightroom: a/b a la izquierda y c/d a
la derecha, de 0 (lo mas cerca) a 100 (lo mas lejos)."""
import numpy as np
from PySide6.QtCore import Qt, QPointF, QRectF, Signal
from PySide6.QtGui import QColor, QLinearGradient, QPainter, QPen, QPolygonF
from PySide6.QtWidgets import QWidget


class DepthRangeWidget(QWidget):
    rangeChanged = Signal(list)      # mientras arrastras
    rangeFinished = Signal(list)     # al soltar

    LADO = 44          # ancho reservado a los numeros de cada lado
    ALTO_BARRA = 26
    MIN_CAJA = 0.02

    def __init__(self):
        super().__init__()
        self.setMinimumHeight(60)
        self.setMouseTracking(True)
        self.rango = [0.0, 0.0, 0.25, 0.45]
        self._hist = None
        self._drag = None          # (que, x inicial, rango inicial)
        self.setToolTip(
            "Izquierda = cerca, derecha = lejos.\n"
            "Arrastra el centro de la caja para elegir otra distancia,\n"
            "sus bordes para ensanchar lo que entra entero, y los\n"
            "triángulos para hacer el degradado más largo o más corto.")

    def set_range(self, rango):
        self.rango = [float(x) for x in rango]
        self.update()

    def set_depth(self, prof):
        """Mapa de profundidad 0..1 para dibujar el reparto en la barra."""
        if prof is None:
            self._hist = None
        else:
            h, _ = np.histogram(prof[::4, ::4], bins=64, range=(0.0, 1.0))
            h = h.astype(np.float32)
            self._hist = h / max(float(h.max()), 1.0)
        self.update()

    # ---- geometria ----

    def _barra(self):
        return QRectF(self.LADO, 4, max(self.width() - 2 * self.LADO, 10),
                      self.ALTO_BARRA)

    def _x(self, v):
        r = self._barra()
        return r.left() + v * r.width()

    def _v(self, x):
        r = self._barra()
        return min(max((x - r.left()) / r.width(), 0.0), 1.0)

    def _hit(self, pos):
        a, b, c, d = self.rango
        r = self._barra()
        x, y = pos.x(), pos.y()
        if y > r.bottom() - 2:                       # zona de triangulos
            if abs(x - self._x(a)) <= 8:
                return "a"
            if abs(x - self._x(d)) <= 8:
                return "d"
        if abs(x - self._x(b)) <= 5:
            return "b"
        if abs(x - self._x(c)) <= 5:
            return "c"
        if self._x(b) < x < self._x(c):
            return "caja"
        return None

    # ---- raton ----

    def mousePressEvent(self, e):
        if e.button() != Qt.LeftButton:
            return
        que = self._hit(e.position())
        if que is None:
            # clic fuera de la caja: la caja salta ahi (mismo ancho)
            v = self._v(e.position().x())
            a, b, c, d = self.rango
            medio = (b + c) / 2.0
            self.rango = self._mover([a, b, c, d], v - medio)
            self.rangeChanged.emit(list(self.rango))
            que = "caja"
        self._drag = (que, e.position().x(), list(self.rango))
        self.update()

    def mouseMoveEvent(self, e):
        if self._drag is None:
            que = self._hit(e.position())
            self.setCursor(Qt.SizeHorCursor if que in ("a", "b", "c", "d")
                           else Qt.OpenHandCursor if que == "caja"
                           else Qt.PointingHandCursor)
            return
        que, x0, r0 = self._drag
        dv = (e.position().x() - x0) / self._barra().width()
        a, b, c, d = r0
        if que == "caja":
            nuevo = self._mover(r0, dv)
        elif que == "b":
            nb = min(max(b + dv, 0.0), c - self.MIN_CAJA)
            nuevo = [max(0.0, a + (nb - b)) if a < b else nb, nb, c, d]
            if b <= 0.0 and a <= 0.0:
                nuevo[0] = nb if nb <= 0.0 else max(0.0, nb - 0.1)
        elif que == "c":
            nc = max(min(c + dv, 1.0), b + self.MIN_CAJA)
            nuevo = [a, b, nc, min(1.0, d + (nc - c)) if d > c else nc]
            if c >= 1.0 and d >= 1.0:
                nuevo[3] = nc if nc >= 1.0 else min(1.0, nc + 0.1)
        elif que == "a":
            nuevo = [min(max(a + dv, 0.0), b), b, c, d]
        else:
            nuevo = [a, b, c, max(min(d + dv, 1.0), c)]
        self.rango = [round(v, 4) for v in nuevo]
        self.rangeChanged.emit(list(self.rango))
        self.update()

    def mouseReleaseEvent(self, _e):
        if self._drag is not None:
            self._drag = None
            self.rangeFinished.emit(list(self.rango))
            self.update()

    @staticmethod
    def _mover(r, dv):
        a, b, c, d = r
        dv = min(max(dv, -a if a > 0 else -b), (1.0 - d) if d < 1 else 1.0 - c)
        return [max(0.0, a + dv), max(0.0, b + dv),
                min(1.0, c + dv), min(1.0, d + dv)]

    # ---- dibujo ----

    def paintEvent(self, _e):
        pt = QPainter(self)
        pt.setRenderHint(QPainter.Antialiasing)
        r = self._barra()
        a, b, c, d = self.rango

        # fondo: de cerca (oscuro) a lejos (claro), como el mapa
        grad = QLinearGradient(r.left(), 0, r.right(), 0)
        grad.setColorAt(0.0, QColor(40, 40, 46))
        grad.setColorAt(1.0, QColor(120, 120, 130))
        pt.setPen(Qt.NoPen)
        pt.setBrush(grad)
        pt.drawRoundedRect(r, 3, 3)

        # cuanta foto hay a cada distancia
        if self._hist is not None:
            pt.setBrush(QColor(255, 255, 255, 110))
            n = len(self._hist)
            for i, v in enumerate(self._hist):
                if v <= 0:
                    continue
                x0 = r.left() + i * r.width() / n
                hh = v * (r.height() - 4)
                pt.drawRect(QRectF(x0, r.bottom() - 2 - hh,
                                   r.width() / n + 0.5, hh))

        # lo que NO entra, velado; el degradado, velado a medias
        def velo(v0, v1, alfa):
            if v1 > v0:
                pt.setBrush(QColor(0, 0, 0, alfa))
                pt.drawRect(QRectF(self._x(v0), r.top(),
                                   self._x(v1) - self._x(v0), r.height()))
        velo(0.0, a, 170)
        velo(a, b, 85)
        velo(c, d, 85)
        velo(d, 1.0, 170)

        # la caja
        caja = QRectF(self._x(b), r.top() - 1, self._x(c) - self._x(b),
                      r.height() + 2)
        pt.setBrush(Qt.NoBrush)
        pt.setPen(QPen(QColor(235, 235, 235), 1.6))
        pt.drawRoundedRect(caja, 3, 3)
        pt.setBrush(QColor(235, 235, 235))
        pt.setPen(Qt.NoPen)
        pt.drawEllipse(QPointF(caja.center().x(), caja.center().y()), 2.5, 2.5)

        # triangulos del degradado
        for v in (a, d):
            x = self._x(v)
            y = r.bottom() + 2
            tri = QPolygonF([QPointF(x, y), QPointF(x - 6, y + 9),
                             QPointF(x + 6, y + 9)])
            pt.setBrush(QColor(230, 230, 230))
            pt.setPen(QPen(QColor(30, 30, 30), 1))
            pt.drawPolygon(tri)

        # numeros (0 = cerca, 100 = lejos)
        f = pt.font()
        f.setPointSizeF(8.0)
        pt.setFont(f)
        pt.setPen(QColor(190, 190, 190))
        n = lambda v: int(round(v * 100))   # noqa: E731
        pt.drawText(QRectF(0, r.top(), self.LADO - 4, r.height()),
                    Qt.AlignRight | Qt.AlignVCenter, f"{n(a)}/{n(b)}")
        pt.drawText(QRectF(r.right() + 4, r.top(), self.LADO - 4, r.height()),
                    Qt.AlignLeft | Qt.AlignVCenter, f"{n(c)}/{n(d)}")
        f.setPointSizeF(7.5)
        pt.setFont(f)
        pt.setPen(QColor(140, 140, 140))
        pt.drawText(QRectF(r.left(), r.bottom() + 11, 60, 12),
                    Qt.AlignLeft, "cerca")
        pt.drawText(QRectF(r.right() - 60, r.bottom() + 11, 60, 12),
                    Qt.AlignRight, "lejos")
        pt.end()
