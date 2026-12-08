"""Widget interactivo de curva de puntos, estilo Lightroom."""
import numpy as np
from PySide6.QtCore import Qt, Signal, QPointF, QRectF
from PySide6.QtGui import QPainter, QPen, QColor, QBrush, QPainterPath, QPolygonF
from PySide6.QtWidgets import QWidget

from photoraw.engine import pchip_lut

MARGIN = 10
HIT_RADIUS = 12


class CurveWidget(QWidget):
    curveChanged = Signal(list)

    def __init__(self):
        super().__init__()
        self.setMinimumHeight(230)
        self.setCursor(Qt.CrossCursor)
        self.points = [[0.0, 0.0], [1.0, 1.0]]
        self.color = QColor("#e8e8e8")
        self.drag_index = None
        self.selected = None      # punto elegido: se mueve con las flechas
        self.setFocusPolicy(Qt.StrongFocus)
        self.hist = None          # histograma (256) del canal que se edita
        self.parametric = None    # curva de los deslizadores, o None
        self.setToolTip("Clic en la curva: añade un punto y arrástralo\n"
                        "Doble clic o clic derecho en un punto: lo quita\n"
                        "Flechas: mueven el punto elegido de a un nivel "
                        "(con Mayús, de a diez)\n"
                        "Supr: quita el punto elegido")

    def set_curve(self, points, color=None):
        self.points = [list(p) for p in points]
        if color is not None:
            self.color = QColor(color)
        self.drag_index = None
        if self.selected is not None and self.selected >= len(self.points):
            self.selected = None
        self.update()

    def clear_selection(self):
        self.selected = None
        self.update()

    def add_point_at(self, x):
        """Pone (o elige, si ya hay uno al lado) un punto en la entrada `x`,
        sobre la curva: no cambia la foto hasta que lo muevas. Lo deja
        elegido para subirlo o bajarlo con las flechas o arrastrando."""
        x = min(max(float(x), 0.0), 1.0)
        cerca = [i for i, p in enumerate(self.points) if abs(p[0] - x) < 0.03]
        if cerca:
            self.selected = min(cerca, key=lambda i: abs(self.points[i][0] - x))
        else:
            nuevo = [x, self._curve_y(x)]
            self.points.append(nuevo)
            self.points.sort(key=lambda p: p[0])
            self.selected = next(i for i, p in enumerate(self.points) if p is nuevo)
            self.curveChanged.emit([list(p) for p in self.points])
        self.setFocus()
        self.update()

    def set_histogram(self, hist):
        """Histograma de luminancia de la foto, de fondo como en Lightroom:
        para ver en que parte de la curva caen los tonos que quieres mover."""
        self.hist = None if hist is None else np.asarray(hist, float)
        self.update()

    def set_parametric(self, lut):
        """Curva que forman los deslizadores de abajo (Iluminaciones, Claros,
        Oscuros, Sombras). Antes no se dibujaba: movias un deslizador y la
        linea seguia recta."""
        self.parametric = None if lut is None else np.asarray(lut, float)
        self.update()

    def _curve_y(self, x):
        return float(np.interp(x, np.linspace(0.0, 1.0, 256),
                               pchip_lut(self.points, n=256)))

    # ---- conversion de coordenadas ----

    def _rect(self):
        w = self.width() - 2 * MARGIN
        h = self.height() - 2 * MARGIN
        return MARGIN, MARGIN, max(w, 1), max(h, 1)

    def _to_widget(self, x, y):
        ox, oy, w, h = self._rect()
        return QPointF(ox + x * w, oy + (1.0 - y) * h)

    def _from_widget(self, pos):
        ox, oy, w, h = self._rect()
        x = (pos.x() - ox) / w
        y = 1.0 - (pos.y() - oy) / h
        return min(max(x, 0.0), 1.0), min(max(y, 0.0), 1.0)

    def _hit_test(self, pos):
        for i, (px, py) in enumerate(self.points):
            wp = self._to_widget(px, py)
            if (wp - pos).manhattanLength() <= HIT_RADIUS:
                return i
        return None

    # ---- dibujo ----

    def paintEvent(self, _event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        ox, oy, w, h = self._rect()

        p.fillRect(self.rect(), QColor("#1b1b1b"))
        if self.hist is not None and self.hist.max() > 0:
            # misma escala que el histograma grande: los picos se cortan
            tope = max(float(np.percentile(self.hist, 99.0)) * 1.2,
                       float(self.hist.max()) * 0.15, 1.0)
            p.setPen(Qt.NoPen)
            p.setBrush(QColor(255, 255, 255, 28))
            for i in range(256):
                alto = min(self.hist[i] / tope, 1.0) * h
                if alto >= 1:
                    x0 = ox + w * i / 256
                    p.drawRect(QRectF(x0, oy + h - alto, w / 256 + 0.6, alto))
        grid_pen = QPen(QColor("#333333"))
        p.setPen(grid_pen)
        for i in range(5):
            gx = ox + w * i / 4
            gy = oy + h * i / 4
            p.drawLine(int(gx), oy, int(gx), oy + h)
            p.drawLine(ox, int(gy), ox + w, int(gy))
        p.setPen(QPen(QColor("#444444"), 1, Qt.DashLine))
        p.drawLine(self._to_widget(0, 0), self._to_widget(1, 1))

        xs = np.linspace(0.0, 1.0, 128)
        if self.parametric is not None:
            # la de los deslizadores, discreta, detras de la de puntos
            par = np.interp(xs, np.linspace(0.0, 1.0, len(self.parametric)),
                            self.parametric)
            p.setPen(QPen(QColor(232, 232, 232, 110), 1.5))
            prev = self._to_widget(xs[0], par[0])
            for x, y in zip(xs[1:], par[1:]):
                cur = self._to_widget(x, y)
                p.drawLine(prev, cur)
                prev = cur

        lut = pchip_lut(self.points, n=128)
        p.setPen(QPen(self.color, 2))
        prev = self._to_widget(xs[0], lut[0])
        for x, y in zip(xs[1:], lut[1:]):
            cur = self._to_widget(x, y)
            p.drawLine(prev, cur)
            prev = cur

        p.setBrush(QBrush(QColor("#f0f0f0")))
        p.setPen(QPen(QColor("#1b1b1b"), 1))
        for i, (px, py) in enumerate(self.points):
            if i != self.selected:
                p.drawEllipse(self._to_widget(px, py), 5, 5)
        if self.selected is not None and self.selected < len(self.points):
            px, py = self.points[self.selected]
            centro = self._to_widget(px, py)
            # guias hasta los ejes: de que tono sale y a cual va
            p.setPen(QPen(QColor(255, 255, 255, 70), 1, Qt.DotLine))
            p.drawLine(centro, self._to_widget(px, 0.0))
            p.drawLine(centro, self._to_widget(0.0, py))
            p.setBrush(QBrush(self.color))
            p.setPen(QPen(QColor("#ffffff"), 2))
            p.drawEllipse(centro, 6, 6)
            # los numeros, como en Lightroom: entrada -> salida (0..255)
            txt = f"Entrada {round(px * 255)}  →  Salida {round(py * 255)}"
            p.setPen(QColor("#d8d8d8"))
            p.drawText(QRectF(ox + 6, oy + 4, w - 12, h - 8),
                       Qt.AlignTop | Qt.AlignLeft, txt)

    # ---- interaccion ----

    def mousePressEvent(self, event):
        idx = self._hit_test(event.position())
        if event.button() == Qt.RightButton:
            if idx is not None and len(self.points) > 2:
                self.points.pop(idx)
                self.selected = None
                self.update()
                self.curveChanged.emit([list(p) for p in self.points])
            return
        if event.button() != Qt.LeftButton:
            return
        if idx is None:
            # el punto nuevo nace SOBRE la curva (en su x): antes nacia donde
            # hacias clic y la curva pegaba un salto hasta el. Luego se arrastra
            x, _y = self._from_widget(event.position())
            if any(abs(px - x) < 0.03 for px, _ in self.points):
                return
            y = self._curve_y(x)
            self.points.append([x, y])
            self.points.sort(key=lambda p: p[0])
            idx = next(i for i, p in enumerate(self.points) if p == [x, y])
        self.drag_index = idx
        self.selected = idx
        self.setFocus()
        self.update()

    def keyPressEvent(self, event):
        """Ajuste fino del punto elegido: un nivel (de 255) por pulsacion."""
        i = self.selected
        if i is None or i >= len(self.points):
            return super().keyPressEvent(event)
        paso = (10 if event.modifiers() & Qt.ShiftModifier else 1) / 255.0
        dx = {Qt.Key_Left: -paso, Qt.Key_Right: paso}.get(event.key(), 0.0)
        dy = {Qt.Key_Down: -paso, Qt.Key_Up: paso}.get(event.key(), 0.0)
        if event.key() in (Qt.Key_Delete, Qt.Key_Backspace):
            if not 0 < i < len(self.points) - 1:
                return
            self.points.pop(i)
            self.selected = None
        elif dx or dy:
            lo = self.points[i - 1][0] + 0.02 if i > 0 else 0.0
            hi = self.points[i + 1][0] - 0.02 if i < len(self.points) - 1 else 1.0
            self.points[i][0] = min(max(self.points[i][0] + dx, lo), hi)
            self.points[i][1] = min(max(self.points[i][1] + dy, 0.0), 1.0)
        else:
            return super().keyPressEvent(event)
        self.update()
        self.curveChanged.emit([list(p) for p in self.points])

    def mouseDoubleClickEvent(self, event):
        """Doble clic en un punto intermedio: fuera (como en Lightroom)."""
        idx = self._hit_test(event.position())
        if idx is not None and 0 < idx < len(self.points) - 1:
            self.points.pop(idx)
            self.drag_index = None
            self.selected = None
            self.update()
            self.curveChanged.emit([list(p) for p in self.points])

    def mouseMoveEvent(self, event):
        if self.drag_index is None:
            return
        x, y = self._from_widget(event.position())
        i = self.drag_index
        lo = self.points[i - 1][0] + 0.02 if i > 0 else 0.0
        hi = self.points[i + 1][0] - 0.02 if i < len(self.points) - 1 else 1.0
        self.points[i][0] = min(max(x, lo), hi)
        self.points[i][1] = y
        self.update()
        self.curveChanged.emit([list(p) for p in self.points])

    def mouseReleaseEvent(self, _event):
        if self.drag_index is not None:
            self.drag_index = None
            self.curveChanged.emit([list(p) for p in self.points])


# Zonas del histograma que se pueden arrastrar, como en Lightroom: cada trozo
# del eje de tonos mueve el deslizador que trabaja sobre esos tonos
HIST_ZONES = (
    ("blacks",     "Negros",     0.00, 0.13),
    ("shadows",    "Sombras",    0.13, 0.35),
    ("exposure",   "Exposición", 0.35, 0.65),
    ("highlights", "Luces",      0.65, 0.87),
    ("whites",     "Blancos",    0.87, 1.00),
)


class HistogramWidget(QWidget):
    """Widget de histograma RGB + luminancia, estilo Lightroom.

    Los tres canales se dibujan como curvas suaves que se SUMAN donde se
    pisan, como en Lightroom: rojo + verde se ve amarillo, los tres juntos
    blanco. Asi se lee de un vistazo que canal manda en cada tono.

    Los triangulos de las esquinas avisan del recorte: se encienden (del
    color del canal) si hay negros sin detalle o luces quemadas. Con un
    clic se marcan en la foto: azul lo que se pierde en negro, rojo lo
    quemado. Señal `clipToggled(lado, activo)`.

    Ademas de mirar, se puede tocar: al pasar el raton se ilumina la zona
    (Negros, Sombras, Exposicion, Luces, Blancos) y arrastrando a izquierda
    o derecha se mueve ese deslizador. Doble clic la devuelve a cero."""

    MARGIN = 4
    TRI = 11          # lado de los triangulos de recorte
    CLIP_MIN = 0.0005  # fraccion de pixeles para encender el aviso

    clipToggled = Signal(str, bool)

    def __init__(self):
        super().__init__()
        self.setMinimumHeight(90)
        self.setMaximumHeight(120)
        self.setMouseTracking(True)
        self._clip = {"low": (0.0, 0.0, 0.0), "high": (0.0, 0.0, 0.0)}
        self.clip_on = {"low": False, "high": False}
        self._marker = None       # valores (r, g, b) 0..1 del pixel mirado
        self._hist_r = None
        self._hist_g = None
        self._hist_b = None
        self._hist_lum = None
        self._sliders = {}        # clave -> (QSlider, etiqueta de valor)
        self._hover = None        # indice de zona bajo el raton
        self._drag = None         # (indice, x inicial, valor inicial)

    def bind_sliders(self, sliders, labels):
        """Los deslizadores de Ajustes que mueve cada zona. Se mueven los de
        verdad (setValue), asi el guardado y el revelado van por el mismo
        camino que si los tocaras a mano."""
        self._sliders = {k: (sliders[k], labels.get(k))
                         for k, *_ in HIST_ZONES if k in sliders}

    # ---- interaccion ----

    def _tri_at(self, pos):
        """"low" / "high" si el punto cae en un triangulo de recorte."""
        t = self.TRI + 6
        if pos.y() > t:
            return None
        if pos.x() < t:
            return "low"
        if pos.x() > self.width() - t:
            return "high"
        return None

    def set_clip(self, lado, activo):
        if self.clip_on[lado] != activo:
            self.clip_on[lado] = activo
            self.update()
            self.clipToggled.emit(lado, activo)

    def set_marker(self, rgb):
        """Marca en el histograma los valores del pixel bajo el raton."""
        self._marker = None if rgb is None else tuple(float(v) for v in rgb)
        self.update()

    def _zone_at(self, x):
        w = self.width() - 2 * self.MARGIN
        t = (x - self.MARGIN) / max(w, 1)
        for i, (_k, _n, a, b) in enumerate(HIST_ZONES):
            if t < b or i == len(HIST_ZONES) - 1:
                return i
        return None

    def mousePressEvent(self, event):
        if event.button() != Qt.LeftButton:
            return
        lado = self._tri_at(event.position())
        if lado is not None:
            self.set_clip(lado, not self.clip_on[lado])
            return
        i = self._zone_at(event.position().x())
        entry = self._sliders.get(HIST_ZONES[i][0])
        if entry is None:
            return
        self._drag = (i, event.position().x(), entry[0].value())
        self.setCursor(Qt.SizeHorCursor)
        self.update()

    def mouseMoveEvent(self, event):
        x = event.position().x()
        if self._drag is None:
            if self._tri_at(event.position()) is not None:
                if self._hover is not None:
                    self._hover = None
                    self.update()
                self.setCursor(Qt.PointingHandCursor)
                return
            i = self._zone_at(x)
            if i != self._hover:
                self._hover = i
                self.setCursor(Qt.SizeHorCursor if i is not None
                               else Qt.ArrowCursor)
                self.update()
            return
        i, x0, v0 = self._drag
        slider = self._sliders[HIST_ZONES[i][0]][0]
        # recorrer el ancho entero del histograma = medio recorrido del
        # deslizador: rapido para lo grueso y aun fino pixel a pixel
        span = slider.maximum() - slider.minimum()
        w = max(self.width() - 2 * self.MARGIN, 1)
        nuevo = int(round(v0 + (x - x0) / w * span * 0.5))
        slider.setValue(min(max(nuevo, slider.minimum()), slider.maximum()))
        self.update()

    def mouseReleaseEvent(self, _event):
        if self._drag is not None:
            self._drag = None
            self.update()

    def mouseDoubleClickEvent(self, event):
        """Doble clic en una zona: su ajuste vuelve a cero."""
        if self._tri_at(event.position()) is not None:
            return
        i = self._zone_at(event.position().x())
        entry = self._sliders.get(HIST_ZONES[i][0])
        if entry is not None:
            slider = entry[0]
            slider.setValue(getattr(slider, "default_value", 0))
        self._drag = None
        self.update()

    def leaveEvent(self, _event):
        if self._drag is None:
            self._hover = None
            self.update()

    def set_image(self, img):
        """Calcula el histograma de la foto revelada: uint8 (lo que devuelve
        el motor) o float 0..1.

        Antes daba por hecho float 0..1 y le llega uint8: multiplicar un
        uint8 por 255 da la vuelta (10 -> 246, 200 -> 56), asi que el
        histograma salia AL REVES, las sombras a la derecha."""
        if img is None or img.size == 0:
            self._hist_r = self._hist_g = self._hist_b = self._hist_lum = None
            self.update()
            return

        flat = img.reshape(-1, 3)
        if flat.dtype != np.uint8:
            flat = (np.clip(flat, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
        cuenta = lambda v: np.bincount(v, minlength=256)[:256]
        self._hist_r = cuenta(flat[:, 0])
        self._hist_g = cuenta(flat[:, 1])
        self._hist_b = cuenta(flat[:, 2])
        lum = flat @ np.array([0.2126, 0.7152, 0.0722], np.float32)
        self._hist_lum = cuenta(np.clip(lum + 0.5, 0, 255).astype(np.uint8))
        n = max(flat.shape[0], 1)
        hs = (self._hist_r, self._hist_g, self._hist_b)
        self._clip = {"low": tuple(float(h[0]) / n for h in hs),
                      "high": tuple(float(h[255]) / n for h in hs)}
        self.update()

    @property
    def lum_hist(self):
        return self._hist_lum

    def channel_hist(self, canal):
        """Histograma de un canal: "r", "g", "b" o la luminancia."""
        return {"r": self._hist_r, "g": self._hist_g,
                "b": self._hist_b}.get(canal, self._hist_lum)
    
    def paintEvent(self, _event):
        pt = QPainter(self)
        pt.setRenderHint(QPainter.Antialiasing)
        
        w = self.width()
        h = self.height()
        margin = 4
        
        # Fondo oscuro siempre visible
        pt.fillRect(0, 0, w, h, QColor(30, 30, 30))
        
        if self._hist_r is None:
            pt.setPen(QPen(QColor(80, 80, 80)))
            pt.setBrush(Qt.NoBrush)
            pt.drawRect(0, 0, w - 1, h - 1)
            pt.end()
            return
        
        # Escala: el pico mas alto aplastaba todo lo demas (un cielo liso o
        # un fondo negro son una sola barra altisima). Se escala a un pico
        # "tipico" y lo que lo pase se corta arriba, como en Lightroom
        todos = np.concatenate([self._hist_r, self._hist_g, self._hist_b])
        max_val = max(float(np.percentile(todos, 99.0)) * 1.2,
                      float(todos.max()) * 0.15, 1.0)
        if todos.max() == 0:
            pt.end()
            return
        
        iw = w - 2 * margin
        ih = h - 2 * margin

        def curva(hist):
            """Contorno suave del histograma (un pelin difuminado: las
            barras de 1 nivel hacen dientes que no dicen nada)."""
            v = np.minimum(hist / max_val, 1.0).astype(np.float64)
            v = np.convolve(np.pad(v, 2, mode="edge"),
                            [0.1, 0.2, 0.4, 0.2, 0.1], mode="valid")
            poly = QPolygonF()
            poly.append(QPointF(margin, h - margin))
            for i in range(256):
                poly.append(QPointF(margin + (i + 0.5) * iw / 256.0,
                                    h - margin - v[i] * ih))
            poly.append(QPointF(w - margin, h - margin))
            path = QPainterPath()
            path.addPolygon(poly)
            path.closeSubpath()
            return path

        pt.setPen(Qt.NoPen)
        # luminancia de fondo, gris
        pt.setBrush(QColor(150, 150, 150, 70))
        pt.drawPath(curva(self._hist_lum))
        # canales SUMADOS: donde se pisan sale amarillo, cian, magenta,
        # y gris claro donde coinciden los tres
        pt.setCompositionMode(QPainter.CompositionMode_Plus)
        for hist, col in ((self._hist_r, QColor(150, 40, 40)),
                          (self._hist_g, QColor(40, 135, 50)),
                          (self._hist_b, QColor(45, 70, 160))):
            pt.setBrush(col)
            pt.drawPath(curva(hist))
        pt.setCompositionMode(QPainter.CompositionMode_SourceOver)

        # el pixel bajo el raton: una rayita por canal
        if self._marker is not None:
            for v, col in zip(self._marker, (QColor(255, 110, 110),
                                             QColor(120, 230, 120),
                                             QColor(120, 160, 255))):
                x = margin + v * iw
                pt.setPen(QPen(col, 1.2))
                pt.drawLine(QPointF(x, margin), QPointF(x, h - margin))

        self._paint_clip(pt, w)

        self._paint_zone(pt, w, h)

        # Borde sutil
        pt.setPen(QPen(QColor(60, 60, 60)))
        pt.setBrush(Qt.NoBrush)
        pt.drawRect(0, 0, w - 1, h - 1)

        pt.end()

    def _paint_clip(self, pt, w):
        """Triangulos de recorte: apagados si no se pierde nada; del
        color de los canales recortados si si. Con borde blanco si estan
        marcando la foto."""
        t = self.TRI
        m = self.MARGIN
        for lado, (x0, dx) in (("low", (m, 1)), ("high", (w - m, -1))):
            fr = self._clip[lado]
            on = [f > self.CLIP_MIN for f in fr]
            if any(on):
                col = QColor(*(235 if o else 60 for o in on))
            else:
                col = QColor(70, 70, 70)
            tri = QPolygonF([QPointF(x0, m), QPointF(x0 + dx * t, m),
                             QPointF(x0, m + t)])
            pt.setBrush(col)
            pt.setPen(QPen(QColor(255, 255, 255), 1.3) if self.clip_on[lado]
                      else QPen(QColor(20, 20, 20), 1))
            pt.drawPolygon(tri)

    def _paint_zone(self, pt, w, h):
        """Zona bajo el raton (o la que arrastras): velo claro + su nombre y
        valor abajo a la izquierda, como en Lightroom."""
        i = self._drag[0] if self._drag is not None else self._hover
        if i is None:
            return
        key, name, a, b = HIST_ZONES[i]
        m = self.MARGIN
        iw = w - 2 * m
        x0 = m + a * iw
        pt.setPen(Qt.NoPen)
        pt.setBrush(QColor(255, 255, 255, 34 if self._drag else 22))
        pt.drawRect(QRectF(x0, m, (b - a) * iw, h - 2 * m))

        entry = self._sliders.get(key)
        texto = name
        if entry is not None and entry[1] is not None:
            val = entry[1].text()
            if val and not val.startswith("-") and val not in ("0",):
                val = "+" + val
            texto = f"{name}  {val}"
        f = pt.font()
        f.setPointSizeF(8.5)
        f.setBold(True)
        pt.setFont(f)
        fm = pt.fontMetrics()
        tw = fm.horizontalAdvance(texto) + 10
        th = fm.height() + 4
        caja = QRectF(m + 3, h - m - th - 3, tw, th)
        pt.setBrush(QColor(0, 0, 0, 150))
        pt.drawRoundedRect(caja, 3, 3)
        pt.setPen(QColor(235, 235, 235))
        pt.drawText(caja, Qt.AlignCenter, texto)
