"""Ventana «Quitar fondo»: varita magica y punto de partida (color liso o IA).

Clic = quitar la zona de ese color; clic derecho (o Alt+clic) = recuperarla.
Rueda = zoom donde esta el raton; arrastrar con la rueda pulsada = moverse;
doble clic = ver entera. Lo elegido se guarda en la foto y se aplica al
exportar (sale en PNG transparente)."""
import copy

import cv2
import numpy as np
from PySide6.QtCore import Qt, QTimer, QPointF, QRectF
from PySide6.QtGui import QImage, QPixmap, QPainter, QColor
from PySide6.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QGridLayout, QLabel, QComboBox,
    QSlider, QCheckBox, QPushButton, QWidget, QApplication, QGroupBox)

from photoraw import fondo

FONDOS_VISTA = [("Cuadrícula", None), ("Negro", (0, 0, 0)),
                ("Blanco", (255, 255, 255)), ("Gris", (128, 128, 128)),
                ("Verde", (0, 160, 70))]


def _cuadricula(h, w, lado=10):
    y, x = np.indices((h, w))
    c = ((y // lado + x // lado) % 2).astype(bool)
    out = np.empty((h, w, 3), np.uint8)
    out[c] = 205
    out[~c] = 245
    return out


class _Lienzo(QWidget):
    """La foto con zoom y desplazamiento; avisa de los clics en 0..1."""

    def __init__(self, dialogo):
        super().__init__()
        self.dialogo = dialogo
        self.pm = None
        self.escala = None      # None = encajar
        self.centro = QPointF(0.5, 0.5)
        self._arrastre = None
        self.setMinimumSize(700, 560)
        self.setMouseTracking(True)
        self.setCursor(Qt.CrossCursor)

    def set_pixmap(self, pm):
        self.pm = pm
        self.update()

    def _encaje(self):
        if self.pm is None:
            return 1.0
        return min(self.width() / self.pm.width(), self.height() / self.pm.height())

    def _rect(self):
        s = self.escala or self._encaje()
        w, h = self.pm.width() * s, self.pm.height() * s
        if self.escala is None:
            return QRectF((self.width() - w) / 2, (self.height() - h) / 2, w, h)
        x0 = self.width() / 2 - self.centro.x() * w
        y0 = self.height() / 2 - self.centro.y() * h
        return QRectF(x0, y0, w, h)

    def paintEvent(self, _ev):
        p = QPainter(self)
        p.fillRect(self.rect(), QColor(42, 42, 42))
        if self.pm is not None:
            p.setRenderHint(QPainter.SmoothPixmapTransform,
                            (self.escala or self._encaje()) < 2)
            p.drawPixmap(self._rect(), self.pm, QRectF(self.pm.rect()))
        p.end()

    def _uv(self, pos):
        r = self._rect()
        return ((pos.x() - r.x()) / r.width(), (pos.y() - r.y()) / r.height())

    def wheelEvent(self, ev):
        if self.pm is None:
            return
        u, v = self._uv(ev.position())
        s = self.escala or self._encaje()
        s *= 1.25 if ev.angleDelta().y() > 0 else 0.8
        s = max(self._encaje(), min(s, 16.0))
        if s <= self._encaje() * 1.001:
            self.escala = None
        else:
            # que el punto bajo el raton siga bajo el raton
            self.escala = s
            w, h = self.pm.width() * s, self.pm.height() * s
            p = ev.position()
            self.centro = QPointF(u - (p.x() - self.width() / 2) / w,
                                  v - (p.y() - self.height() / 2) / h)
        self.update()

    def mouseDoubleClickEvent(self, _ev):
        self.escala = None
        self.update()

    def mousePressEvent(self, ev):
        if self.pm is None:
            return
        if ev.button() == Qt.MiddleButton:
            self._arrastre = (ev.position(), QPointF(self.centro))
            self.setCursor(Qt.ClosedHandCursor)
            return
        u, v = self._uv(ev.position())
        if not (0 <= u < 1 and 0 <= v < 1):
            return
        recuperar = (ev.button() == Qt.RightButton
                     or ev.modifiers() & Qt.AltModifier)
        if ev.button() in (Qt.LeftButton, Qt.RightButton):
            self.dialogo.clic(u, v, "recuperar" if recuperar else "quitar")

    def mouseMoveEvent(self, ev):
        if self._arrastre and self.escala:
            p0, c0 = self._arrastre
            d = ev.position() - p0
            w, h = self.pm.width() * self.escala, self.pm.height() * self.escala
            self.centro = QPointF(c0.x() - d.x() / w, c0.y() - d.y() / h)
            self.update()

    def mouseReleaseEvent(self, ev):
        if ev.button() == Qt.MiddleButton:
            self._arrastre = None
            self.setCursor(Qt.CrossCursor)


class QuitarFondoDialog(QDialog):
    def __init__(self, parent, rgb, cfg=None, alfa_origen=None):
        super().__init__(parent)
        self.setWindowTitle("Quitar fondo")
        self.setWindowFlag(Qt.WindowMaximizeButtonHint, True)
        self.rgb = self._reducir(rgb)
        h, w = self.rgb.shape[:2]
        self.alfa_origen = (None if alfa_origen is None else
                            cv2.resize(alfa_origen, (w, h), interpolation=cv2.INTER_AREA))
        self.cfg = copy.deepcopy(cfg) if cfg else {
            "base": "nada", "color": None, "tolerancia": 30, "suavidad": 30,
            "huecos": False, "recortar": True, "ops": []}
        self.cfg.setdefault("ops", [])
        self.quitar_todo = False
        self._alfa_ia = None
        self._deshacer = []

        izq = QVBoxLayout()
        ayuda = QLabel(
            "<b>Varita mágica</b><br>"
            "Clic: quita esa zona de color.<br>"
            "Clic derecho (o Alt+clic): la recupera.<br>"
            "Rueda: zoom · rueda pulsada y arrastrar: moverse · doble clic: ver entera.")
        ayuda.setWordWrap(True)
        izq.addWidget(ayuda)

        g = QGridLayout()
        g.addWidget(QLabel("Tolerancia:"), 0, 0)
        self.tol = QSlider(Qt.Horizontal)
        self.tol.setRange(0, 100)
        self.tol.setValue(int(self.cfg.get("tolerancia", 30)))
        self.tol.setToolTip("Cuánto puede parecerse un color al que tocas y entrar igual.\n"
                            "Afecta a los clics que hagas desde ahora y al color del borde.")
        self.lbl_tol = QLabel()
        g.addWidget(self.tol, 0, 1)
        g.addWidget(self.lbl_tol, 0, 2)
        self.contiguo = QCheckBox("Solo la zona tocada (unida)")
        self.contiguo.setChecked(True)
        self.contiguo.setToolTip("Apagado: quita ese color en toda la imagen\n"
                                 "(útil para los huecos de letras: «o», «a», «e»).")
        g.addWidget(self.contiguo, 1, 0, 1, 3)
        izq.addLayout(g)

        fila = QHBoxLayout()
        b = QPushButton("Deshacer")
        b.setShortcut("Ctrl+Z")
        b.clicked.connect(self.deshacer)
        fila.addWidget(b)
        b = QPushButton("Empezar de nuevo")
        b.clicked.connect(self.reiniciar)
        fila.addWidget(b)
        izq.addLayout(fila)

        caja = QGroupBox("Punto de partida")
        gb = QGridLayout(caja)
        self.base = QComboBox()
        self.base.addItem("Nada (solo varita)", "nada")
        self.base.addItem("Fondo liso del borde (logotipos)", "color")
        self.base.addItem("Sujeto con IA (fotos)", "ia")
        self.base.setCurrentIndex(max(0, self.base.findData(self.cfg.get("base", "nada"))))
        gb.addWidget(self.base, 0, 0, 1, 3)
        gb.addWidget(QLabel("Borde suave:"), 1, 0)
        self.suav = QSlider(Qt.Horizontal)
        self.suav.setRange(0, 100)
        self.suav.setValue(int(self.cfg.get("suavidad", 30)))
        gb.addWidget(self.suav, 1, 1, 1, 2)
        self.huecos = QCheckBox("Borrar también dentro (huecos)")
        self.huecos.setChecked(bool(self.cfg.get("huecos", False)))
        gb.addWidget(self.huecos, 2, 0, 1, 3)
        izq.addWidget(caja)

        self.recortar = QCheckBox("Al exportar, recortar el espacio vacío")
        self.recortar.setChecked(bool(self.cfg.get("recortar", True)))
        izq.addWidget(self.recortar)

        fila = QHBoxLayout()
        fila.addWidget(QLabel("Ver sobre:"))
        self.fondo_vista = QComboBox()
        self.fondo_vista.addItems([n for n, _ in FONDOS_VISTA])
        fila.addWidget(self.fondo_vista)
        izq.addLayout(fila)
        self.estado = QLabel()
        self.estado.setWordWrap(True)
        izq.addWidget(self.estado)
        izq.addStretch()

        fila = QHBoxLayout()
        b = QPushButton("No quitar fondo")
        b.setToolTip("Borra lo hecho aquí: la foto se exporta normal")
        b.clicked.connect(self._sin_fondo)
        fila.addWidget(b)
        fila.addStretch()
        b = QPushButton("Cancelar")
        b.clicked.connect(self.reject)
        fila.addWidget(b)
        b = QPushButton("Guardar")
        b.setDefault(True)
        b.clicked.connect(self._guardar)
        fila.addWidget(b)
        izq.addLayout(fila)

        panel = QWidget()
        panel.setLayout(izq)
        panel.setFixedWidth(330)
        self.lienzo = _Lienzo(self)
        cuerpo = QHBoxLayout(self)
        cuerpo.addWidget(panel)
        cuerpo.addWidget(self.lienzo, 1)

        self.timer = QTimer(self, singleShot=True, interval=40)
        self.timer.timeout.connect(self._pintar)
        for s in (self.base.currentIndexChanged, self.suav.valueChanged,
                  self.huecos.toggled, self.fondo_vista.currentIndexChanged,
                  self.tol.valueChanged):
            s.connect(self._cambio)
        self._cambio()

    @staticmethod
    def _reducir(arr, lado=1400):
        h, w = arr.shape[:2]
        f = lado / max(h, w)
        if f < 1:
            arr = cv2.resize(arr, (int(w * f), int(h * f)), interpolation=cv2.INTER_AREA)
        return np.ascontiguousarray(arr[..., :3])

    # ---------- acciones
    def clic(self, u, v, modo):
        self._deshacer.append(copy.deepcopy(self.cfg["ops"]))
        self.cfg["ops"].append({"x": round(u, 5), "y": round(v, 5), "modo": modo,
                                "tol": self.tol.value(),
                                "contiguo": self.contiguo.isChecked()})
        self._pintar()

    def deshacer(self):
        if self._deshacer:
            self.cfg["ops"] = self._deshacer.pop()
            self._pintar()

    def reiniciar(self):
        self._deshacer.append(copy.deepcopy(self.cfg["ops"]))
        self.cfg["ops"] = []
        self.base.setCurrentIndex(0)
        self._pintar()

    def _sin_fondo(self):
        self.quitar_todo = True
        self.accept()

    def _guardar(self):
        self._leer()
        self.accept()

    def resultado(self):
        """La configuracion para guardar en la foto, o None (sin fondo)."""
        if self.quitar_todo or not fondo.activo(self.cfg):
            return None
        return self.cfg

    # ---------- vista
    def _leer(self):
        self.cfg["base"] = self.base.currentData()
        self.cfg["tolerancia"] = self.tol.value()
        self.cfg["suavidad"] = self.suav.value()
        self.cfg["huecos"] = self.huecos.isChecked()
        self.cfg["recortar"] = self.recortar.isChecked()

    def _cambio(self, *_):
        self.lbl_tol.setText(str(self.tol.value()))
        es_color = self.base.currentData() == "color"
        self.suav.setEnabled(es_color)
        self.huecos.setEnabled(es_color)
        self.timer.start()

    def _pintar(self):
        self._leer()
        cfg = dict(self.cfg, recortar=False)
        if fondo.necesita_ia(cfg) and self._alfa_ia is None:
            QApplication.setOverrideCursor(Qt.WaitCursor)
            try:
                self._alfa_ia = fondo.alfa_por_ia(self.rgb)
            except Exception as exc:
                self.estado.setText(f"La IA de sujeto no está disponible: {exc}")
                self.base.setCurrentIndex(0)
                return
            finally:
                QApplication.restoreOverrideCursor()
        rgba = fondo.aplicar_edicion(self.rgb, cfg, self._alfa_ia, self.alfa_origen)
        h, w = rgba.shape[:2]
        tras = FONDOS_VISTA[self.fondo_vista.currentIndex()][1]
        base = _cuadricula(h, w) if tras is None else np.full((h, w, 3), tras, np.uint8)
        a = rgba[..., 3:4].astype(np.float32) / 255.0
        comp = np.ascontiguousarray((rgba[..., :3] * a + base * (1 - a) + 0.5).astype(np.uint8))
        q = QImage(comp.data, w, h, 3 * w, QImage.Format_RGB888).copy()
        self.lienzo.set_pixmap(QPixmap.fromImage(q))
        n = len(self.cfg["ops"])
        transp = float((rgba[..., 3] < 128).mean()) * 100
        self.estado.setText(f"{n} clic{'s' if n != 1 else ''} de varita · "
                            f"{transp:.0f} % transparente")
