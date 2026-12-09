"""Ventana de Exportar: formato (JPG/PNG), calidad, tamano y quitar fondo,
con una vista previa sobre cuadricula para ver lo que queda transparente."""
import numpy as np
from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QImage, QPixmap, QPainter, QColor
from PySide6.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QGridLayout, QLabel, QComboBox,
    QSlider, QCheckBox, QPushButton, QGroupBox, QDialogButtonBox, QLineEdit,
    QFileDialog, QApplication)

from photoraw import ajustes, fondo

TAMANOS = [("Tamaño original", 1), ("2× — superresolución IA", 2),
           ("4× — superresolución IA", 4)]
FONDOS_VISTA = [("Cuadrícula", None), ("Negro", (0, 0, 0)),
                ("Blanco", (255, 255, 255)), ("Gris", (128, 128, 128))]


def _cuadricula(h, w, lado=12):
    y, x = np.indices((h, w))
    c = ((y // lado + x // lado) % 2).astype(np.uint8)
    return np.where(c[..., None] > 0, 205, 245).astype(np.uint8).repeat(3, 2)


class _Vista(QLabel):
    """La vista previa; un clic elige el color del fondo (cuentagotas)."""

    def __init__(self, dialogo):
        super().__init__()
        self.dialogo = dialogo
        self.setAlignment(Qt.AlignCenter)
        self.setMinimumSize(560, 420)
        self.setStyleSheet("background: #2a2a2a;")
        self.rect_img = None

    def mousePressEvent(self, ev):
        if self.rect_img is None or ev.button() != Qt.LeftButton:
            return
        x0, y0, w, h = self.rect_img
        p = ev.position()
        u, v = (p.x() - x0) / w, (p.y() - y0) / h
        if 0 <= u < 1 and 0 <= v < 1:
            self.dialogo.elegir_color(u, v)


class ExportDialog(QDialog):
    def __init__(self, parent, muestra, n_fotos, carpeta):
        """muestra: la foto actual revelada (uint8 RGB) o None."""
        super().__init__(parent)
        self.setWindowTitle(f"Exportar {n_fotos} foto" + ("s" if n_fotos != 1 else ""))
        cfg = ajustes.get("exportar") or {}
        self.muestra = self._reducir(muestra) if muestra is not None else None
        self._alfa_ia = None

        izq = QVBoxLayout()
        g = QGridLayout()
        g.addWidget(QLabel("Carpeta:"), 0, 0)
        self.carpeta = QLineEdit(carpeta or cfg.get("carpeta", ""))
        btn = QPushButton("Elegir…")
        btn.clicked.connect(self._elegir_carpeta)
        fila = QHBoxLayout()
        fila.addWidget(self.carpeta)
        fila.addWidget(btn)
        g.addLayout(fila, 0, 1)

        g.addWidget(QLabel("Formato:"), 1, 0)
        self.formato = QComboBox()
        self.formato.addItems(["JPG", "PNG"])
        self.formato.setCurrentText(cfg.get("formato", "JPG"))
        g.addWidget(self.formato, 1, 1)

        self.lbl_calidad = QLabel()
        self.lbl_calidad_t = QLabel("Calidad JPG:")
        g.addWidget(self.lbl_calidad_t, 2, 0)
        fila = QHBoxLayout()
        self.calidad = QSlider(Qt.Horizontal)
        self.calidad.setRange(60, 100)
        self.calidad.setValue(int(cfg.get("calidad", 92)))
        fila.addWidget(self.calidad)
        fila.addWidget(self.lbl_calidad)
        g.addLayout(fila, 2, 1)

        g.addWidget(QLabel("Tamaño:"), 3, 0)
        self.tamano = QComboBox()
        self.tamano.addItems([t for t, _ in TAMANOS])
        g.addWidget(self.tamano, 3, 1)
        izq.addLayout(g)

        # ---- quitar fondo
        self.caja = QGroupBox("Quitar fondo (sale en PNG transparente)")
        self.caja.setCheckable(True)
        self.caja.setChecked(bool(cfg.get("quitar_fondo", False)))
        gf = QGridLayout(self.caja)
        gf.addWidget(QLabel("Cómo:"), 0, 0)
        self.metodo = QComboBox()
        self.metodo.addItem("Fondo liso de un color (logotipos)", "color")
        self.metodo.addItem("Sujeto con IA (fotos con fondo variado)", "ia")
        self.metodo.setCurrentIndex(1 if cfg.get("metodo") == "ia" else 0)
        gf.addWidget(self.metodo, 0, 1)

        self.lbl_color = QLabel()
        self.lbl_color.setFixedSize(46, 20)
        self.btn_auto = QPushButton("Automático")
        self.btn_auto.setToolTip("Toma el color que más se repite en el borde")
        self.btn_auto.clicked.connect(self._color_auto)
        fila = QHBoxLayout()
        fila.addWidget(self.lbl_color)
        fila.addWidget(self.btn_auto)
        self.lbl_clic = QLabel("o haz clic en el fondo de la vista")
        fila.addWidget(self.lbl_clic)
        fila.addStretch()
        self.lbl_color_t = QLabel("Color del fondo:")
        gf.addWidget(self.lbl_color_t, 1, 0)
        gf.addLayout(fila, 1, 1)
        self.color = None          # None = automatico
        self._solo_color = []

        self.tol, self.lbl_tol = self._slider(gf, 2, "Tolerancia:", cfg.get("tolerancia", 30),
                                              "Cuánto puede parecerse un color al fondo y borrarse igual.\n"
                                              "Súbela si quedan restos de fondo; bájala si se come el logo.")
        self.suav, self.lbl_suav = self._slider(gf, 3, "Borde suave:", cfg.get("suavidad", 30),
                                                "Ancho del paso de transparente a opaco en el borde.")
        self.huecos = QCheckBox("Borrar también dentro (huecos de letras como la «o»)")
        self.huecos.setChecked(bool(cfg.get("huecos", False)))
        self.huecos.setToolTip("Apágalo si el logo tiene partes del mismo color que el fondo\n"
                               "que deben quedarse (por ejemplo una cara blanca dentro).")
        gf.addWidget(self.huecos, 4, 0, 1, 2)
        self.recortar = QCheckBox("Recortar el espacio vacío de alrededor")
        self.recortar.setChecked(bool(cfg.get("recortar", True)))
        gf.addWidget(self.recortar, 5, 0, 1, 2)
        izq.addWidget(self.caja)
        izq.addStretch()

        # ---- vista previa
        der = QVBoxLayout()
        fila = QHBoxLayout()
        fila.addWidget(QLabel("Vista previa (foto actual) sobre:"))
        self.fondo_vista = QComboBox()
        self.fondo_vista.addItems([n for n, _ in FONDOS_VISTA])
        fila.addWidget(self.fondo_vista)
        fila.addStretch()
        der.addLayout(fila)
        self.vista = _Vista(self)
        der.addWidget(self.vista, 1)

        cuerpo = QHBoxLayout()
        cuerpo.addLayout(izq, 0)
        cuerpo.addLayout(der, 1)
        botones = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        botones.button(QDialogButtonBox.Ok).setText("Exportar")
        botones.accepted.connect(self._aceptar)
        botones.rejected.connect(self.reject)
        todo = QVBoxLayout(self)
        todo.addLayout(cuerpo, 1)
        todo.addWidget(botones)

        self.timer = QTimer(self, singleShot=True, interval=60)
        self.timer.timeout.connect(self._pintar)
        for s in (self.formato.currentIndexChanged, self.metodo.currentIndexChanged,
                  self.fondo_vista.currentIndexChanged, self.calidad.valueChanged,
                  self.tol.valueChanged, self.suav.valueChanged,
                  self.huecos.toggled, self.recortar.toggled, self.caja.toggled):
            s.connect(self._cambio)
        self.caja.toggled.connect(self._caja_on)
        self.formato.currentIndexChanged.connect(self._formato_cambia)
        self._cambio()

    # ---------- piezas
    def _slider(self, grid, fila_n, texto, valor, ayuda):
        s = QSlider(Qt.Horizontal)
        s.setRange(0, 100)
        s.setValue(int(valor))
        s.setToolTip(ayuda)
        lbl = QLabel()
        lbl.setMinimumWidth(28)
        titulo = QLabel(texto)
        self._solo_color.append(titulo)
        grid.addWidget(titulo, fila_n, 0)
        fila = QHBoxLayout()
        fila.addWidget(s)
        fila.addWidget(lbl)
        grid.addLayout(fila, fila_n, 1)
        return s, lbl

    @staticmethod
    def _reducir(arr, lado=900):
        import cv2
        h, w = arr.shape[:2]
        f = lado / max(h, w)
        if f < 1:
            arr = cv2.resize(arr, (int(w * f), int(h * f)), interpolation=cv2.INTER_AREA)
        return np.ascontiguousarray(arr[..., :3])

    def _elegir_carpeta(self):
        d = QFileDialog.getExistingDirectory(self, "Carpeta de destino", self.carpeta.text())
        if d:
            self.carpeta.setText(d)

    def _caja_on(self, on):
        if on:
            self.formato.setCurrentText("PNG")

    def _formato_cambia(self, *_):
        # el JPG no tiene transparencia
        if self.formato.currentText() != "PNG":
            self.caja.setChecked(False)

    def _color_auto(self):
        self.color = None
        self._cambio()

    def elegir_color(self, u, v):
        if self.muestra is None or self.metodo.currentData() != "color":
            return
        h, w = self.muestra.shape[:2]
        y, x = int(v * h), int(u * w)
        trozo = self.muestra[max(y - 2, 0):y + 3, max(x - 2, 0):x + 3].reshape(-1, 3)
        self.color = np.median(trozo, axis=0).astype(np.uint8)
        self.caja.setChecked(True)
        self._cambio()

    def _cambio(self, *_):
        es_png = self.formato.currentText() == "PNG"
        for w in (self.calidad, self.lbl_calidad, self.lbl_calidad_t):
            w.setVisible(not es_png)
        self.lbl_calidad.setText(str(self.calidad.value()))
        self.lbl_tol.setText(str(self.tol.value()))
        self.lbl_suav.setText(str(self.suav.value()))
        por_color = self.metodo.currentData() == "color"
        for w in (self.lbl_color, self.lbl_color_t, self.btn_auto, self.tol,
                  self.suav, self.huecos, self.lbl_tol, self.lbl_suav,
                  self.lbl_clic, *self._solo_color):
            w.setVisible(por_color)
        self.timer.start()

    def config(self):
        return {"formato": self.formato.currentText(),
                "calidad": self.calidad.value(),
                "quitar_fondo": self.caja.isChecked(),
                "metodo": self.metodo.currentData(),
                "color": None if self.color is None else [int(c) for c in self.color],
                "tolerancia": self.tol.value(), "suavidad": self.suav.value(),
                "huecos": self.huecos.isChecked(),
                "recortar": self.recortar.isChecked(),
                "carpeta": self.carpeta.text()}

    def escala(self):
        return TAMANOS[self.tamano.currentIndex()][1]

    def _aceptar(self):
        if not self.carpeta.text().strip():
            self._elegir_carpeta()
            if not self.carpeta.text().strip():
                return
        cfg = self.config()
        guardar = dict(cfg)
        guardar.pop("color")           # el color es de cada logo
        ajustes.set("exportar", guardar)
        self.accept()

    # ---------- vista previa
    def _pintar(self):
        if self.muestra is None:
            self.vista.setText("Abre una foto para ver la vista previa")
            return
        rgb = self.muestra
        cfg = self.config()
        # en la vista no se recorta: asi el clic del cuentagotas siempre cae
        # en su sitio (el recorte se hace al guardar)
        cfg["recortar"] = False
        if cfg["quitar_fondo"]:
            if cfg["metodo"] == "ia":
                if self._alfa_ia is None:
                    QApplication.setOverrideCursor(Qt.WaitCursor)
                    try:
                        self._alfa_ia = fondo.alfa_por_ia(rgb)
                    except Exception as exc:
                        QApplication.restoreOverrideCursor()
                        self.vista.setText(f"La IA de sujeto no está disponible:\n{exc}")
                        return
                    QApplication.restoreOverrideCursor()
                rgba = fondo.quitar(rgb, cfg, alfa_ia=self._alfa_ia)
            else:
                rgba = fondo.quitar(rgb, cfg)
                usado = self.color if self.color is not None else fondo.color_de_fondo(rgb)
                r, g_, b = (int(c) for c in usado)
                self.lbl_color.setStyleSheet(
                    f"background: rgb({r},{g_},{b}); border: 1px solid #888;")
            img = rgba
        else:
            img = np.dstack([rgb, np.full(rgb.shape[:2], 255, np.uint8)])
        h, w = img.shape[:2]
        tras = FONDOS_VISTA[self.fondo_vista.currentIndex()][1]
        base = (_cuadricula(h, w) if tras is None
                else np.full((h, w, 3), tras, np.uint8))
        a = img[..., 3:4].astype(np.float32) / 255.0
        comp = (img[..., :3] * a + base * (1 - a) + 0.5).astype(np.uint8)
        comp = np.ascontiguousarray(comp)
        q = QImage(comp.data, w, h, 3 * w, QImage.Format_RGB888).copy()
        pm = QPixmap.fromImage(q).scaled(self.vista.size(), Qt.KeepAspectRatio,
                                          Qt.SmoothTransformation)
        self.vista.setPixmap(pm)
        # donde cae la imagen dentro de la etiqueta, para el cuentagotas;
        # si se recorto, el clic ya no corresponde: se desactiva
        x0 = (self.vista.width() - pm.width()) / 2
        y0 = (self.vista.height() - pm.height()) / 2
        self.vista.rect_img = (x0, y0, pm.width(), pm.height())
        self.vista.setCursor(Qt.CrossCursor if cfg["metodo"] == "color"
                             else Qt.ArrowCursor)

    def resizeEvent(self, ev):
        super().resizeEvent(ev)
        self.timer.start()
