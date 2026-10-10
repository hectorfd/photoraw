"""Banco de pruebas del motor de revelado.

Revela un grupo de fotos tuyas con una serie de ajustes fijos y comprueba dos
cosas:

1. REGLAS que siempre deben cumplirse (fallan en rojo si se rompen): que una
   mascara que cubre toda la foto de lo mismo que el panel general, que
   Sombras no vuelva fosforescente un color oscuro intenso, que no triplique
   el grano, que nada salga con NaN...
2. CAMBIOS frente a la ultima vez que se guardo (`--guardar`): cualquier
   medida que se mueva mas de la tolerancia sale en la lista, para que un
   arreglo en una cosa no rompa otra sin que nadie se entere.

Nacio del sillon azul de IMG_4212: Sombras lo trataba como sombra profunda
y lo dejaba fosforescente y con el triple de grano, y nadie lo vio hasta que
esa foto en concreto lo destapo.

Uso (desde la carpeta del proyecto):
    .venv\\Scripts\\python banco\\banco.py              comprobar
    .venv\\Scripts\\python banco\\banco.py --guardar    comprobar y fijar como referencia
    .venv\\Scripts\\python banco\\banco.py --completo   ademas, vista 1:1 (mas lento)

Las fotos se listan en `banco/fotos.txt`, una ruta por linea (ver
`fotos.ejemplo.txt`). Conviene que haya de todo: colores intensos en sombra,
contraluz con ventanas, noche, piel, cielo.
"""
import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")   # igual que main.py

import argparse  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import cv2  # noqa: E402
import numpy as np  # noqa: E402

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI.parent))
from photoraw import engine, loader, wb  # noqa: E402

RESULTADOS = AQUI / "resultados"
REFERENCIA = RESULTADOS / "referencia.json"

# mascara lineal sin recorrido: peso 1 en toda la foto
TODA = {"type": "linear", "x0": 0.5, "y0": 0.5, "x1": 0.5, "y1": 0.5}

ESCENAS = {
    "base": {},
    "sombras+50": {"shadows": 50},
    "sombras+100": {"shadows": 100},
    "luces-100": {"highlights": -100},
    "exposicion+1": {"exposure": 1.0},
    "exposicion+1_luces-100": {"exposure": 1.0, "highlights": -100},
    "contraste+50": {"contrast": 50},
    "saturacion+50": {"saturation": 50},
    "vitalidad+50": {"vibrance": 50},
    "temperatura3000": {"wb_temp": 3000},
    "temperatura9000": {"wb_temp": 9000},
    "mascara_sombras+100": {"masks": [{**TODA, "adjust": {"shadows": 100}}]},
    "mascara_luces-100": {"masks": [{**TODA, "adjust": {"highlights": -100}}]},
}

# Cuanto puede moverse una medida frente a la referencia sin avisar
TOLERANCIA = {"luz": 1.5, "croma": 1.5, "grano": 0.4, "ruido_color": 0.4,
              "quemado": 0.3, "aplastado": 0.3, "fosforescencia": 0.05,
              "dif": 1.0}

# Ver `fosforescencia`. Calibrado con Sombras +100 en las fotos de prueba
# (2026-10-10): el Sombras corregido da 0,97-1,04; el viejo, que confundia
# los colores intensos con sombras, 1,10-1,32 (el sillon azul, 1,32)
LIMITE_FOSFORESCENCIA = 1.10


def luz(img):
    """La misma «luz» que usa Sombras (mitad luminancia, mitad canal maximo):
    un color intenso cuenta como lo luminoso que es."""
    return 0.5 * engine._luminance(img) + 0.5 * img.max(-1)


def zonas(base8):
    """Grupos de pixeles, medidos sobre el revelado SIN ajustes."""
    f = base8.astype(np.float32) / 255
    l = luz(f)
    croma = f.max(-1) - f.min(-1)
    return {
        "sombras": l < 0.15,
        "medios": (l >= 0.35) & (l <= 0.70),
        "luces": l > 0.70,
        # lo que rompio el sillon azul y la puerta roja: color intenso en sombra
        "color_en_sombra": (croma > 0.10) & (l > 0.05) & (l < 0.35),
    }


def medir(img8, grupos):
    f = img8.astype(np.float32) / 255
    l = luz(f)
    croma = f.max(-1) - f.min(-1)
    ycc = cv2.cvtColor(f, cv2.COLOR_RGB2YCrCb)
    alto = np.abs(ycc - cv2.GaussianBlur(ycc, (0, 0), 1.5))
    grano = alto[..., 0]
    ruido_color = alto[..., 1] + alto[..., 2]     # los puntitos de colores
    out = {"quemado": float((img8 >= 254).any(-1).mean() * 100),
           "aplastado": float((img8 <= 1).all(-1).mean() * 100)}
    for nombre, m in grupos.items():
        if m.mean() < 0.002:      # menos del 0,2 % de la foto: no es fiable
            continue
        out[f"{nombre}.luz"] = float(l[m].mean() * 255)
        out[f"{nombre}.croma"] = float(croma[m].mean() * 255)
        out[f"{nombre}.grano"] = float(grano[m].mean() * 255)
        out[f"{nombre}.ruido_color"] = float(ruido_color[m].mean() * 255)
    return out


def fosforescencia(antes8, despues8):
    """Cuanto mas sube un color oscuro intenso que un gris del MISMO brillo.

    Se compara por franjas finas de luz (0,05 de ancho) para que un gris mas
    hondo no se compare con un color mas claro. 1 = suben igual. Con el
    Sombras viejo, el sillon azul de IMG_4212 subia bastante mas que la ropa
    negra con su mismo brillo."""
    a = antes8.astype(np.float32) / 255
    d = despues8.astype(np.float32) / 255
    la, ld = luz(a), luz(d)
    croma = a.max(-1) - a.min(-1)
    color, gris = croma > 0.12, croma < 0.04
    rels, pesos = [], []
    for lo in np.arange(0.04, 0.34, 0.05):
        franja = (la >= lo) & (la < lo + 0.05)
        c, g = franja & color, franja & gris
        if c.sum() < 200 or g.sum() < 200:
            continue
        sube_c = ld[c].mean() / max(la[c].mean(), 1e-3)
        sube_g = ld[g].mean() / max(la[g].mean(), 1e-3)
        rels.append(sube_c / sube_g)
        pesos.append(min(c.sum(), g.sum()))
    return float(np.average(rels, weights=pesos)) if rels else None


def revelar(base, ed, is_raw, wbc):
    t = time.perf_counter()
    img = engine.apply_edits(base.copy(), ed, is_raw=is_raw, wb_color=wbc)
    return img, (time.perf_counter() - t) * 1000


class Reglas:
    def __init__(self):
        self.fallos = []
        self.total = 0

    def comprobar(self, ok, foto, texto):
        self.total += 1
        if not ok:
            self.fallos.append(f"{foto}: {texto}")


def probar_foto(path, reglas, completo):
    nombre = Path(path).name
    is_raw = loader.is_raw(path)
    base = loader.load_preview(path)
    wbc = wb.camera_color(path) if is_raw else None
    imgs, medidas = {}, {}
    for escena, ed in ESCENAS.items():
        if escena.startswith("temperatura") and wbc is None:
            continue
        img, ms = revelar(base, ed, is_raw, wbc)
        reglas.comprobar(img.dtype == np.uint8 and img.shape == base.shape,
                         nombre, f"{escena}: salida con forma o tipo raros")
        imgs[escena] = img
    grupos = zonas(imgs["base"])
    for escena, img in imgs.items():
        medidas[escena] = medir(img, grupos)

    # --- reglas -----------------------------------------------------------
    for g, m in (("sombras+100", "mascara_sombras+100"), ("luces-100", "mascara_luces-100")):
        dif = float(np.abs(imgs[g].astype(np.float32) - imgs[m]).mean())
        reglas.comprobar(dif < 0.5, nombre,
                         f"{m} no da lo mismo que {g} en el panel general (difieren {dif:.2f} niveles)")

    b, s = medidas["base"], medidas["sombras+100"]
    sube = lambda g: s[f"{g}.luz"] / max(b[f"{g}.luz"], 1.0)  # noqa: E731
    if "sombras.luz" in b:
        reglas.comprobar(sube("sombras") >= 1.3, nombre,
                         f"Sombras +100 apenas levanta las sombras (x{sube('sombras'):.2f})")
    # un color oscuro intenso y un gris del mismo brillo deben subir parecido.
    # Si el color sube mucho mas, Sombras lo confunde con una sombra profunda
    # y lo deja fosforescente
    rel = fosforescencia(imgs["base"], imgs["sombras+100"])
    if rel is not None:
        medidas["sombras+100"]["fosforescencia"] = rel
        reglas.comprobar(rel <= LIMITE_FOSFORESCENCIA, nombre,
                         f"Sombras +100 levanta los colores intensos x{rel:.2f} respecto a los grises"
                         " del mismo brillo (los vuelve fosforescentes)")
    if "sombras.ruido_color" in b:
        # los puntitos de colores: con la limpieza automatica crecen menos que
        # la luz (sin ella crecian x1,2-1,5 MAS que la luz en los RAW)
        rc = s["sombras.ruido_color"] / max(b["sombras.ruido_color"], 0.05)
        reglas.comprobar(rc <= sube("sombras") * 0.9, nombre,
                         f"Sombras +100 dispara el ruido de color en las sombras: x{rc:.2f}"
                         f" con luz x{sube('sombras'):.2f}")
    if "medios.luz" in b:
        cambio = abs(s["medios.luz"] - b["medios.luz"]) / max(b["medios.luz"], 1.0)
        reglas.comprobar(cambio < 0.25, nombre,
                         f"Sombras +100 mueve demasiado los medios tonos ({cambio * 100:.0f} %)")
    if "luces.luz" in b:
        baja = b["luces.luz"] - medidas["luces-100"]["luces.luz"]
        reglas.comprobar(baja > 3, nombre, f"Luces -100 apenas recupera las luces ({baja:.1f} niveles)")

    if completo and is_raw:
        full = loader.load_full(path)
        box = (0.35, 0.35, 0.65, 0.65)
        h, w = base.shape[:2]
        for escena in ("base", "sombras+100", "mascara_sombras+100"):
            ed = ESCENAS[escena]
            c, _ = engine.render_detail(engine.detail_geometry(full, ed), ed, box,
                                        is_raw=True, wb_color=wbc)
            pc = imgs[escena][int(box[1] * h):int(box[3] * h), int(box[0] * w):int(box[2] * w)]
            cs = cv2.resize(c, (pc.shape[1], pc.shape[0]), interpolation=cv2.INTER_AREA)
            # se compara el tono y el color, no la nitidez: a resolucion
            # completa el detalle fino es otro (en el teclado con LEDs de
            # IMG_3591 eso solo ya da 8,8 niveles sin ningun ajuste)
            suave = lambda x: cv2.GaussianBlur(x.astype(np.float32), (0, 0), 3)  # noqa: E731
            dif = float(np.abs(suave(cs) - suave(pc)).mean())
            medidas[escena]["vista1a1.dif"] = dif
            reglas.comprobar(dif < 3.0, nombre,
                             f"{escena}: la vista 1:1 no coincide en tono con la vista previa ({dif:.1f} niveles)")
    return medidas


def comparar(actual, ref):
    cambios = []
    for foto, escenas in actual.items():
        if foto not in ref:
            continue
        for escena, med in escenas.items():
            r = ref[foto].get(escena, {})
            for k, v in med.items():
                if k not in r:
                    continue
                tol = TOLERANCIA.get(k.split(".")[-1], 1.0)
                if tol is not None and abs(v - r[k]) > tol:
                    cambios.append((foto, escena, k, r[k], v))
    return cambios


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--guardar", action="store_true", help="fijar estos resultados como referencia")
    ap.add_argument("--completo", action="store_true", help="comprobar tambien la vista 1:1")
    args = ap.parse_args()

    lista = AQUI / "fotos.txt"
    if not lista.exists():
        print(f"Falta {lista}: copia fotos.ejemplo.txt y pon ahi las rutas de tus fotos.")
        return 2
    fotos = [ln.strip() for ln in lista.read_text("utf-8").splitlines()
             if ln.strip() and not ln.lstrip().startswith("#")]

    reglas, actual = Reglas(), {}
    t0 = time.perf_counter()
    for p in fotos:
        if not Path(p).exists():
            print(f"  (no existe, se salta) {p}")
            continue
        print(f"  revelando {Path(p).name}...", flush=True)
        try:
            actual[Path(p).name] = probar_foto(p, reglas, args.completo)
        except Exception as exc:   # una foto rota no tumba el banco entero
            reglas.comprobar(False, Path(p).name, f"error al revelar: {exc!r}")
    print(f"\n{len(actual)} fotos, {reglas.total} comprobaciones, {time.perf_counter() - t0:.0f} s")

    if reglas.fallos:
        print(f"\nREGLAS ROTAS ({len(reglas.fallos)}):")
        for f in reglas.fallos:
            print("  ✗", f)
    else:
        print("\nTodas las reglas se cumplen.")

    if REFERENCIA.exists():
        cambios = comparar(actual, json.loads(REFERENCIA.read_text("utf-8")))
        if cambios:
            print(f"\nCAMBIOS frente a la referencia ({len(cambios)}):")
            for foto, escena, k, antes, ahora in cambios:
                print(f"  {foto:<16} {escena:<24} {k:<22} {antes:8.2f} -> {ahora:8.2f}")
        else:
            print("Sin cambios frente a la referencia.")
    else:
        print("Aun no hay referencia: ejecuta con --guardar para fijarla.")

    if args.guardar:
        RESULTADOS.mkdir(exist_ok=True)
        REFERENCIA.write_text(json.dumps(actual, indent=1), "utf-8")
        print(f"\nReferencia guardada en {REFERENCIA}")
    return 1 if reglas.fallos else 0


if __name__ == "__main__":
    sys.exit(main())
