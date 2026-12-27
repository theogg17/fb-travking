"""Selected comparison clips, including aerial continuity and an unresolved interval."""

import csv
import sys
import zipfile
from pathlib import Path

import numpy as np

from scripts.m37_report import MATCHES
from scripts.m37_view import comparison, movie
from scripts.m38_track import ROOT

CASES = [
    (
        "118577",
        4,
        32,
        516,
        160,
        "01   Cabezazo al final del vuelo",
        "La pelota llega desde arriba. Se bloquea la proyeccion al suelo en el contacto.",
    ),
    (
        "132877",
        1935,
        1961,
        2090,
        100,
        "02   Pase rapido",
        "Se recuperan diez cuadros de la ventana evaluada. El cuadro 1955 sigue abierto.",
    ),
    (
        "117092",
        4906,
        4932,
        2020,
        376,
        "03   Conduccion probable",
        "En 4921-4923 el movimiento de los jugadores respalda la marca.",
    ),
    (
        "128057",
        5833,
        5861,
        3000,
        174,
        "04   Cruce con un botin",
        "En amarillo, posicion estimada. Vuelve la evidencia visual en 5849.",
    ),
    (
        "118577",
        1785,
        1829,
        2640,
        310,
        "05   Pelota en carrera",
        "Una jugada que M3.7 perdia en la muestra de control.",
    ),
    (
        "117093",
        51,
        77,
        1830,
        0,
        "06   Despeje hacia el borde",
        "Se conserva el arco de M3.7 sin prolongarlo fuera de imagen.",
    ),
    (
        "118577",
        548,
        562,
        490,
        164,
        "07   Un error heredado",
        "La marca sigue al jugador. M3.8 frena la extension pero conserva el error previo.",
    ),
]


def render(m, a, b, x, y, title, caption):
    with (ROOT / f"M38_{m}.csv").open() as f:
        rows = list(csv.DictReader(f))
    old = np.load(ROOT / f"arms-{m}.npz")["m37"]
    yield from comparison(m, a, b, x, y, title, caption, rows, old, "M3.7", "M3.8")


def pack(path):
    with zipfile.ZipFile(path / "M38_Trayectorias.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for m in MATCHES:
            z.write(ROOT / f"M38_{m}.csv", f"M38_{m}.csv")
        for f in ("M38.md", "m38-results.json", "m38-audit.csv", "Trayectorias.md"):
            z.write("docs/" + f, f)


if __name__ == "__main__":
    path = Path(sys.argv[1])
    movie(path, CASES, render, "M38_Pelota.mp4")
    pack(path)
