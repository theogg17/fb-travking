"""Reproducible split-screen inspection and CSV bundle."""

import csv
import sys
import zipfile
from pathlib import Path

import numpy as np

from scripts.m37_report import MATCHES
from scripts.m37_view import comparison, movie
from scripts.m39_review import ROOT

CASES = [
    (
        "117092",
        646,
        676,
        1940,
        370,
        "01   Continuidad hacia adelante",
        "En 663 la marca rosa salta a otro jugador. El verde conserva el recorrido.",
    ),
    (
        "117092",
        1913,
        1942,
        2600,
        505,
        "02   Revisar desde la reaparicion",
        "En 1919 la propuesta anterior queda 869 px a la izquierda. En 1930 se corrige otro desvio.",
    ),
    (
        "117093",
        5932,
        5955,
        2270,
        65,
        "03   Botin blanco",
        "Se retira la marca que se mueve con el botin. La pelota queda sin localizar.",
    ),
    (
        "118577",
        529,
        558,
        465,
        167,
        "04   Hombro del jugador",
        "La marca sigue a la camiseta hasta 556. La revision deja el intervalo en blanco.",
    ),
    (
        "132877",
        2581,
        2604,
        0,
        0,
        "05   Control entre los pies",
        "La trayectoria es compatible con una conduccion. Se conserva para revision.",
    ),
    (
        "117093",
        51,
        76,
        1830,
        0,
        "06   Vuelo protegido",
        "La revision respeta el vuelo hasta el borde superior. No extrapola fuera del video.",
    ),
    (
        "117092",
        1224,
        1244,
        2390,
        578,
        "07   Limite del metodo",
        "El breve salto entre botines sigue pendiente. No hay evidencia suficiente para reemplazarlo.",
    ),
]


def render(m, a, b, x, y, title, caption):
    with (ROOT / f"M39_{m}.csv").open() as f:
        rows = list(csv.DictReader(f))
    old = np.load(ROOT / f"review-{m}.npz")["base"]
    if x == 0 and y == 0:
        x, y = map(int, old[(a + b) // 2] - [312, 192])
    yield from comparison(m, a, b, x, y, title, caption, rows, old, "M3.8", "M3.9")


def pack(path):
    with zipfile.ZipFile(path / "M39_Trayectorias.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for m in MATCHES:
            z.write(ROOT / f"M39_{m}.csv", f"M39_{m}.csv")
        for f in ("M39.md", "m39-results.json", "m39-intervals.csv", "m39-jumps.csv"):
            z.write("docs/" + f, f)


if __name__ == "__main__":
    path = Path(sys.argv[1])
    movie(path, CASES, render, "M39_Pelota.mp4")
    pack(path)
