"""Selected successes and remaining problems. All footage is from the source clips."""

import sys
from pathlib import Path

import numpy as np

from scripts.m37_view import PINK, comparison, movie, text
from scripts.m310_report import rows
from scripts.m311_paths import ROOT

CASES = [
    (
        "128058",
        4918,
        4959,
        650,
        0,
        None,
        "01   Vuelo sobre el arco",
        "En 42 cuadros visibles, M3.9 acierta 9 y M3.11 acierta 42.",
    ),
    (
        "118578",
        133,
        164,
        1640,
        174,
        (2690, 470),
        "02   Pelota o botin",
        "Recortes distintos. En 145-155 se pasa de 0 a 11 aciertos.",
    ),
    (
        "132831",
        5245,
        5255,
        2400,
        474,
        (2800, 350),
        "03   Texto junto al campo",
        "Recortes distintos. La marca sobre las letras se corrige en los 11 cuadros.",
    ),
    (
        "132831",
        5259,
        5275,
        2800,
        350,
        None,
        "04   Limite de la correccion",
        "Se descarta la marca sobre el texto. La pelota sigue sin localizarse.",
    ),
    (
        "118578",
        4034,
        4070,
        3240,
        242,
        None,
        "05   Continuidad de noche",
        "La pelota cruza la linea. Se recuperan los 11 cuadros evaluados en 4045-4055.",
    ),
    (
        "132831",
        4336,
        4364,
        2100,
        464,
        None,
        "06   Otra proporcion de imagen",
        "En 4345-4355 se recuperan los 11 cuadros. Coordenadas en la copia adaptada.",
    ),
    (
        "128058",
        2545,
        2555,
        0,
        395,
        None,
        "07   Pelota casi inmovil",
        "Ninguna version la localiza. Hay mas de una pelota en la zona del corner.",
    ),
    (
        "132831",
        5845,
        5890,
        2240,
        210,
        None,
        "08   Disputa y oclusion",
        "Ambas versiones aciertan 31 de 37 visibles. En 5862 vuelven a coincidir.",
    ),
]


def render(m, a, b, x, y, other, title, caption):
    r = rows(ROOT / f"M311_{m}.csv")
    base = np.load(ROOT / f"arms-{m}.npz")["base"]
    args = (title, caption, r, base, "M3.9", "M3.11")
    left = comparison(m, a, b, *other, *args) if other else None
    for im in comparison(m, a, b, x, y, *args):
        if left:
            alternate = next(left)
            im[90:530, :640] = alternate[90:530, :640]
        im[590:642, :] = (31, 24, 13)
        text(
            im,
            "Rosa = M3.9 visual     /     Verde = M3.11 visual     /     Amarillo = estimacion     /     Camara lenta",
            16,
            619,
            0.55,
            PINK,
        )
        yield im
    if left:
        left.close()


if __name__ == "__main__":
    movie(Path(sys.argv[1]), CASES, render, "M311_Pelota.mp4")
