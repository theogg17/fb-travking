"""Verify all exported clocks and coordinates before creating the review archive."""

import csv
import sys
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np

from scripts.m36_features import DEV, ROOT, TEST, profile


def verify(m):
    path = ROOT / f"M36_{m}.csv"
    _, n, first = profile(m)
    with np.load(ROOT / f"tracks-{m}.npz") as z, path.open() as f:
        rows = list(csv.DictReader(f))
        tracks = z["selected"]
        sources = z["source"]
    if len(rows) != n or tracks.shape != (n, 2) or len(sources) != n:
        raise ValueError("Incomplete")
    for t, r in enumerate(rows):
        clock = (int(r["frame"]), int(r["ms"]), int(r["pts"]), r["time_base"])
        if clock != (t, 40 * t, first + 3600 * t, "1/90000"):
            raise ValueError("Wrong clock")
        if r["source"] != sources[t]:
            raise ValueError("Wrong provenance")
        if r["source"]:
            if r["state"] != "candidate" or not np.array_equal(
                [int(r["x_px"]), int(r["y_px"])], tracks[t]
            ):
                raise ValueError("Wrong position")
        elif (
            r["state"] != "unresolved"
            or r["x_px"]
            or r["y_px"]
            or not np.isnan(tracks[t]).all()
        ):
            raise ValueError("Missing value mismatch")
    return path


def package(dest):
    paths = [verify(m) for m in (*DEV, TEST)]
    with ZipFile(dest, "x", ZIP_DEFLATED) as archive:
        for p in paths:
            archive.write(p, p.name)
        archive.write(ROOT / "windows.csv", "M36_Diagnostico.csv")
        archive.writestr(
            "LEEME.txt",
            """M3.6 · Trayectorias experimentales. Una fila por cuadro, en píxeles de la imagen original.
frame y ms comienzan en cero a 25 Hz. pts conserva el reloj original en unidades de 1/90000 s.
candidate es una hipótesis. unresolved indica evidencia insuficiente. No implica ausencia.
source distingue m35 (base congelada), sequence (trayectoria nueva) y local (extensión).
117092 conserva M3.5. 117093 y 132877 son desarrollo. 128057 fue la reserva.
El diagnóstico agrupa ventanas desde cero. Ubicarlas con ms. Solo se evalúan referencias visibles aproximadas.
base_error = error heredado. missing = ningún candidato cercano. disabled = rama desactivada.
reserve_only = candidato solo en la reserva local. weak = puntuación individual baja.
merge = perdió al integrar. other = otros fallos de selección. Las categorías describen indicios.
Los cuadros de una misma jugada no son observaciones independientes.
SoccerTrack v2, Atom Scott et al. https://huggingface.co/datasets/atomscott/soccertrack-v2
CC BY 4.0 https://creativecommons.org/licenses/by/4.0/ · Predicciones y diagnóstico derivados.
""",
        )
    with ZipFile(dest) as archive:
        if archive.testzip() is not None:
            raise ValueError("Corrupt archive")


if __name__ == "__main__":
    package(Path(sys.argv[1]))
