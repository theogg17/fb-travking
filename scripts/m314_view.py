"""Audit replay centered on external reference, never for inference."""

import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

from scripts.m312_view import CYAN, GREEN, GREY, PINK, WHITE, label
from scripts.m313_view import panel
from scripts.m314_score import DATA, OUT, rows

CASES = [
    ("118576", 310, 14, "Vuelo sobre jugadores", "Grilla y extension dirigida"),
    ("118577", 557, 11, "Salida junto al jugador", "Grilla"),
    ("118577", 585, 11, "Trayectoria visible", "Muestra dirigida"),
    ("128057", 682, 11, "Rebote y cambio de direccion", "Grilla"),
    ("0300", 475, 45, "Seguimiento continuo", "Dron"),
    ("0900", 0, 45, "Desvio prolongado", "Dron"),
    ("1500", 56, 45, "Falso positivo persistente", "Dron"),
    ("1500", 390, 45, "Recuperacion visual", "Dron"),
]


def run(dest):
    ledger = rows(OUT / "ledger.csv")
    cmd = [
        "ffmpeg",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-s",
        "1280x720",
        "-pix_fmt",
        "bgr24",
        "-r",
        "12",
        "-i",
        "-",
        "-c:v",
        "libx264",
        "-crf",
        "17",
        "-threads",
        "3",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(dest),
    ]
    gallery = []
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
        for j, (key, t, n, title, group) in enumerate(CASES):
            block = [r for r in ledger if r["clip"] == key or r["clip"][-9:-5] == key]
            m = block[0]["clip"]
            cap = cv2.VideoCapture(str(DATA / f"{m}.mp4"))
            a = block[t : t + n]
            first = int(a[0]["original"])
            cap.set(1, first)
            cur = first - 1
            for i, r in enumerate(a):
                while cur < int(r["original"]):
                    ok, im = cap.read()
                    if not ok:
                        raise ValueError(m)
                    cur += 1
                if not r["x"]:
                    continue
                out = np.full((720, 1280, 3), (31, 22, 14), np.uint8)
                label(
                    out,
                    f"M3.14    /    {j + 1:02} de 08    /    {group}",
                    16,
                    42,
                    CYAN,
                    0.8,
                )
                label(out, f"{key}    /    cuadro fuente {cur}", 785, 42, WHITE, 0.68)
                label(out, title, 16, 85, WHITE, 0.92)
                g = np.array([float(r["x"]), float(r["y"])])
                for arm, x, color, method in [
                    ("prior", 12, PINK, "M3.13"),
                    ("context", 644, GREEN, "M3.13.9"),
                ]:
                    p = np.array([float(r[arm + "_" + c] or "nan") for c in "xy"])
                    out[103:601, x : x + 624] = panel(im, g, p, r[arm], color, method)
                label(
                    out,
                    "Celeste = referencia   /   El recorte sigue la referencia. La miniatura muestra un desvio lejano.",
                    16,
                    646,
                    CYAN,
                    0.64,
                )
                label(
                    out,
                    "SoccerTrack v1 y v2   /   Scott et al.   /   Seleccion de auditoria   /   Camara lenta, solo cuadros evaluados",
                    16,
                    693,
                    GREY,
                    0.59,
                )
                if i == n // 2:
                    gallery.append(cv2.resize(out, (600, 338)))
                for _ in range(4 if j < 4 else 1):
                    proc.stdin.write(out.tobytes())
            cap.release()
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError("video")
    cv2.imwrite(
        str(OUT / "overview.jpg"),
        np.vstack([np.hstack(gallery[i : i + 2]) for i in range(0, 8, 2)]),
    )


if __name__ == "__main__":
    run(Path(sys.argv[1]))
