"""Paired slow-motion audit with explicit false positives outside the scored sets."""

import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

from scripts.m312_view import CYAN, GREEN, GREY, PINK, WHITE, label
from scripts.m313_view import panel
from scripts.m314_score import rows
from scripts.m316_extract import OUT

CASES = [
    ("118576", 750, 310, 14, "Vuelo sobre el fondo de la tribuna"),
    ("118577", 750, 385, 11, "Recuperacion cerca de un jugador"),
    ("128057", 750, 683, 10, "Cambio de direccion tras el rebote"),
    ("118576", 2250, 307, 11, "Pelota en el aire por encima de los jugadores"),
    ("128057", 2250, 182, 11, "Pelota casi quieta junto al ejecutante"),
    ("118576", 2250, 432, 11, "Pendiente junto a los pies"),
    ("118576", 3750, 557, 11, "Control adicional en movimiento"),
    ("118576", 4875, 182, 11, "Control adicional en el corner"),
    ("128057", 4875, 370, 11, "Control con referencia historica"),
    ("118577", 2250, 605, 14, "Falso positivo sobre la camiseta"),
]


def run(dest):
    ledger = rows(OUT / "dev.csv") + rows(OUT / "test.csv")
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
        "2",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(dest),
    ]
    gallery = []
    cv2.setNumThreads(1)
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
        for j, (m, start, t, n, title) in enumerate(CASES):
            audit = j == len(CASES) - 1
            block = [
                r
                for r in ledger
                if r["clip"] == m
                and int(r["start"]) == start
                and t <= int(r["frame"]) < t + n
            ]
            if audit:
                block = rows(OUT / f"track-{m}-{start}.csv")[t : t + n]
            if not block:
                raise ValueError("empty case")
            cap = cv2.VideoCapture(f"data/m314/{m}.mp4")
            cur = int(block[0]["source_frame"]) - 1
            cap.set(1, cur + 1)
            for i, r in enumerate(block):
                while cur < int(r["source_frame"]):
                    ok, im = cap.read()
                    cur += 1
                    if not ok:
                        raise ValueError("video")
                out = np.full((720, 1280, 3), (31, 22, 14), np.uint8)
                group = (
                    "Revision visual"
                    if audit
                    else "Desarrollo"
                    if start < 3750
                    else "Control temporal"
                )
                label(
                    out,
                    f"M3.16    /    {j + 1:02} de 10    /    {group}",
                    16,
                    42,
                    CYAN,
                    0.8,
                )
                label(out, f"{m}    /    cuadro fuente {cur}", 800, 42, WHITE, 0.65)
                label(out, title, 16, 85, WHITE, 0.92)
                if not audit:
                    g = np.array([float(r["x"]), float(r["y"])])
                    for arm, x, color, method in [
                        ("baseline", 12, PINK, "M3.15"),
                        ("selected", 644, GREEN, "M3.16"),
                    ]:
                        pt = np.array([float(r[arm + "_" + c] or "nan") for c in "xy"])
                        out[103:601, x : x + 624] = panel(
                            im, g, pt, r[arm], color, method
                        )
                    note = "El aro celeste sigue la referencia. La marca verde muestra la posicion visual de M3.16."
                else:
                    for x, scale in [(12, 1), (644, 3)]:
                        w, h = 624 // scale, 438 // scale
                        u, v = 2500 - w // 2, 240 - h // 2
                        crop = cv2.resize(im[v : v + h, u : u + w], (624, 438))
                        if r["state"] == "observed":
                            center = (
                                round((float(r["x_px"]) - u) * scale),
                                round((float(r["y_px"]) - v) * scale),
                            )
                            cv2.circle(crop, center, 17, PINK, 2, cv2.LINE_AA)
                        out[103:541, x : x + 624] = crop
                        label(
                            out,
                            "Contexto" if scale == 1 else "Detalle ampliado",
                            x + 12,
                            582,
                            WHITE,
                            0.8,
                        )
                    note = "El aro rosa muestra una marca incorrecta de M3.16. Este fragmento no tiene referencia numerica."
                label(out, note, 16, 646, CYAN, 0.62)
                label(
                    out,
                    "SoccerTrack v2   /   Scott et al.   /   CC BY 4.0   /   Recortes anotados a camara lenta",
                    16,
                    692,
                    GREY,
                    0.59,
                )
                if i == len(block) // 2:
                    gallery.append(cv2.resize(out, (600, 338)))
                for _ in range(4):
                    proc.stdin.write(out.tobytes())
            cap.release()
        proc.stdin.close()
        if proc.wait():
            raise ValueError("encoding")
    cv2.imwrite(
        str(OUT / "overview.jpg"),
        np.vstack([np.hstack(gallery[i : i + 2]) for i in range(0, len(gallery), 2)]),
    )


if __name__ == "__main__":
    run(Path(sys.argv[1]))
