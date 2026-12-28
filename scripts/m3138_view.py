"""Selected gains, abstentions and failures. Reference-centered crops for review only."""

import subprocess
import sys
from pathlib import Path

import av
import cv2
import numpy as np

from scripts.m310_report import write
from scripts.m312_view import CYAN, GREEN, GREY, PINK, WHITE, label
from scripts.m313_view import panel
from scripts.m3138_fresh import VIDEOS
from scripts.m3138_regions import ALL, DEST, FILES, ROOT, point, rows

CASES = [
    ("1590", 103, "Botin y pelota"),
    ("0990", 153, "Retiro de una marca dudosa"),
    ("1410", 665, "Rescate con M3.11"),
    ("0330", 385, "Pelota lenta"),
    ("1110", 191, "Limite en el corner"),
    ("0600", 494, "Recuperacion local"),
    ("1290", 143, "Poca velocidad"),
    ("1290", 705, "Desvio pendiente"),
]


def run(dest):
    ledger = rows(DEST / "paired.csv") + rows(DEST / "fresh.csv")
    grid = []
    examples = []
    dest.mkdir(exist_ok=True, parents=True)
    args = [
        "ffmpeg",
        "-y",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-s",
        "1280x720",
        "-pix_fmt",
        "bgr24",
        "-r",
        "10",
        "-i",
        "-",
        "-c:v",
        "libx264",
        "-threads",
        "3",
        "-crf",
        "17",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(dest / "M3138_Comparacion.mp4"),
    ]
    with subprocess.Popen(args, stdin=subprocess.PIPE) as proc:
        for j, (key, start, title) in enumerate(CASES, 1):
            m = next(m for m in [*ALL, *(p.stem for p in VIDEOS)] if m[-9:-5] == key)
            examples.append(
                {"clip": m, "start": start, "end": start + 44, "title": title}
            )
            block = [r for r in ledger if r["clip"] == m]
            base = rows(ROOT / f"M313_{m}.csv" if m in ALL else DEST / f"base-{m}.csv")
            pred = rows(DEST / f"M3138_{m}.csv")
            path = (
                Path("data")
                / ("m312" if m in FILES else "m313" if m in ALL else "fresh")
                / (m + ".mp4")
            )
            with av.open(str(path)) as c:
                s = c.streams.video[0]
                s.cctx.thread_count = 3
                c.seek(int(start / 25 / s.time_base), stream=s)
                count = 0
                for f in c.decode(s):
                    i = round(f.time * 25)
                    if i < start:
                        continue
                    if i >= start + 45:
                        break
                    if i != start + count:
                        raise ValueError("clock")
                    count += 1
                    r = block[i]
                    im = f.to_ndarray(format="bgr24")
                    g = np.array([float(r[k]) for k in ("reference_x", "reference_y")])
                    out = np.full((720, 1280, 3), (27, 20, 12), np.uint8)
                    category = "DESARROLLO" if m in ALL else "INTERVALO NUEVO"
                    label(
                        out,
                        f"M3.13.8   /   {category}     {j:02} de 08",
                        16,
                        38,
                        CYAN,
                        0.76,
                    )
                    label(out, f"Clip {key} s    /    cuadro {i}", 850, 38, WHITE, 0.65)
                    label(out, title, 16, 82, WHITE, 0.86)
                    source = {
                        "legacy": "M3.11",
                        "local": "Busqueda local",
                        "background": "Fondo",
                        "verified": "M3.13 verificada",
                        "unresolved": "Sin evidencia",
                    }[r["source"]]
                    label(out, "Origen   /   " + source, 704, 82, GREEN, 0.63)
                    out[103:601, 12:636] = panel(
                        im, g, point(base[i]), r["old"], PINK, "M3.13"
                    )
                    out[103:601, 644:1268] = panel(
                        im, g, point(pred[i]), r["new"], GREEN, "M3.13.8"
                    )
                    label(
                        out,
                        "El aro celeste sigue la referencia. La miniatura muestra una deteccion fuera del recorte.",
                        18,
                        647,
                        CYAN,
                        0.66,
                    )
                    label(
                        out,
                        "SoccerTrack   /   Scott et al. (2022)   /   Kaggle v6      |      Solo marcas visuales      |      Velocidad 0,4x",
                        18,
                        694,
                        GREY,
                        0.59,
                    )
                    if count == 23:
                        grid.append(cv2.resize(out, (600, 338)))
                    proc.stdin.write(out.tobytes())
                if count != 45:
                    raise ValueError("length")
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError("video")
    write(DEST / "examples.csv", examples)
    cv2.imwrite(
        str(DEST / "overview.jpg"),
        np.vstack([np.hstack(grid[k : k + 2]) for k in range(0, 8, 2)]),
    )


if __name__ == "__main__":
    run(Path(sys.argv[1]))
