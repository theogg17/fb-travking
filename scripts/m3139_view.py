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
from scripts.m3139 import DEST, point, rows

CASES = [
    ("0210", 245, "Pelota lenta y salida junto a un jugador"),
    ("1110", 210, "Cerca del banderin   /   pelota sobre la linea"),
    ("1110", 545, "Preparacion del corner   /   desplazamiento lento"),
    ("1140", 145, "Misma jugada   /   siguiente intervalo"),
    ("1140", 550, "Antes del saque   /   pausa prolongada"),
    ("1410", 165, "Junto al arco   /   sin evidencia suficiente"),
    ("1050", 65, "Desvio heredado   /   pendiente de correccion"),
    ("1380", 400, "Otra marca heredada   /   pendiente de correccion"),
]


def run(dest):
    ledger = rows(DEST / "evaluation.csv")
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
        str(dest / "M3139_Comparacion.mp4"),
    ]
    with subprocess.Popen(args, stdin=subprocess.PIPE) as proc:
        for j, (key, start, title) in enumerate(CASES, 1):
            m = next(r["clip"] for r in ledger if r["clip"][-9:-5] == key)
            examples.append(
                {"clip": m, "start": start, "end": start + 44, "title": title}
            )
            block = [r for r in ledger if r["clip"] == m]
            base = rows(Path("runs/m3138") / f"M3138_{m}.csv")
            pred = rows(DEST / f"context-{m}.csv")
            path = next(Path("data").glob(f"*/{m}.mp4"))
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
                    category = (
                        "DESARROLLO" if r["split"] == "dev" else "INTERVALO NUEVO"
                    )
                    label(
                        out,
                        f"M3.13.9   /   {category}     {j:02} de 08",
                        16,
                        38,
                        CYAN,
                        0.76,
                    )
                    label(out, f"Clip {key} s    /    cuadro {i}", 850, 38, WHITE, 0.65)
                    label(out, title, 16, 82, WHITE, 0.86)
                    est = r["state"] == "estimated"
                    color = (43, 191, 255) if est else GREEN
                    source = {
                        "estimated": "Estimada",
                        "visual": "Visual",
                        "unresolved": "Sin marca",
                    }[r["state"]]
                    label(out, source, 1020, 82, color, 0.65)
                    out[103:601, 12:636] = panel(
                        im, g, point(base[i]), r["base"], PINK, "M3.13.8"
                    )
                    out[103:601, 644:1268] = panel(
                        im, g, point(pred[i]), r["context"], color, "M3.13.9"
                    )
                    label(
                        out,
                        "Celeste = referencia     /     Verde = visual     /     Ambar = estimacion entre dos observaciones",
                        18,
                        647,
                        CYAN,
                        0.66,
                    )
                    label(
                        out,
                        "SoccerTrack   /   Scott et al. (2022)   /   Kaggle v6      |      Recorte de revision      |      Velocidad 0,4x",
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
