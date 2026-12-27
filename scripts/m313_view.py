"""Selected replays, never used for fitting or scoring."""

import subprocess
import sys
from pathlib import Path

import av
import cv2
import numpy as np

from scripts.m312_score import OUT, point, rows, write
from scripts.m312_view import CYAN, GREEN, GREY, PINK, WHITE, label
from scripts.m313_compare import oldpoint
from scripts.m313_native import DATA, EXTRA, FILES, PROJECT, ROOT


def windows(records):
    hit = np.array([r["new"] == "hit" for r in records], int)
    wrong = np.array([r["new"] == "wrong" for r in records], int)
    old = np.array([r["old"] == "hit" for r in records], int)
    a = int(np.argmax(np.convolve(hit * 40 - old, np.ones(32), "valid")))
    cost = np.convolve(wrong * 40 + old - hit, np.ones(20), "valid")
    cost[max(0, a - 19) : a + 32] = -1e6
    return [(a, 32, "RECUPERACION"), (int(np.argmax(cost)), 20, "DIFICULTAD")]


def panel(im, g, pt, status, color, method):
    h, w = im.shape[:2]
    left, top = np.clip(np.rint(g - [156, 110]).astype(int), 0, [w - 312, h - 220])
    crop = cv2.resize(im[top : top + 220, left : left + 312], (624, 440))
    x, y = np.rint((g - [left, top]) * 2).astype(int)
    cv2.circle(crop, (x, y), 23, CYAN, 2, cv2.LINE_AA)
    cv2.line(crop, (x, y - 53), (x, y - 31), CYAN, 2)
    desc = {"hit": "Acierto", "wrong": "Desvio", "empty": "Sin marca visual"}[status]
    if status != "empty":
        u, v = np.rint((pt - [left, top]) * 2).astype(int)
        if 12 <= u < 612 and 12 <= v < 428:
            cv2.circle(crop, (u, v), 13, color, 3, cv2.LINE_AA)
        else:
            desc += " fuera de vista"
            u, v = np.clip(np.rint(pt).astype(int), [50, 32], [w - 50, h - 32])
            crop[300:432, 412:616] = color
            crop[302:430, 414:614] = cv2.resize(
                im[v - 32 : v + 32, u - 50 : u + 50], (200, 128)
            )
            cv2.circle(crop, (514, 366), 14, color, 2)
    bar = np.full((498, 624, 3), (35, 26, 17), np.uint8)
    bar[:440] = crop
    label(bar, method, 17, 477, color, 0.75)
    label(bar, desc, 155, 477, WHITE, 0.7)
    return bar


def run(dest):
    dest.mkdir(exist_ok=True, parents=True)
    ledger = rows(ROOT / "paired.csv")
    examples = []
    grid = []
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
        str(dest / "M313_Comparacion.mp4"),
    ]
    with subprocess.Popen(args, stdin=subprocess.PIPE) as proc:
        for j, m in enumerate([*FILES, *EXTRA], 1):
            records = [r for r in ledger if r["clip"] == m]
            baseline = rows(
                (OUT if m in FILES else ROOT / "baseline") / f"M311_{m}.csv"
            )
            pred = rows(ROOT / f"M313_{m}.csv")
            path = (DATA if m in FILES else PROJECT / "data/m313") / (m + ".mp4")
            counts = [sum(r[k] == "hit" for r in records) for k in ("old", "new")]
            parts = windows(records)
            keep = {i: kind for a, n, kind in parts for i in range(a, a + n)}
            frames = {}
            with av.open(str(path)) as c:
                s = c.streams.video[0]
                s.cctx.thread_count = 3
                for i, f in enumerate(c.decode(s)):
                    if i not in keep:
                        continue
                    r = records[i]
                    im = f.to_ndarray(format="bgr24")
                    g = np.array([float(r[k]) for k in ("reference_x", "reference_y")])
                    out = np.full((720, 1280, 3), (27, 20, 12), np.uint8)
                    category = "DESARROLLO" if m in FILES else "CONTROL TEMPORAL"
                    label(
                        out,
                        f"M3.13   /   {category}     {j:02} de 09",
                        16,
                        38,
                        CYAN,
                        0.8,
                    )
                    label(
                        out,
                        f"{keep[i]}    /    {m[-9:-5]} s    /    cuadro {i}",
                        730,
                        38,
                        WHITE,
                        0.62,
                    )
                    label(
                        out,
                        f"Aciertos en 750 cuadros     {counts[0]}  de M3.11      /      {counts[1]}  de M3.13",
                        16,
                        82,
                        WHITE,
                        0.7,
                    )
                    out[103:601, 12:636] = panel(
                        im, g, oldpoint(baseline[i]), r["old"], PINK, "M3.11"
                    )
                    out[103:601, 644:1268] = panel(
                        im, g, point(pred[i]), r["new"], GREEN, "M3.13"
                    )
                    label(
                        out,
                        "El aro celeste y el encuadre siguen la referencia. El recuadro muestra marcas lejanas.",
                        18,
                        647,
                        CYAN,
                        0.68,
                    )
                    label(
                        out,
                        "SoccerTrack   /   Scott et al. (2022)   /   Kaggle v6      |      Solo marcas visuales      |      Velocidad 0,4x",
                        18,
                        694,
                        GREY,
                        0.59,
                    )
                    frames[i] = out
            for a, n, kind in parts:
                examples.append(
                    {"clip": m, "start": a, "end": a + n - 1, "selection": kind}
                )
                for i in range(a, a + n):
                    proc.stdin.write(frames[i].tobytes())
            grid.append(cv2.resize(frames[parts[0][0] + 16], (512, 288)))
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError("video")
    write(ROOT / "examples.csv", examples)
    cv2.imwrite(
        str(ROOT / "overview.jpg"),
        np.vstack([np.hstack(grid[k : k + 3]) for k in range(0, 9, 3)]),
    )


if __name__ == "__main__":
    run(Path(sys.argv[1]))
