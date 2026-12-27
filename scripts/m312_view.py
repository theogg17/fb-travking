"""Qualitative replay, selected after scoring. The cyan ring comes from Kaggle."""

import json
import subprocess
import sys
from pathlib import Path

import av
import cv2
import numpy as np

from scripts.m312_score import FILES, OUT, point, reference, rows, write

CYAN = (246, 208, 59)
GREEN = (122, 228, 57)
PINK = (151, 106, 255)
WHITE = (240, 241, 235)
GREY = (182, 172, 151)


def label(im, s, x, y, col=WHITE, size=0.62):
    cv2.putText(im, s, (x, y), cv2.FONT_HERSHEY_DUPLEX, size, col, 1, cv2.LINE_AA)


def choose(block):
    # one 2 s window per clip, favor differences, plus a 1 s window with misses
    gain = np.array([(r["new"] == "hit") - (r["old"] == "hit") for r in block])
    hit = np.array([r["new"] == "hit" for r in block], int)
    a = int(np.argmax(np.convolve(gain * 100 + hit, np.ones(50), "valid")))
    wrong = np.array([r["new"] == "wrong" for r in block], int)
    cost = np.convolve(hit * 26 - wrong, np.ones(25), "valid")
    cost[max(0, a - 24) : a + 50] = 1000
    b = int(np.argmin(cost))
    return [
        (a, 50, "MEJOR BALANCE" if hit.any() else "SIN ACIERTOS"),
        (b, 25, "DIFICULTAD"),
    ]


def render(im, p, g, d, t, m, j, kind, summary):
    out = np.full((720, 1280, 3), (30, 23, 15), np.uint8)
    label(out, "M3.12    /    PRUEBA EXTERNA", 26, 39, CYAN, 0.73)
    label(
        out,
        f"{j:02}/06     Inicio del clip   {int(m[-9:-5])} s       Cuadro   {t:03}",
        724,
        39,
    )
    label(out, kind, 26, 78, WHITE, 0.68)
    label(
        out,
        f"Aciertos en 750 cuadros      M3.9   {summary['old_hit']}      M3.11   {summary['new_hit']}",
        460,
        78,
    )
    a, b = map(round, g)
    left = min(max(0, a - 320), 3456)
    top = min(max(0, b - 115), 850)
    wide = cv2.resize(im[top : top + 230, left : left + 640], (1280, 460))
    cv2.circle(wide, ((a - left) * 2, (b - top) * 2), int(d + 12), CYAN, 2, cv2.LINE_AA)
    cv2.line(
        wide,
        ((a - left) * 2, (b - top) * 2 - 44),
        ((a - left) * 2, (b - top) * 2 - 29),
        CYAN,
        2,
    )
    for k, name, color, x in [("m39_", "M3.9", PINK, 28), ("", "M3.11", GREEN, 653)]:
        pt = point(p, k)
        desc = "sin marca visual"
        if np.isfinite(pt).all():
            delta = np.linalg.norm(pt - g) / d
            u, v = np.rint((pt - [left, top]) * 2).astype(int)
            desc = "acierto" if delta <= 1 else "desvio"
            if 0 <= u < 1280 and 0 <= v < 460:
                cv2.circle(wide, (u, v), 7 if k else 11, color, 2, cv2.LINE_AA)
            else:
                desc += " fuera del recorte"
        label(out, name + "    " + desc, x, 608, color, 0.75)
    out[105:565] = wide
    label(
        out,
        "Celeste   referencia de SoccerTrack     /     El recorte sigue la anotacion externa.",
        28,
        655,
        CYAN,
    )
    label(
        out,
        "Scott et al. (2022)    |    SoccerTrack, Kaggle v6    |    Recortes a 0,4x    |    Ejemplos seleccionados",
        28,
        696,
        GREY,
        0.54,
    )
    return out


def run(work, dest):
    results = json.loads((OUT / "results.json").read_text())
    records = rows(OUT / "frames.csv")
    grid = []
    examples = []
    dest.mkdir(exist_ok=True, parents=True)
    cmd = [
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
        "18",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(dest / "M312_Validacion.mp4"),
    ]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
        for j, m in enumerate(FILES, 1):
            pred = rows(OUT / f"M311_{m}.csv")
            refs = list(reference(m))
            segments = choose([r for r in records if r["clip"] == m])
            keep = {i for start, n, _ in segments for i in range(start, start + n)}
            samples = list(range(75, 750, 150))
            crops = []
            images = {}
            with av.open(str(work / m / "data" / (m + ".mp4"))) as c:
                s = c.streams.video[0]
                s.cctx.thread_count = 3
                for i, f in enumerate(c.decode(s)):
                    if i not in keep and i not in samples:
                        continue
                    g, d = refs[i]
                    im = f.to_ndarray(format="bgr24")
                    if i in samples:
                        x, y = map(round, g)
                        a = cv2.resize(im[y - 34 : y + 34, x - 40 : x + 40], (240, 204))
                        cv2.circle(
                            a, (120, 102), round(d * 1.5 + 9), CYAN, 1, cv2.LINE_AA
                        )
                        a[:26] = (30, 23, 15)
                        label(a, f"{m[-9:-5]} s   /   f {i}", 9, 19, CYAN, 0.5)
                        crops.append(a)
                    if i in keep:
                        kind = next(
                            k for start, n, k in segments if start <= i < start + n
                        )
                        images[i] = render(im, pred[i], g, d, i, m, j, kind, results[m])
            grid.append(np.hstack(crops))
            for start, n, k in segments:
                examples.append(
                    {"clip": m, "start": start, "end": start + n - 1, "selection": k}
                )
                for i in range(start, start + n):
                    proc.stdin.write(images[i].tobytes())
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError("video")
    write(OUT / "examples.csv", examples)
    if not cv2.imwrite(str(OUT / "audit.jpg"), np.vstack(grid)):
        raise RuntimeError("grid")


if __name__ == "__main__":
    run(Path(sys.argv[1]), Path(sys.argv[2]))
