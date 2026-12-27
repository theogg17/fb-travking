"""Longest wrong streaks and signal summaries. Descriptive analysis only."""

import sys
from itertools import groupby
from pathlib import Path

import av
import cv2
import numpy as np

from scripts.m312_score import FILES, OUT, point, rows, write
from scripts.m312_view import CYAN, GREEN, label


def run(work):
    frames = rows(OUT / "frames.csv")
    signal = rows(OUT / "signal.csv")
    for r, s in zip(frames, signal, strict=True):
        if (r["clip"], r["frame"]) != (s["clip"], s["frame"]):
            raise ValueError("signal alignment")
        r.update(s)
    gallery = []
    stats = []
    for m in FILES:
        block = [r for r in frames if r["clip"] == m]
        pred = rows(OUT / f"M311_{m}.csv")
        errors = [
            list(g) for k, g in groupby(block, lambda r: r["new"]) if k == "wrong"
        ]
        if not errors:
            continue
        longest = max(errors, key=len)
        r = longest[len(longest) // 2]
        i = int(r["frame"])
        with av.open(str(work / m / "data" / (m + ".mp4"))) as c:
            s = c.streams.video[0]
            s.cctx.thread_count = 3
            c.seek(i * 3600, stream=s)
            im = next(f for f in c.decode(s) if f.pts == i * 3600).to_ndarray(
                format="bgr24"
            )
        tile = np.full((173, 816, 3), (30, 23, 15), np.uint8)
        label(tile, f"{m[-9:-5]} s", 12, 46)
        label(tile, f"f {i}", 12, 80)
        label(tile, f"{len(longest) / 25:.2f} s de error", 12, 121, size=0.53)
        for j, ((x, y), col, name) in enumerate(
            [
                ((float(r["x"]), float(r["y"])), CYAN, "Referencia"),
                (point(pred[i]), GREEN, "M3.11"),
            ]
        ):
            x, y = round(x), round(y)
            u = 202 + 306 * j
            tile[30:170, u : u + 300] = cv2.resize(
                im[y - 35 : y + 35, x - 75 : x + 75], (300, 140)
            )
            cv2.circle(tile, (u + 150, 100), 17, col, 1, cv2.LINE_AA)
            label(tile, name, u, 21, col, 0.5)
        gallery.append(tile)
    if gallery:
        cv2.imwrite(str(OUT / "errors.jpg"), np.vstack(gallery))
    for name, data in [(m, [r for r in frames if r["clip"] == m]) for m in FILES] + [
        ("total", frames),
        ("small", [r for r in frames if float(r["diameter"]) < 6]),
        ("large", [r for r in frames if float(r["diameter"]) >= 6]),
    ]:
        stats.append(
            {
                "group": name,
                "frames": len(data),
                "hit": sum(r["new"] == "hit" for r in data),
                "eligible": sum(r["eligible"] == "True" for r in data),
                **{
                    k: round(float(np.median([float(r[k]) for r in data])), 2)
                    for k in ("diameter", "native", "adapted")
                },
            }
        )
    write(OUT / "signal_summary.csv", stats)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
