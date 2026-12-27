"""Audit the middle of the longest visual disagreement in each control."""

from itertools import groupby

import av
import cv2
import numpy as np

from scripts.m312_score import point, rows
from scripts.m312_view import CYAN, GREEN, label
from scripts.m313_native import EXTRA, PROJECT, ROOT


def run():
    ledger = rows(ROOT / "control.csv")
    gallery = []
    for m in EXTRA:
        errors = [
            list(v)
            for k, v in groupby(
                [r for r in ledger if r["clip"] == m], lambda r: r["new"]
            )
            if k == "wrong"
        ]
        if not errors:
            continue
        seq = max(errors, key=len)
        r = seq[len(seq) // 2]
        t = int(r["frame"])
        q = point(rows(ROOT / f"M313_{m}.csv")[t])
        with av.open(str(PROJECT / "data/m313" / (m + ".mp4"))) as c:
            s = c.streams.video[0]
            s.cctx.thread_count = 3
            c.seek(int(t / 25 / s.time_base), stream=s)
            im = next(
                f for f in c.decode(s) if abs(f.time - t / 25) < 0.001
            ).to_ndarray(format="bgr24")
        a = np.full((290, 960, 3), (27, 20, 12), np.uint8)
        label(
            a,
            f"Clip {m[-9:-5]} s    /    Cuadro {t}    /    {len(seq)} cuadros de desvio consecutivos",
            12,
            26,
        )
        for x, (pt, col, txt) in enumerate(
            [([float(r["x"]), float(r["y"])], CYAN, "Referencia"), (q, GREEN, "M3.13")]
        ):
            u, v = np.clip(np.rint(pt).astype(int), [119, 54], [6381, 946])
            crop = cv2.resize(im[v - 54 : v + 54, u - 119 : u + 119], (476, 216))
            cv2.circle(crop, (238, 108), 23, col, 2, cv2.LINE_AA)
            a[68:284, 480 * x : 480 * x + 476] = crop
            label(a, txt, 12 + 480 * x, 56, col)
        gallery.append(a)
    if gallery:
        cv2.imwrite(str(ROOT / "errors.jpg"), np.vstack(gallery))


if __name__ == "__main__":
    run()
