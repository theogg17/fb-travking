"""Attribute misses by window. Uses labels only after prediction."""

import csv
from pathlib import Path

import numpy as np

from scripts.m35_report import groups, hits, score
from scripts.m35_track import MATCHES, ROOT, inputs


def report(path):
    with path.open("w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(
            [
                "match",
                "group",
                "window",
                "start_ms",
                "visible",
                "uncertain",
                "original28",
                "union92",
                "pool348",
                "m34_hits",
                "selected_hits",
                "wrong",
                "unresolved",
                "missing_in_pool",
                "present_but_missed",
            ]
        )
        for m in MATCHES:
            x, b, _, _, _, pool = inputs(m)
            y = np.load(ROOT / f"tracks-{m}.npz")["selected"]
            for g in groups(m):
                for i in sorted({int(r["window"]) for r in g}):
                    rows = [r for r in g if int(r["window"]) == i]
                    a = score(rows, y)
                    possible = hits(rows, pool)
                    if possible < a["hits"]:
                        raise ValueError("Not an observed point")
                    w.writerow(
                        [
                            m,
                            rows[0]["group"],
                            i,
                            40 * int(rows[0]["frame"]),
                            a["visible"],
                            a["uncertain"],
                            hits(rows, x),
                            hits(rows, pool[:, :92]),
                            possible,
                            score(rows, b)["hits"],
                            a["hits"],
                            a["wrong"],
                            a["abstained_visible"],
                            a["visible"] - possible,
                            possible - a["hits"],
                        ]
                    )


if __name__ == "__main__":
    report(Path("runs/m35/diagnostics.csv"))
