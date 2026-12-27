"""Evaluation after selection, including the first failure in the supplemental path."""

import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np

from scripts.m35_report import digest, score
from scripts.m35_report import groups as prior
from scripts.m36_track import DEV, ROOT, TEST, inputs


def groups(m):
    if m != TEST:
        return prior(m)
    path = Path("docs/m36-validation.csv")
    if (
        digest(path)
        != "1d11b17aef44ae3955c3deda3d421ec35ce8de4395a965f7e80ce448637a9251"
    ):
        raise ValueError("Reference changed")
    with path.open() as f:
        rows = list(csv.DictReader(f))
    if [(int(r["frame"]), int(r["window"])) for r in rows] != [
        (145 + i * 150 + j, i) for i in range(39) for j in range(11)
    ]:
        raise ValueError("Clock")
    return [rows]


def evaluate(m, w):
    z = np.load(ROOT / f"tracks-{m}.npz")
    y = z["selected"]
    b = z["m35"]
    known = np.isfinite(b[:, 0])
    if not np.array_equal(y[known], b[known]):
        raise ValueError("Changed M35")
    x, _, _, _, _, pool = inputs(m)
    p = np.load(ROOT / f"pred-{m}.npz")
    prob = (p["visual"] + p["sequence"]) / 2
    allrows = []
    totals = Counter()
    nwin = wins = before = 0
    for g in groups(m):
        allrows.extend(g)
        for i in sorted({int(r["window"]) for r in g}):
            rows = [r for r in g if int(r["window"]) == i]
            a = score(rows, y)
            old = score(rows, b)
            counts = Counter()
            for r in rows:
                if r["state"] != "visible":
                    continue
                t = int(r["frame"])
                center = np.array([r["x_px"], r["y_px"]], float)
                d = float(r["diameter_px"])
                if np.linalg.norm(y[t] - center) <= d:
                    continue
                nearby = np.linalg.norm(pool[t] - center, axis=1) <= d
                initial = nearby[: x.shape[1]]
                if known[t]:
                    reason = "base_error"
                elif not nearby.any():
                    reason = "missing"
                elif m == "117092":
                    reason = "disabled"
                elif not initial.any():
                    reason = "reserve_only"
                elif prob[t, initial].max() < 0.045:
                    reason = "weak"
                elif np.linalg.norm(z["raw"][t] - center) <= d:
                    reason = "merge"
                else:
                    reason = "other"
                counts[reason] += 1
            if sum(counts.values()) + a["hits"] != a["visible"]:
                raise ValueError("Accounting")
            totals.update(counts)
            wins += int(a["hits"] > 0)
            before += int(old["hits"] > 0)
            nwin += int(a["visible"] > 0)
            w.writerow(
                [
                    m,
                    rows[0]["group"],
                    i,
                    int(rows[0]["frame"]) * 40,
                    a["visible"],
                    old["hits"],
                    a["hits"],
                    a["wrong"],
                    a["abstained_visible"],
                    *[counts[k] for k in REASONS],
                ]
            )
    return {
        "sha256": digest(ROOT / f"M36_{m}.csv"),
        "sources": dict(Counter(z["source"].tolist())),
        "visible_windows": nwin,
        "m35_windows_hit": before,
        "selected_windows_hit": wins,
        "misses": dict(totals),
        "methods": {
            k: {
                a: v
                for a, v in score(allrows, z[k]).items()
                if a
                in (
                    "visible",
                    "uncertain",
                    "hits",
                    "wrong",
                    "abstained_visible",
                    "precision",
                    "recall",
                    "f1",
                )
            }
            for k in z.files
            if k not in ("source", "raw")
        },
    }


REASONS = [
    "base_error",
    "missing",
    "disabled",
    "reserve_only",
    "weak",
    "merge",
    "other",
]
if __name__ == "__main__":
    with (ROOT / "windows.csv").open("w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(
            [
                "match",
                "group",
                "window",
                "ms",
                "visible",
                "m35_hits",
                "hits",
                "wrong",
                "unresolved",
            ]
            + REASONS
        )
        print(json.dumps({m: evaluate(m, w) for m in (*DEV, TEST)}, indent=2))
