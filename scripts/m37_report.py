"""Score observed positions only. The selected method is fixed before the reserve run."""

import csv
import functools
import json
import operator
from collections import Counter
from pathlib import Path

import numpy as np

from scripts.m36_report import digest, groups, score
from scripts.m37_sky import extent
from scripts.m37_track import ROOT, export

MATCHES = ("117092", "117093", "132877", "128057", "118577")
KEY = "motion"
# Targeted checks, chosen after seeing candidate tracks. Never add to the benchmark.
AIR = {
    "117093": [
        (55, 2252, 210),
        (59, 2170, 155),
        (62, 2110, 116),
        (66, 2028, 65),
        (70, 1946, 18),
    ],
    "128057": [
        (1077, 2566, 146),
        (1086, 2465, 105),
        (1096, 2352, 87),
        (1106, 2247, 98),
        (1115, 2151, 129),
    ],
    "132877": [
        (1263, 2572, 149),
        (1274, 2639, 96),
        (1286, 2709, 81),
        (1298, 2769, 111),
        (1309, 2818, 179),
    ],
    "117092": [
        (1793, 3030, 693),
        (1809, 2978, 535),
        (1824, 2911, 480),
        (1840, 2819, 515),
        (1856, 2706, 651),
    ],
}


def refs(m):
    if m != "118577":
        return functools.reduce(operator.iadd, groups(m), [])
    p = Path("docs/m37-validation.csv")
    if digest(p) != "c7bff5276d4ca8822ea62839d34de0c126c147d4b43c9dab508c5b2d91de8c0e":
        raise ValueError("Validation changed")
    with p.open() as f:
        return list(csv.DictReader(f))


def evaluate(m):
    z = np.load(ROOT / f"arms-{m}.npz")
    y, state, est = export(m, KEY)
    if np.any(np.isfinite(y[:, 0]) & np.isfinite(est[:, 0])):
        raise ValueError("Mixed evidence")
    rows = refs(m)
    arms = {k: z[k] for k in ("m35", "m36", "guard", "motion", "neural", "fusion")}
    arms["m37"] = y
    metrics = {}
    for k, a in arms.items():
        r = score(rows, a)
        metrics[k] = {
            i: r[i]
            for i in (
                "hits",
                "wrong",
                "abstained_visible",
                "false_on_negative",
                "precision",
                "recall",
                "f1",
            )
        }
    result = {
        "visible": r["visible"],
        "uncertain": r["uncertain"],
        "negative": r["negative"],
        "scores": metrics,
        "states": dict(Counter(state.tolist())),
        "frames": len(y),
    }
    if m in AIR:
        t, x, v = np.array(AIR[m]).T
        pts = np.c_[x, v]
        result["targeted_only"] = {
            "outside": int((~extent(m)[v, x]).sum()),
            "samples": len(t),
        }
        for k, a in [
            ("m36", z["m36"]),
            ("m37", y),
            ("with_estimates", np.where(np.isfinite(y), y, est)),
        ]:
            result["targeted_only"][k] = int(
                (np.linalg.norm(a[t] - pts, axis=1) <= 8).sum()
            )
    if m == "128057":
        result["boot"] = score([r for r in rows if 5845 <= int(r["frame"]) <= 5855], y)
    return result


if __name__ == "__main__":
    print(json.dumps({m: evaluate(m) for m in MATCHES}, indent=2, allow_nan=False))
