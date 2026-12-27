"""Evaluate frozen variants, verify provenance and export review queues."""

import csv
import json
from collections import Counter

import numpy as np

from scripts.m37_report import MATCHES, refs, score
from scripts.m39_export import intervals
from scripts.m39_review import ROOT, conflicts, inputs, load, norm, point


def evaluate(m, jumps, labeled=None):
    orig, b, air = load(m)
    z = np.load(ROOT / f"review-{m}.npz")
    y = z["selected"]
    np.testing.assert_equal(z["base"], b)
    np.testing.assert_equal(y[air], b[air])
    with (ROOT / f"M39_{m}.csv").open() as f:
        rows = list(csv.DictReader(f))
    np.testing.assert_equal(y, np.array([point(r) for r in rows]))
    pool = inputs(m)[-1]
    for i, (r, old) in enumerate(zip(rows, orig, strict=True)):
        if any(r[k] != old[k] for k in ("frame", "ms", "pts", "time_base")):
            raise ValueError("Clock")
        if air[i] and any(r[k] != old[k] for k in old):
            raise ValueError("Air changed")
        if any(r["previous_" + k] != old[k] for k in ("x_px", "y_px", "source")):
            raise ValueError("History")
        if r["decision"] == "replace" and not (pool[i] == y[i]).all(1).any():
            raise ValueError("Invented observation")
        if r["decision"] == "withdraw" and any(
            r[k]
            for k in (
                "x_px",
                "y_px",
                "estimated_x_px",
                "estimated_y_px",
                "source",
                "actor_slot",
                "turn",
            )
        ):
            raise ValueError("Stale annotation")
        if (
            bool(r["x_px"]) != bool(r["y_px"])
            or bool(r["source"]) != bool(r["x_px"])
            or bool(r["estimated_x_px"]) != bool(r["estimated_y_px"])
            or (r["x_px"] and r["estimated_x_px"])
        ):
            raise ValueError("Invalid evidence")
    for i, j in conflicts(y):
        jumps.writerow(
            [m, i, j, round(norm(y[i] - y[j]) / (j - i), 2), int(air[i] or air[j])]
        )
    candidate = np.where(z["watch"][:, None], np.nan, y)
    if labeled is None:
        labeled = refs(m)
    metrics = {}
    for key, a in [
        ("m38", b),
        ("permissive", z["raw"]),
        ("trajectory", z["trajectory"]),
        ("broad", candidate),
        ("m39", y),
    ]:
        r = score(labeled, a)
        metrics[key] = {
            k: r[k]
            for k in ("hits", "wrong", "abstained_visible", "precision", "recall")
        }
        metrics[key].update(
            proposals=int(np.isfinite(a[:, 0]).sum()),
            jumps=len(conflicts(a)),
            new_jumps=len(set(conflicts(a)) - set(conflicts(b))),
        )
    transitions = Counter()
    for r in labeled:
        if r["state"] != "visible":
            continue
        i = int(r["frame"])

        def label(a, i=i, r=r):
            if not np.isfinite(a[i, 0]):
                return "empty"
            return (
                "hit" if norm(a[i] - point(r)) <= float(r["diameter_px"]) else "error"
            )

        transitions[label(b) + "_to_" + label(y)] += 1
    return {
        "frames": len(y),
        "protected": int(sum(air)),
        "scores": metrics,
        "actions": dict(Counter(r["decision"] for r in rows)),
        "visible": dict(transitions),
    }


def run():
    ROOT.mkdir(exist_ok=True, parents=True)
    with (ROOT / "intervals.csv").open("w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["match", "first", "last", "observations", "reason"])
        for m in MATCHES:
            w.writerows(intervals(m))
    with (ROOT / "jumps.csv").open("w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["match", "from_frame", "to_frame", "px_per_frame", "air_endpoint"])
        return {m: evaluate(m, w) for m in MATCHES}


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, allow_nan=False))
