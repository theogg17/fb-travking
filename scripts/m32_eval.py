"""Evaluate continuous windows on the same clock. A wrong visible prediction is FP and FN."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from scripts.check117092 import digest
from scripts.m3_clock import audit
from scripts.m32_sample import check_windows, final_windows, windows

REF = Path("docs/m32-reference.csv")
BASE = "31bf761c3856329ba199fe3192ba6a55d5704776e8a50762768825b7531661c1"


def read_track(f):
    audit(f, Path("docs/m25-clock.json"))
    with f.open() as stream:
        return np.array(
            [
                [float(r[k] or "nan") for k in ["x_px", "y_px"]]
                for r in csv.DictReader(stream)
            ]
        )


def reference(f):
    with f.open() as stream:
        rows = list(csv.DictReader(stream))
    group = rows[0]["group"] if rows else ""
    selection = {"check": check_windows, "final": final_windows}.get(group, windows)
    expected = [
        (i, g, t + j) for i, (t, g) in enumerate(selection()) for j in range(20)
    ]
    if [(int(r["window"]), r["group"], int(r["frame"])) for r in rows] != expected:
        raise ValueError("Reference must cover every window in order")
    for r in rows:
        raw = [r[k] for k in ("x_px", "y_px", "diameter_px")]
        if r["state"] == "visible":
            x, y, d = map(float, raw)
            if not (0 <= x < 3840 and 0 <= y < 1906 and 0 < d < 100):
                raise ValueError("Bad reference")
        elif r["state"] not in ("uncertain", "hidden", "outside") or any(raw):
            raise ValueError("Bad state")
    return rows


def score(rows, xy):
    visible = hits = wrong = negative = false = unknown = 0
    errors = []
    gaps = []
    recover = []
    run = 0
    last = -2
    for r in rows:
        t = int(r["frame"])
        pred = xy[t]
        emit = np.isfinite(pred).all()
        if t != last + 1 or r["state"] != "visible":
            if run:
                gaps.append(run)
            run = 0
        last = t
        if r["state"] == "uncertain":
            unknown += 1
            continue
        if r["state"] != "visible":
            negative += 1
            false += int(emit)
            continue
        visible += 1
        d = np.hypot(pred[0] - float(r["x_px"]), pred[1] - float(r["y_px"]))
        if emit and d <= float(r["diameter_px"]):
            hits += 1
            errors.append(float(d))
            if run:
                gaps.append(run)
                recover.append(run)
            run = 0
        else:
            run += 1
            wrong += int(emit)
    if run:
        gaps.append(run)
    emitted = hits + wrong + false
    return {
        "visible": visible,
        "uncertain": unknown,
        "negative": negative,
        "hits": hits,
        "wrong": wrong,
        "abstained_visible": visible - hits - wrong,
        "false_on_negative": false,
        "precision": round(hits / emitted, 4) if emitted else None,
        "recall": round(hits / visible, 4) if visible else None,
        "f1": round(2 * hits / (visible + emitted), 4) if visible + emitted else None,
        "false_frames_per_negative_minute": round(1500 * false / negative, 2)
        if negative
        else None,
        "median_hit_error_px": round(float(np.median(errors)), 2) if errors else None,
        "max_missed_visible_run": max(gaps, default=0),
        "recovered_runs": len(recover),
        "median_recovery_ms": float(np.median(recover) * 40) if recover else None,
    }


def report(f, tracks):
    rows = reference(f)
    result = {"reference_sha256": digest(f), "methods": {}}
    for name, track in tracks.items():
        xy = read_track(track)
        summary = {
            g: score([r for r in rows if r["group"] == g], xy)
            for g in sorted({r["group"] for r in rows})
            if len(rows) > 200
        }
        summary["all"] = score(rows, xy)
        summary["per_window"] = [
            score(rows[i : i + 20], xy)["hits"] for i in range(0, len(rows), 20)
        ]
        summary["proposals"] = int(np.isfinite(xy[:, 0]).sum())
        summary["sha256"] = digest(track)
        result["methods"][name] = summary
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("baseline", type=Path)
    p.add_argument("variants", nargs="*", type=Path)
    p.add_argument("--reference", type=Path, default=REF)
    a = p.parse_args()
    if digest(a.baseline) != BASE:
        raise ValueError("Expected frozen M3.1 output")
    tracks = {"m31": a.baseline, **{v.stem: v for v in a.variants}}
    if len(tracks) != 1 + len(a.variants):
        raise ValueError("Duplicate variant")
    print(json.dumps(report(a.reference, tracks), indent=2, allow_nan=False))
