"""Separate regression, development and directed examples. No scores used by inference."""

import json
from collections import Counter
from itertools import groupby

import numpy as np

from scripts.m37_report import MATCHES as PREVIOUS
from scripts.m37_report import refs
from scripts.m38_agents import norm
from scripts.m39_review import conflicts
from scripts.m310_report import MATCHES as GRID
from scripts.m310_report import classify, digest, point, reference, rows, write
from scripts.m311_paths import ROOT

MATCHES = GRID + PREVIOUS
ARMS = ("base", "raw", "fill", "linked", "selected")


def evaluate(ref, tracks):
    visible = [r for r in ref if r["state"] == "visible"]
    out = {}
    for key, a in tracks.items():
        labels = Counter(classify(r, a[int(r["frame"])]) for r in visible)
        close = sum(
            int(norm(a[int(r["frame"])] - point(r)) <= float(r["diameter_px"]) / 2)
            for r in visible
        )
        out[key] = {
            "hits": labels["hit"],
            "wrong": labels["wrong"],
            "empty": labels["empty"],
            "half_hits": close,
        }
    return out


def run():
    summary = {}
    windows = []
    changes = []
    for m in MATCHES:
        file = ROOT / f"M311_{m}.csv"
        pred = rows(file)
        with np.load(ROOT / f"arms-{m}.npz") as z:
            tracks = {k: z[k] for k in ARMS}
        base = tracks["base"]
        y = tracks["selected"]
        np.testing.assert_equal(y, np.array([point(r) for r in pred]))
        np.testing.assert_equal(base, np.array([point(r, "m39_") for r in pred]))
        labels = reference(m) if m in GRID else refs(m)
        visible = [r for r in labels if r["state"] == "visible"]
        transitions = Counter()
        for r in visible:
            i = int(r["frame"])
            transitions[classify(r, base[i]) + "_to_" + classify(r, y[i])] += 1
        if m in GRID:
            for w, g in groupby(labels, key=lambda r: r["window"]):
                group = list(g)
                scores = evaluate(group, tracks)
                windows.append(
                    {
                        "match": m,
                        "window": w,
                        "situation": group[0]["situation"],
                        "before": scores["base"]["hits"],
                        **scores["selected"],
                    }
                )
        for action, g in groupby(pred, key=lambda r: (r["decision"], r["reason"])):
            segment = list(g)
            if action[0] != "keep":
                changes.append(
                    {
                        "match": m,
                        "start": segment[0]["frame"],
                        "end": segment[-1]["frame"],
                        "decision": action[0],
                        "reason": action[1],
                    }
                )
        summary[m] = {
            "frames": len(y),
            "visible": len(visible),
            "unknown": len(labels) - len(visible),
            "scores": evaluate(labels, tracks),
            "transitions": dict(transitions),
            "event": evaluate(reference(m, True), tracks)
            if m in GRID and reference(m, True)
            else None,
            "jumps_before": len(conflicts(base)),
            "jumps_after": len(conflicts(y)),
            "new_jumps": len(set(conflicts(y)) - set(conflicts(base))),
            "actions": dict(Counter(r["decision"] for r in pred)),
            "observations": int(np.isfinite(y[:, 0]).sum()),
            "estimates": sum(bool(r["estimated_x_px"]) for r in pred),
            "sha256": digest(file),
        }
    totals = {}
    for label, group in [("grid", GRID), ("previous", PREVIOUS)]:
        totals[label] = {
            k: dict(sum((Counter(summary[m]["scores"][k]) for m in group), Counter()))
            for k in ARMS
        }
        for k in ARMS:
            totals[label][k].setdefault("wrong", 0)
    write(ROOT / "windows.csv", windows)
    write(ROOT / "changes.csv", changes)
    (ROOT / "results.json").write_text(
        json.dumps({"totals": totals, "matches": summary}, indent=2, allow_nan=False)
        + "\n"
    )
    print(totals)
    for m, v in summary.items():
        print(m, v["transitions"], v["actions"], v["jumps_before"], v["jumps_after"])
    print(sum(v["frames"] for v in summary.values()))


if __name__ == "__main__":
    run()
