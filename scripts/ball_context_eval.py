"""Post-hoc evaluation only. Labels never enter ball_context.run."""

import json
from pathlib import Path

import numpy as np

from scripts.ball_context import MATCH, ROOT
from scripts.m3_track import load_inputs
from scripts.m35_report import groups, score


def occlusion(rows, players, lag):
    # Oracle start with four known centers. No intermediate ball points.
    seq = {int(r["frame"]): r for r in rows if r["state"] == "visible"}

    def xy(t):
        return np.array([seq[t]["x_px"], seq[t]["y_px"]], float)

    def feet(t):
        result = {}
        for d in players[t]["detections"]:
            if d["role"] in ("player", "goalkeeper"):
                x, y, u, v = d["xyxy_px"]
                result[d["track_id"]] = (np.array([(x + u) / 2, v]), v - y)
        return result

    out = []
    for t, r in seq.items():
        target = t + lag
        if not all(
            k in seq
            and seq[k]["group"] == r["group"]
            and seq[k]["window"] == r["window"]
            for k in [t - 3, t - 2, t - 1, target]
        ):
            continue
        a = xy(t)
        end = xy(target)
        d = float(seq[target]["diameter_px"])
        travel = (a - xy(t - 3)) / 3
        coast = a + lag * travel
        before, after = feet(t), feet(target)
        early = feet(t - 3)
        if not before:
            continue
        key = min(before, key=lambda k: np.linalg.norm(before[k][0] - a) / before[k][1])
        pos, h = before[key]
        if key not in after or key not in early or np.linalg.norm(pos - a) > 0.6 * h:
            continue
        carry = a + after[key][0] - pos
        drift = np.linalg.norm((a - pos) - (xy(t - 3) - early[key][0]))
        follow = drift < 0.18 * h
        estimates = [a, coast, carry, carry if follow else coast]
        out.append([float(follow), *[np.linalg.norm(p - end) / d for p in estimates]])
    arr = np.asarray(out)

    def stats(a):
        return (
            {
                "n": len(a),
                "within_one_diameter": (a[:, 1:] <= 1).sum(0).tolist(),
                "median_diameters": np.median(a[:, 1:], axis=0).round(2).tolist(),
            }
            if len(a)
            else {"n": 0}
        )

    if not out:
        return {"n": 0}
    return {
        "all": stats(arr),
        "stable_offset": stats(arr[arr[:, 0] == 1]),
        "changing_offset": stats(arr[arr[:, 0] == 0]),
    }


def report():
    z = np.load(ROOT / "ablation.npz")
    if not np.array_equal(
        z["base"], np.load("runs/m35/tracks-117092.npz")["selected"], equal_nan=True
    ):
        raise ValueError("Baseline mismatch")
    rows = [r for g in groups(MATCH) for r in g]
    methods = {}
    for key in (
        "base",
        "near",
        "density",
        "runs",
        "block",
        "static",
        "mix",
        "shift",
        "shift_runs",
        "center",
    ):
        d = score(rows, z[key])
        methods[key] = {
            k: d[k]
            for k in (
                "visible",
                "hits",
                "wrong",
                "abstained_visible",
                "precision",
                "recall",
                "f1",
            )
        }
        methods[key]["forced_hits"] = score(rows, z[key + "_rank"])["hits"]
        methods[key]["group_hits"] = [score(g, z[key])["hits"] for g in groups(MATCH)]
    _, _, people = load_inputs(
        Path("runs/m3"), Path("runs/m22-one-review/tracks.jsonl")
    )
    return {
        "clip": MATCH,
        "methods": methods,
        "order": ["last", "constant_velocity", "player_displacement", "stable_switch"],
        "occlusion": {str(k): occlusion(rows, people, k) for k in [5, 10]},
    }


if __name__ == "__main__":
    print(json.dumps(report(), indent=2))
