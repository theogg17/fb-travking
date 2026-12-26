"""Post hoc candidate availability. References never enter ranking."""

import json
from pathlib import Path

import numpy as np

from scripts.m32_eval import read_track, reference
from scripts.m33_temporal import load_inputs, rank, shortlist


def diagnose():
    a, b, people = load_inputs(
        Path("runs/m3"), Path("runs/m22-one-review/tracks.jsonl")
    )
    xy, _ = shortlist(a, b, rank(a, b, people))
    pred = read_track(Path("runs/m33freeze/refined12.csv"))
    results = {}
    for part in ("reference", "check", "final"):
        rows = reference(Path(f"docs/m32-{part}.csv"))
        v = [r for r in rows if r["state"] == "visible"]
        t = np.array([int(r["frame"]) for r in v])
        p = np.array([[r["x_px"], r["y_px"]] for r in v], float)
        d = np.array([r["diameter_px"] for r in v], float)

        def near(z, t=t, p=p, d=d):
            return (
                np.linalg.norm(z[t, :, :2] - p[:, None, :], axis=-1) <= d[:, None]
            ).any(1)

        raw = near(a) | near(b)
        kept = near(xy)
        hit = near(pred[:, None, :])
        if (hit & ~kept).any() or (kept & ~raw).any():
            raise ValueError("Candidate mismatch")
        results[part] = {
            "visible": len(t),
            "raw": int(raw.sum()),
            "shortlist": int(kept.sum()),
            "refined12": int(hit.sum()),
        }
    return results


if __name__ == "__main__":
    print(json.dumps(diagnose(), indent=2))
