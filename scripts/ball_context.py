"""Offline ablation on 117092. No output is used by the production tracker."""

from pathlib import Path

import numpy as np

from scripts.m3_track import load_inputs
from scripts.m33_temporal import decode
from scripts.m34_paths import methods
from scripts.m35_track import inputs, local
from scripts.pitch import Field, load, rays

ROOT = Path("runs/context")
MATCH = "117092"


def project(field, xy):
    a = xy.reshape(-1, 2)
    keep = (a[:, 0] > 0) & (rays(a, field.par)[:, 1] > 0.02)
    z = np.full(a.shape, np.nan)
    z[keep] = field(a[keep])
    z[((z < [-6, -6]) | (z > [111, 74])).any(1)] = np.nan
    return z.reshape(xy.shape)


def players(rows, field):
    # The track identifier is needed only across half a second.
    raw = np.zeros((len(rows), 32, 2))
    ids = np.full(raw.shape[:2], -1, int)
    for t, row in enumerate(rows):
        j = 0
        for d in row["detections"]:
            if d["role"] not in ("player", "goalkeeper"):
                continue
            u, v, r, b = d["xyxy_px"]
            raw[t, j] = [(u + r) / 2, b]
            ids[t, j] = d["track_id"]
            j += 1
    xy = project(field, raw)
    lag = 12
    same = (ids[lag:, :, None] == ids[:-lag, None, :]) & (ids[lag:, :, None] >= 0)
    past = xy[np.arange(len(rows) - lag)[:, None], same.argmax(2)]
    v = np.zeros_like(xy)
    v[lag:] = np.where(same.any(2)[:, :, None], xy[lag:] - past, 0)
    v[~np.isfinite(v).all(-1) | (np.linalg.norm(v, axis=-1) > 6)] = 0
    return xy, v


def context(ball, feet, v):
    delta = ball[:, :, None] - feet[:, None]
    dist = np.linalg.norm(delta, axis=-1)
    valid = np.isfinite(dist)
    d = np.where(valid, dist, 1e4)
    near = np.exp(-0.5 * (d.min(2) / 4) ** 2)
    # Count nearby players softly and reward approaching runs.
    weight = np.exp(-0.5 * (d / 12) ** 2)
    density = np.minimum(weight.sum(2) / 6, 1)
    alignment = (np.nan_to_num(delta) * v[:, None]).sum(-1) / np.maximum(d, 1)
    approach = (weight * np.clip(alignment / 2, -1, 1)).sum(2) / np.maximum(
        weight.sum(2), 2
    )
    # Coherent translation of the block, including runs away from the ball.
    count = np.isfinite(feet[:, :, 0]).sum(1)
    center = np.nansum(feet, axis=1) / np.maximum(count[:, None], 1)
    mean = v.sum(1) / np.maximum(count[:, None], 1)
    target = center + mean * 2
    block = np.exp(-0.5 * ((ball - target[:, None]) ** 2 / [22**2, 20**2]).sum(2))
    good = (count[:, None] >= 10) & np.isfinite(ball[:, :, 0])
    return np.stack(
        [np.where(good, q, 0.0) for q in (near, density, approach, block)], axis=2
    )


def run():
    ROOT.mkdir(exist_ok=True, parents=True)
    _, _, rows = load_inputs(Path("runs/m3"), Path("runs/m22-one-review/tracks.jsonl"))
    field = Field(load()[0])
    feet, v = players(rows, field)
    x, _, _, _, _, pool = inputs(MATCH)
    ball = project(field, x)

    def signals(shift):
        a, b = np.roll(feet, shift, axis=0), np.roll(v, shift, axis=0)
        return np.concatenate(
            [
                context(ball[k : k + 200], a[k : k + 200], b[k : k + 200])
                for k in range(0, len(rows), 200)
            ]
        )

    near, density, approach, block = signals(0).transpose(2, 0, 1)
    placebo = signals(750)
    with np.load("runs/m34/features-117092.npz") as z:
        if not np.array_equal(x, z["xy"]):
            raise ValueError("Wrong candidates")
        s, p = z["s"], z["prob"]
    _, q, _ = next(r for r in methods(x, s, p) if r[0] == "fusion_paths_27")

    def combined(a, b, c, d):
        return 0.35 * a + 0.25 * b + 0.25 * c + 0.15 * d

    mix = combined(near, density, approach, block)
    variants = {
        "base": np.zeros_like(near),
        "near": near,
        "density": density,
        "runs": approach,
        "block": block,
        "static": 0.35 * near + 0.25 * density,
        "mix": mix,
        "shift": combined(*placebo.transpose(2, 0, 1)),
    }
    variants["shift_runs"] = placebo[:, :, 2]
    variants["center"] = np.concatenate(
        [
            context(
                ball[k : k + 200], feet[k : k + 200], np.zeros_like(v[k : k + 200])
            )[:, :, 3]
            for k in range(0, len(rows), 200)
        ]
    )
    outputs = {}
    for key, prior in variants.items():
        valid = s > -900
        avg = (prior * valid).sum(1) / np.maximum(valid.sum(1), 1)
        adjusted = q + 16 * (prior - avg[:, None])
        # Compare the same scoring and recovery policy in every arm.
        chosen = decode(x, adjusted)
        y = x[np.arange(len(x)), chosen].astype(float)
        y[chosen < 0] = np.nan
        outputs[key] = local(y, pool)
        outputs[key + "_rank"] = x[np.arange(len(x)), adjusted.argmax(1)]
    np.savez(ROOT / "ablation.npz", **outputs, feet=feet, v=v, ball=ball)


if __name__ == "__main__":
    run()
