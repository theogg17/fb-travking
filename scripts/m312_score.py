"""Independent agreement scorer. Run after predictions have been exported."""

import csv
import json
import sys
from itertools import groupby
from pathlib import Path

import numpy as np

from scripts.m37_view import point
from scripts.m310_report import rows, write
from scripts.m312_run import DATA, FILES, OUT, ROOT, digest


def box(h, x, y, w):
    if (
        not np.isfinite([h, x, y, w]).all()
        or min(w, h) <= 0
        or min(x, y) < 0
        or x + w > 6500
        or y + h > 1000
    ):
        raise ValueError("Invalid reference")
    sx, sy = 4096 / 6500, 630 / 1000
    return np.array([(x + w / 2) * sx - 0.5, (y + h / 2) * sy + 224 - 0.5]), (
        w * sx + h * sy
    ) / 2


def reference(m):
    with (DATA / (m + ".csv")).open() as f:
        team, player, attrs, index, *data = csv.reader(f)
    if (
        index[0] != "frame"
        or team[-4:] != ["BALL"] * 4
        or player[-4:] != ["BALL"] * 4
        or attrs[-4:] != ["bb_height", "bb_left", "bb_top", "bb_width"]
        or len(data) != 750
    ):
        raise ValueError(m)
    for i, r in enumerate(data):
        if int(r[0]) != i + 1:
            raise ValueError("clock")
        yield box(*map(float, r[-4:]))


def status(p, g, d):
    if np.isnan(p).all():
        return "empty", None
    if not np.isfinite(p).all():
        raise ValueError("invalid point")
    ratio = float(np.linalg.norm(p - g) / d)
    return ("hit" if ratio <= 1 else "wrong"), ratio


def longest(seq, key):
    return max(
        (sum(1 for _ in group) for k, group in groupby(seq) if k == key), default=0
    )


def summary(data):
    out = {"frames": len(data)}
    for k in ("old", "new"):
        seq = [r[k] for r in data]
        for s in ("hit", "empty", "wrong"):
            out[k + "_" + s] = seq.count(s)
        for scale, name in [(0.5, "half"), (2, "double")]:
            out[k + "_" + name] = sum(
                r[k + "_error"] is not None and r[k + "_error"] <= scale for r in data
            )
        for s in ("wrong", "empty"):
            out[k + "_max_" + s] = max(
                longest([r[k] for r in block], s)
                for _, block in groupby(data, lambda r: r["clip"])
            )
        out[k + "_wrong_frames_per_min"] = round(
            seq.count("wrong") * 1500 / len(data), 2
        )
    out["lost"] = sum(r["old"] == "hit" and r["new"] != "hit" for r in data)
    out["gained"] = sum(r["old"] != "hit" and r["new"] == "hit" for r in data)
    for key in ["near", "eligible", "legacy", "any_peak"]:
        out["empty_" + key] = sum(r["new"] == "empty" and r[key] for r in data)
    return out


def score(m, work):
    path = OUT / f"M311_{m}.csv"
    raw = rows(path)
    folder = work / m / "runs"
    if len(raw) != 750 or digest(path) != digest(folder / "m311" / path.name):
        raise ValueError("export mismatch")
    small = np.load(folder / f"m38/small-{m}.npy")
    sky = np.concatenate([np.load(folder / f"m37/{m}-{t:05}.npy") for t in (0, 500)])
    sky[:, :, 2] = np.where(sky[:, :, 3] == 0, sky[:, :, 2] + 6, 0)
    peaks = np.concatenate([small, sky[:, :, :3]], axis=1)
    with np.load(folder / f"m36/pred-{m}.npz") as z:
        legacy = z["x"]
    with np.load(folder / f"m35/visual-{m}.npz") as z:
        legacy = np.concatenate([legacy, z["obs"][:, :, :2]], axis=1)
    old = rows(folder / f"m39/M39_{m}.csv")
    for i, (r, (g, d), prior, p, q) in enumerate(
        zip(raw, reference(m), old, peaks, legacy, strict=True)
    ):
        if (
            int(r["frame"]) != i
            or int(r["pts"]) != 3600 * i
            or int(prior["frame"]) != i
        ):
            raise ValueError("prediction clock")
        np.testing.assert_equal(point(r, "m39_"), point(prior))
        a, e = status(point(prior), g, d)
        b, f = status(point(r), g, d)
        mask = (
            (np.linalg.norm(p[:, :2] - g, axis=1) <= d) & (p[:, 0] > 0) & (p[:, 2] > 0)
        )
        near = bool(mask.any())
        other = bool((np.linalg.norm(q - g, axis=1) <= d).any())
        yield {
            "clip": m,
            "frame": i,
            "x": g[0],
            "y": g[1],
            "diameter": d,
            "old": a,
            "new": b,
            "old_error": e,
            "new_error": f,
            "near": near,
            "eligible": bool((mask & (p[:, 2] >= 60)).any()),
            "legacy": other,
            "any_peak": near or other,
        }


def run(work):
    for line in (ROOT / "docs/m312.sha256").read_text().splitlines():
        expected, p = line.split()
        if digest(ROOT / p) != expected:
            raise ValueError(p)
    data = []
    results = {}
    for m in FILES:
        records = list(score(m, work))
        results[m] = summary(records)
        results[m]["sha256"] = digest(OUT / f"M311_{m}.csv")
        results[m]["adapted_video"] = digest(work / m / "data" / (m + ".mp4"))
        data.extend(records)
    write(OUT / "frames.csv", data)
    results["total"] = summary(data)
    (OUT / "results.json").write_text(json.dumps(results, indent=2) + "\n")
    print(results["total"])


if __name__ == "__main__":
    run(Path(sys.argv[1]))
