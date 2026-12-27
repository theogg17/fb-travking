"""Verify the paired baseline clock and keep a per-frame ledger of regressions."""

import json
from collections import Counter

import numpy as np

from scripts.m312_score import OUT, digest, point, rows, write
from scripts.m313_native import EXTRA, FILES, ROOT


def oldpoint(row):
    return (point(row) - [0, 224] + 0.5) * [6500 / 4096, 1000 / 630] - 0.5


def classify(pt, g, d):
    if np.isnan(pt).all():
        return "empty"
    if not np.isfinite(pt).all():
        raise ValueError("partial")
    return "hit" if np.linalg.norm((pt - g) * [4096 / 6500, 0.63]) <= d else "wrong"


def run():
    combined = []
    report = {}
    for cohort, ids, name in [
        ("development", FILES, "frames.csv"),
        ("control", EXTRA, "control.csv"),
    ]:
        records = rows(ROOT / name)
        section = {}
        for m in ids:
            path = (OUT if m in FILES else ROOT / "baseline") / f"M311_{m}.csv"
            new = rows(ROOT / f"M313_{m}.csv")
            block = [r for r in records if r["clip"] == m]
            if len(block) != 750:
                raise ValueError(m)
            changes = Counter()
            for i, (r, b, n) in enumerate(zip(block, rows(path), new, strict=True)):
                if (
                    int(r["frame"]) != i
                    or int(n["frame"]) != i
                    or int(b["frame"]) != i
                    or int(b["pts"]) != 3600 * i
                ):
                    raise ValueError("clock")
                g = np.array([float(r[k]) for k in ["x", "y"]])
                d = float(r["diameter"])
                k = classify(oldpoint(b), g, d)
                l = classify(point(n), g, d)
                if l != r["new"] or k != r.get("old", k):
                    raise ValueError("score")
                changes[k + "_to_" + l] += 1
                combined.append(
                    {
                        "cohort": cohort,
                        "clip": m,
                        "frame": i,
                        "old": k,
                        "new": l,
                        "reference_x": g[0],
                        "reference_y": g[1],
                        "diameter_4096": d,
                    }
                )
            section[m] = {
                "changes": dict(changes),
                "sha256_old": digest(path),
                "sha256_new": digest(ROOT / f"M313_{m}.csv"),
            }
        data = [r for r in combined if r["cohort"] == cohort]
        section["total"] = {
            k: dict(Counter(r[k] for r in data)) for k in ("old", "new")
        }
        section["total"]["changes"] = dict(
            Counter(r["old"] + "_to_" + r["new"] for r in data)
        )
        print(cohort, section["total"])
        report[cohort] = section
    write(ROOT / "paired.csv", combined)
    write(
        ROOT / "regressions.csv",
        [r for r in combined if r["old"] == "hit" and r["new"] != "hit"],
    )
    (ROOT / "paired.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    run()
