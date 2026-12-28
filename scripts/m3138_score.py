"""Evaluate the frozen no-legacy mode separately from the nine development clips."""

import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np

from scripts.m312_score import box
from scripts.m3138_fresh import VIDEOS
from scripts.m3138_regions import DEST, digest, point, rows
from scripts.m3138_report import kinds, speed, write


def run():
    for name in ["extra", "predictions"]:
        for row in Path(f"docs/m3138-{name}.sha256").read_text().splitlines():
            sha, file = row.split()
            if digest(Path(file)) != sha:
                raise ValueError(file)
    ledger = []
    report = {}
    for path in VIDEOS:
        m = path.stem
        with path.with_suffix(".csv").open() as fp:
            team, player, attr, index, *ref = csv.reader(fp)
        if not (
            team[-4:] == player[-4:] == ["BALL"] * 4
            and attr[-4:] == ["bb_height", "bb_left", "bb_top", "bb_width"]
            and index[0] == "frame"
            and len(ref) == 750
            and all(int(v[0]) == i + 1 for i, v in enumerate(ref))
        ):
            raise ValueError("labels")
        g, d = map(np.array, zip(*(box(*map(float, r[-4:])) for r in ref)))
        g = (g - [0, 224] + 0.5) * [6500 / 4096, 1000 / 630] - 0.5
        v = speed(g)
        stat = {}
        for name, prefix in [("old", "base-"), ("new", "M3138_")]:
            a = rows(DEST / f"{prefix}{m}.csv")
            if len(a) != 750 or any(
                int(r["frame"]) != i or int(r["ms"]) != i * 40 for i, r in enumerate(a)
            ):
                raise ValueError("clock")
            stat[name] = kinds(np.array([point(r) for r in a]), g, d)
        for i, r in enumerate(a):
            ledger.append(
                {
                    "clip": m,
                    "frame": i,
                    "reference_x": g[i, 0],
                    "reference_y": g[i, 1],
                    "diameter_4096": d[i],
                    "speed": v[i],
                    "source": r["source"],
                    "old": stat["old"][i],
                    "new": stat["new"][i],
                }
            )
    for m in [p.stem for p in VIDEOS] + ["total"]:
        records = [r for r in ledger if m == "total" or r["clip"] == m]
        report[m] = {}
        for name, block in [
            ("all", records),
            ("slow", [r for r in records if r["speed"] <= 0.5]),
            ("still", [r for r in records if r["speed"] <= 0.12]),
            ("small", [r for r in records if r["diameter_4096"] < 6]),
        ]:
            report[m][name] = {
                k: dict(Counter(r[k] for r in block)) for k in ("old", "new")
            }
        report[m]["changes"] = dict(
            Counter(r["old"] + "_to_" + r["new"] for r in records)
        )
        print(m, report[m])
    write(DEST / "fresh.csv", ledger)
    (DEST / "fresh.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    run()
