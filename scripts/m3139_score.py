"""Evaluate only after generating every comparison arm."""

import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np

from scripts.m312_score import box, digest
from scripts.m3138_report import kinds, speed
from scripts.m3139 import DEST, MODES, point, rows, write

BASE = Path("runs/m3138")


def refs(path):
    with path.open() as f:
        team, player, attr, index, *ref = csv.reader(f)
    if not (
        team[-4:] == player[-4:] == ["BALL"] * 4
        and attr[-4:] == ["bb_height", "bb_left", "bb_top", "bb_width"]
        and index[0] == "frame"
        and len(ref) == 750
        and all(int(r[0]) == i + 1 for i, r in enumerate(ref))
    ):
        raise ValueError("reference")
    g, d = map(np.array, zip(*(box(*map(float, r[-4:])) for r in ref)))
    g = (g - [0, 224] + 0.5) * [6500 / 4096, 1000 / 630] - 0.5
    return g, d


def stats(block):
    out = {}
    for mode in ["base", *MODES, "direct"]:
        c = Counter(r[mode] for r in block)
        out[mode] = [c[k] for k in ["hit", "wrong", "empty"]]
    return out


def score():
    for line in Path("docs/m3139-predictions.sha256").read_text().splitlines():
        sha, file = line.split()
        if digest(Path(file)) != sha:
            raise ValueError(file)
    known = rows(BASE / "paired.csv") + rows(BASE / "fresh.csv")
    ledger = []
    report = {"order": ["hit", "wrong", "empty"], "by_clip": {}}
    for p in sorted(DEST.glob("context-F*.csv")):
        m = p.stem.split("-")[1]
        b = [r for r in known if r["clip"] == m]
        split = "dev" if b else "additional"
        if b:
            g = np.array(
                [[float(r[k]) for k in ["reference_x", "reference_y"]] for r in b]
            )
            d = np.array([float(r["diameter_4096"]) for r in b])
        else:
            g, d = refs(Path("data/test139") / (m + ".csv"))
        v = speed(g)
        pred = {
            "base": rows(BASE / f"M3138_{m}.csv"),
            **{mode: rows(DEST / f"{mode}-{m}.csv") for mode in MODES},
        }
        if any(
            len(a) != 750
            or any(
                int(r["frame"]) != i or int(r["ms"]) != i * 40 for i, r in enumerate(a)
            )
            for a in pred.values()
        ):
            raise ValueError(m)
        k = {
            key: kinds(np.array([point(r) for r in a]), g, d) for key, a in pred.items()
        }
        block = []
        for i, r in enumerate(pred["context"]):
            if b and b[i]["new"] != k["base"][i]:
                raise ValueError("baseline")
            if k["base"][i] != "empty" and any(
                r[f] != pred["base"][i][f] for f in pred["base"][i]
            ):
                raise ValueError("changed")
            block.append(
                dict(
                    clip=m,
                    frame=i,
                    split=split,
                    reference_x=g[i, 0],
                    reference_y=g[i, 1],
                    speed=v[i],
                    diameter_4096=d[i],
                    state=r["state"],
                    source=r["source"],
                    restart=r["restart"],
                    direct="empty" if r["state"] == "estimated" else k["context"][i],
                    **{key: a[i] for key, a in k.items()},
                )
            )
        report["by_clip"][m] = stats(block)
        ledger.extend(block)
    for split, n in [("dev", 8250), ("additional", 2250)]:
        part = [r for r in ledger if r["split"] == split]
        if len(part) != n:
            raise ValueError(split)
        report[split] = {
            group: stats([r for r in part if r["speed"] <= limit])
            for group, limit in [("all", np.inf), ("slow", 0.5), ("still", 0.12)]
        }
    write(DEST / "evaluation.csv", ledger)
    Path("docs/m3139-results.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    score()
