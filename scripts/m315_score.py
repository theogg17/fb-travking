"""Do not mix aided review windows with dense external boxes."""

import functools
import json
import operator
from collections import Counter
from pathlib import Path

import numpy as np

from scripts.m314_score import classify, digest, point
from scripts.m315_freeze import selected
from scripts.m315_model import (
    ARMS,
    OUT,
    PANO,
    TEST,
    TRAIN,
    development,
    rows,
    source,
    write,
)


def score(m, truth):
    test = m in TEST
    prev = (
        OUT / "frozen" if test else Path("runs/m314")
    ) / f"context-{m.removesuffix('-90')}.csv"
    old = rows(prev)
    current = rows(OUT / f"pred-{m}.csv")
    if len(current) != 750 or len(old) != 750:
        raise ValueError("length")
    result = []
    for i, (r, b) in enumerate(zip(current, old)):
        if int(b["frame"]) != i or int(r["frame"]) != i:
            raise ValueError("alignment")
        if i not in truth:
            continue
        ref = truth[i]
        out = {
            "clip": m,
            "frame": i,
            "source_frame": r["source_frame"],
            "sample": ref[3],
            "x": ref[0],
            "y": ref[1],
            "diameter": ref[2],
        }
        for k in ["previous", *ARMS]:
            xy = (
                source(m, point(b))
                if k == "previous"
                else np.array([float(r[k + "_" + c] or "nan") for c in "xy"])
            )
            if k == "previous" and b["state"] == "estimated":
                xy = np.full(2, np.nan)
            out[k], out[k + "_err"] = classify(xy, ref)
            if k in ("previous", selected(m)):
                for c, num in zip("xy", xy):
                    out[("previous" if k == "previous" else "selected") + "_" + c] = (
                        "" if np.isnan(num) else num
                    )
        out["selected"] = out[selected(m)]
        out["selected_err"] = out[selected(m) + "_err"]
        result.append(out)
    return result


def stats(data):
    result = {"n": len(data)}
    for k in ["previous", *ARMS, "selected"]:
        counts = Counter(r[k] for r in data)
        result[k] = [
            counts["hit"],
            counts["wrong"],
            counts["empty"],
            sum(r[k + "_err"] != "" and r[k + "_err"] <= 0.5 for r in data),
        ]
    return result


def run(test=False):
    if test:
        for line in Path("docs/m315-frozen.sha256").read_text().splitlines():
            h, path = line.split()
            if digest(Path(path)) != h:
                raise ValueError(path)
        rows_ref = rows(OUT / "reference.csv")
        data = []
        for m in TEST:
            truth = {
                int(r["frame"]): (
                    float(r["x"]),
                    float(r["y"]),
                    float(r["diameter"]),
                    r["sample"],
                )
                for r in rows_ref
                if r["clip"] == m
            }
            data.extend(score(m, truth))
    else:
        data = functools.reduce(
            operator.iadd, [score(m, development(m)) for m in TRAIN + PANO], []
        )
    tag = "test" if test else "dev"
    write(OUT / (tag + ".csv"), data)
    report = {
        "by_clip": {
            m: stats([r for r in data if r["clip"] == m])
            for m in (TEST if test else TRAIN + PANO)
        }
    }
    for k in sorted({r["sample"] for r in data}):
        report[k] = stats([r for r in data if r["sample"] == k])
        print(k, report[k])
    Path(f"docs/m315-{tag}.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    import sys

    run("--test" in sys.argv)
