"""Per-frame audit of the frozen candidate funnel on M3.14."""

import functools
import json
import operator
from collections import Counter
from pathlib import Path

import numpy as np

from scripts.m315_model import (
    OUT,
    PANO,
    TRAIN,
    development,
    inputs,
    rows,
    source,
    write,
)


def audit(m):
    xy, _, a = inputs(m)
    ref = development(m)
    base = rows(Path(f"runs/m314/prior-{m}.csv"))
    records = []
    for i in range(len(xy)):
        k = a["final"][i]
        if (k >= 0) != bool(base[i]["x_px"]) or (
            k >= 0
            and not np.allclose(
                xy[i, k], [float(base[i]["x_px"]), float(base[i]["y_px"])]
            )
        ):
            raise ValueError(f"baseline drift {m} {i}")
        if i not in ref:
            continue
        x, y, d, tag = ref[i]
        match = (np.linalg.norm(source(m, xy[i]) - [x, y], axis=1) <= d) & (
            xy[i, :, 0] > 0
        )
        rank = np.argsort(-a["q"][i], kind="stable")
        j = a["link"][i]
        if k >= 0 and match[k]:
            reason = "hit"
        elif not match.any():
            reason = "no_peak"
        elif not (a["q"][i, match] >= 0.055).any():
            reason = "score"
        elif not match[rank[:16]].any():
            reason = "rank"
        elif j >= 0 and match[j]:
            reason = "refine"
        else:
            reason = "link"
        records.append(
            {
                "clip": m,
                "frame": i,
                "sample": tag,
                "reason": reason,
                "best_score": float(a["p"][i, match].max()) if match.any() else "",
                "best_rank": int(np.argmax(match[rank]) + 1) if match.any() else "",
            }
        )
    return records


def run():
    data = functools.reduce(operator.iadd, [audit(m) for m in PANO + TRAIN], [])
    write(OUT / "funnel.csv", data)
    report = {
        tag: dict(Counter(r["reason"] for r in data if r["sample"] == tag))
        for tag in sorted({r["sample"] for r in data})
    }
    print(report)
    Path("docs/m315-funnel.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    run()
