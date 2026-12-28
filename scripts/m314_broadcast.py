"""Separate out-of-domain test. No labels are needed by m314_run."""

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

from scripts.m314_audit import conservative
from scripts.m314_score import ARMS, OUT, classify, digest, point, rows, summary, write

NAMES = ["SNMOT-060", "SNMOT-061"]
LABELS = Path("data/broadcast/ball.csv")


def prepare(path):
    import pyarrow.parquet as pq

    if (
        digest(path)
        != "fe44acc3a34f7262d690c5ce60614a44a081081a7339264522af0e6dc7a5d2c5"
    ):
        raise ValueError("version")
    a = pq.read_table(
        path,
        filters=[("category", "=", "ball"), ("sequence", "in", NAMES)],
        columns=["sequence", "frame", "x", "y", "w", "h", "state", "ignore"],
    ).to_pylist()
    write(LABELS, [r for r in a if r["state"] == "visible" and not r["ignore"]])


def refs(a):
    count = Counter(r["frame"] for r in a)
    out = {}
    for r in a:
        x, y, w, h = [float(r[k]) for k in ("x", "y", "w", "h")]
        if (
            count[r["frame"]] == 1
            and min(w, h) > 0
            and 0 <= x + w / 2 < 1920
            and 0 <= y + h / 2 < 1080
        ):
            out[int(r["frame"])] = (x + w / 2, y + h / 2, (w + h) / 2, "broadcast")
    return out


def convert(xy):
    return (xy - [2360, 0] + 0.5) * [1920 / 1778, 1.08] - 0.5


def run():
    for line in Path("docs/m314-broadcast.sha256").read_text().splitlines():
        sha, file = line.split()
        if not file.endswith(".tar") and digest(Path(file)) != sha:
            raise ValueError(file)
    ledger = []
    for m in NAMES:
        labels = refs([r for r in rows(LABELS) if r["sequence"] == m])
        data = {k: rows(OUT / f"{k}-{m}.csv") for k in ARMS}
        if any(len(a) != 750 for a in data.values()):
            raise ValueError("length")
        with np.load(OUT / f"peaks-{m}.npz") as z:
            peaks = z["xy"]
        for i, ref in sorted(labels.items()):
            row = {"clip": m, "frame": i, "x": ref[0], "y": ref[1], "diameter": ref[2]}
            for k, a in data.items():
                r = a[i]
                if int(r["frame"]) != i or int(r["ms"]) != 40 * i:
                    raise ValueError("clock")
                row[k], row[k + "_error"] = classify(convert(point(r)), ref)
                row[k + "_state"] = r["state"] if r["x_px"] else "unresolved"
            xy = (conservative(data["base"][i], True) + 0.5) / 2 - 0.5
            row["verified_only"] = classify(xy, ref)[0]
            row["candidate"] = int(
                (np.linalg.norm(convert(peaks[i]) - ref[:2], axis=1) <= ref[2]).any()
            )
            ledger.append(row)
    write(OUT / "broadcast.csv", ledger)
    report = {}
    for m in [*NAMES, "total"]:
        a = [r for r in ledger if m == "total" or r["clip"] == m]
        report[m] = summary(a) | {
            "verified_only": dict(Counter(r["verified_only"] for r in a)),
            "candidate": sum(r["candidate"] for r in a),
        }
    Path("docs/m314-broadcast.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    if len(sys.argv) > 1:
        prepare(Path(sys.argv[1]))
    else:
        run()
