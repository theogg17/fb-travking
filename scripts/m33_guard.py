"""Conservative recovery from independently decoded paths. Never replace M3.1."""

import argparse
import csv
from pathlib import Path

import numpy as np

from scripts.check117092 import digest
from scripts.m3_clock import audit

BASE = "31bf761c3856329ba199fe3192ba6a55d5704776e8a50762768825b7531661c1"
MODEL = "e91b8e0e3a5adbe13eb96e675cefc68791035b2f2b24f062e04f8434ea57fa4c"


def recover(base, model):
    # Do not bootstrap from recovered points. Need two agreements along an
    # unbroken trajectory with bounded speed and acceleration on at least one side.
    valid = np.isfinite(base).all(1)
    present = np.isfinite(model).all(1)
    agree = np.linalg.norm(base - model, axis=1) <= 5
    add = np.zeros(len(base), bool)
    for t in np.flatnonzero(~valid & present):
        for direction in (-1, 1):
            count = 0
            velocity = None
            for step in range(1, 7):
                j = t + direction * step
                if (
                    j < 0
                    or j >= len(base)
                    or not present[j]
                    or (valid[j] and not agree[j])
                ):
                    break
                delta = model[j] - model[j - direction]
                if np.linalg.norm(delta) > 30 or (
                    velocity is not None and np.linalg.norm(delta - velocity) > 7
                ):
                    break
                velocity = delta
                count += int(agree[j])
                if count >= 2:
                    add[t] = True
                    break
    return add


def run(baseline, proposal, out):
    if digest(baseline) != BASE or digest(proposal) != MODEL:
        raise ValueError("Unexpected model inputs")

    def read(f):
        audit(f, Path("docs/m25-clock.json"))
        with f.open() as stream:
            r = list(csv.DictReader(stream))
        return r, np.array(
            [[float(d[k] or "nan") for k in ("x_px", "y_px")] for d in r]
        )

    rows, x = read(baseline)
    alternate, y = read(proposal)
    mask = recover(x, y)
    with out.open("x", newline="") as f:
        w = csv.DictWriter(f, fieldnames=[*rows[0], "source"])
        w.writeheader()
        for i, r in enumerate(rows):
            source = (
                "m33" if mask[i] else ("m31" if r["state"] == "candidate" else "none")
            )
            w.writerow({**(alternate[i] if mask[i] else r), "source": source})
    audit(out, Path("docs/m25-clock.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("baseline", "proposal", "out"):
        p.add_argument(k, type=Path)
    run(**vars(p.parse_args()))
