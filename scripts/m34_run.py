"""Run both frozen profiles, accounting for offset of external video."""

import argparse
import csv
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from scripts.check117092 import digest
from scripts.m3_clock import audit
from scripts.m34_external import CONFIG
from scripts.m34_paths import methods
from scripts.m34_visual import ROOT

PICK = "fusion_paths_27"


def pending(dest, expected):
    missing = set()
    for name, sha in expected.items():
        path = dest / f"{name}.csv"
        if not path.exists():
            missing.add(name)
        elif digest(path) != sha:
            raise ValueError(f"Changed output {path}. Use a fresh destination.")
    return missing


def run(match, dest, resume=False):
    if match not in ("117092", "117093"):
        raise ValueError("Unknown evaluation clip")
    external = match == "117093"
    n, first = CONFIG[match][1:] if external else (6000, 0)
    dest.mkdir(exist_ok=True, parents=True)
    expected = {}
    if resume:
        saved = json.loads(Path("docs/m34-results.json").read_text())[match]["methods"]
        expected = {
            k: v["sha256"]
            for k, v in saved.items()
            if k not in ("m31", "guard", "refined12")
        }
        missing = pending(dest, expected)
        if not missing:
            print(match, "verified")
            return
    with np.load(ROOT / f"features-{match}.npz") as z:
        x, s, p = z["xy"], z["s"], z["prob"]
    if x.shape != (n, 28, 2):
        raise ValueError("Bad features")
    for name, q, idx in methods(x, s, p, external):
        path = dest / f"{name}.csv"
        if resume and name not in missing:
            continue
        if path.exists():
            raise FileExistsError(path)
        with NamedTemporaryFile(mode="w", dir=dest, delete=False, newline="") as f:
            temp = Path(f.name)
            w = csv.writer(f)
            w.writerow(
                [
                    "frame",
                    "ms",
                    "pts",
                    "time_base",
                    "state",
                    "x_px",
                    "y_px",
                    "score_raw",
                ]
            )
            for t, j in enumerate(idx):
                head = [t, 40 * t, first + 3600 * t, "1/90000"]
                w.writerow(
                    head
                    + (
                        ["unresolved", "", "", ""]
                        if j < 0
                        else ["candidate", *map(int, x[t, j]), round(float(q[t, j]), 4)]
                    )
                )
        try:
            if not external:
                audit(temp, Path("docs/m25-clock.json"))
            if resume and digest(temp) != expected[name]:
                raise ValueError(f"Cannot reproduce {name}")
            path.hardlink_to(temp)
        finally:
            temp.unlink(missing_ok=True)
        print(match, name, int((idx >= 0).sum()), flush=True)

    if resume and pending(dest, expected):
        raise ValueError("Incomplete run")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("dest", type=Path)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    for m in ["117092", "117093"]:
        run(m, args.dest / m, args.resume)
