"""Offline scoring only. Integrate M3.1 and M3.3 only where clocks match."""

import csv
import functools
import json
import operator
from pathlib import Path

import numpy as np

from scripts.m32_eval import digest, read_track, reference, score
from scripts.m34_external import CONFIG
from scripts.m34_run import PICK, ROOT
from scripts.m34_sample import TIMES


def external_rows():
    path = Path("docs/m34-validation.csv")
    if (
        digest(path)
        != "6e1e23e43eb43343f6556a5a8e4fedf2c331d6c89b3eb9bf39b77026617bf579"
    ):
        raise ValueError("Reference changed")
    with path.open() as stream:
        rows = list(csv.DictReader(stream))
    if [(int(r["window"]), int(r["frame"])) for r in rows] != [
        (i, t + k) for i, t in enumerate(TIMES) for k in range(-5, 6)
    ]:
        raise ValueError("Missing review frames")
    return rows


def external_track(path):
    n, first = CONFIG["117093"][1:]
    xy = np.full((n, 2), np.nan)
    with path.open() as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != n:
        raise ValueError("Bad length")
    for t, r in enumerate(rows):
        if (int(r["frame"]), int(r["ms"]), int(r["pts"]), r["time_base"]) != (
            t,
            t * 40,
            first + 3600 * t,
            "1/90000",
        ):
            raise ValueError("Bad clock")
        parts = [r[k] for k in ["x_px", "y_px", "score_raw"]]
        if r["state"] == "unresolved" and parts == ["", "", ""]:
            continue
        x, y, v = map(float, parts)
        if not (
            r["state"] == "candidate"
            and 0 <= x < 4096
            and 0 <= y < 1080
            and np.isfinite(v)
        ):
            raise ValueError("Bad candidate")
        xy[t] = [x, y]
    return xy


def report(dest, baseline):
    output = {"selected": PICK}
    for match in ("117092", "117093"):
        ext = match == "117093"
        rows = (
            external_rows()
            if ext
            else functools.reduce(
                operator.iadd,
                [
                    reference(Path(f"docs/m32-{k}.csv"))
                    for k in ("reference", "check", "final")
                ],
                [],
            )
        )
        paths = {p.stem: p for p in sorted((dest / match).glob("*.csv"))}
        if len(paths) != 11 or PICK not in paths:
            raise ValueError("Missing outputs")
        if not ext:
            paths.update(
                m31=baseline,
                guard=Path("runs/m33freeze/guard.csv"),
                refined12=Path("runs/m33freeze/refined12.csv"),
            )
            prior = json.loads(Path("docs/m33-final.json").read_text())["methods"]
            if any(digest(paths[k]) != v["sha256"] for k, v in prior.items()):
                raise ValueError("Bad baseline")
        with np.load(ROOT / f"features-{match}.npz") as z:
            x, s, p = z["xy"], z["s"], z["prob"]
        visible = [r for r in rows if r["state"] == "visible"]
        t = np.array([int(r["frame"]) for r in visible])
        pos = np.array([[r["x_px"], r["y_px"]] for r in visible], float)
        d = np.array([r["diameter_px"] for r in visible], float)
        ok = np.linalg.norm(x[t] - pos[:, None], axis=2) <= d[:, None]
        result = {
            "visible": len(t),
            "shortlist": int(ok.any(1).sum()),
            "top1": [int(ok[np.arange(len(t)), v[t].argmax(1)].sum()) for v in (s, p)],
            "methods": {},
        }
        for name, path in paths.items():
            xy = external_track(path) if ext else read_track(path)
            metrics = score(rows, xy)
            metrics.update(
                sha256=digest(path), emissions=int(np.isfinite(xy[:, 0]).sum())
            )
            if ext:
                metrics["hits_by_window"] = [
                    score(rows[j : j + 11], xy)["hits"] for j in range(0, len(rows), 11)
                ]
            else:
                metrics["groups"] = {
                    g: [m["hits"], m["wrong"]]
                    for g in ["sample", "stress", "check", "final"]
                    for m in [score([r for r in rows if r["group"] == g], xy)]
                }
            result["methods"][name] = metrics
        output[match] = result
    return output


if __name__ == "__main__":
    import sys

    print(
        json.dumps(
            report(Path(sys.argv[1]), Path(sys.argv[2])), indent=2, allow_nan=False
        )
    )
