"""Score frozen proposals. No inference or parameter selection here."""

import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np

from scripts.m34_report import digest, external_rows, reference, score
from scripts.m35_extract import ROOT
from scripts.m35_track import MATCHES, inputs


def groups(m):
    if m == "117092":
        return [
            reference(Path(f"docs/m32-{g}.csv"))
            for g in ("reference", "check", "final")
        ]
    if m == "117093":
        return [external_rows()]
    path = Path("docs/m35-validation.csv")
    if (
        m != "132877"
        or digest(path)
        != "c267b671632d50dd377e517f6263006120ca28191ea55cb1780f6d89df802e4b"
    ):
        raise ValueError("Wrong reference")
    with path.open() as f:
        rows = list(csv.DictReader(f))
    if [int(r["frame"]) for r in rows] != [
        145 + 300 * i + k for i in range(20) for k in range(11)
    ]:
        raise ValueError("Incomplete")
    return [rows]


def hits(rows, xy):
    return sum(
        bool(
            np.linalg.norm(
                xy[int(r["frame"])] - np.array([r["x_px"], r["y_px"]], float), axis=1
            ).min()
            <= float(r["diameter_px"])
        )
        for r in rows
        if r["state"] == "visible"
    )


def report(m):
    x, b, _, o, _, u = inputs(m)
    rows = [r for group in groups(m) for r in group]
    with np.load(ROOT / f"tracks-{m}.npz") as z:
        known = np.isfinite(b[:, 0])
        if not np.array_equal(z["selected"][known], b[known]):
            raise ValueError("Changed base")
        methods = {k: score(rows, z[k]) for k in z.files if k != "source"}
        sources = dict(Counter(z["source"].tolist()))
        windows = [
            score([r for r in g if int(r["window"]) == i], z["selected"])
            for g in groups(m)
            for i in range(1 + max(int(r["window"]) for r in g))
        ]
    return {
        "sha256": digest(ROOT / f"M35_{m}.csv"),
        "sources": sources,
        "candidate_hits": {
            k: hits(rows, v)
            for k, v in [
                ("original", x),
                ("motion32", o[:, :32, :2]),
                ("multi64", o[:, :, :2]),
                ("union", u[:, :92]),
                ("pool", u),
            ]
        },
        "methods": methods,
        "windows_with_hits": sum(w["hits"] > 0 for w in windows),
        "windows_visible": sum(w["visible"] > 0 for w in windows),
    }


if __name__ == "__main__":
    print(json.dumps({m: report(m) for m in MATCHES}, indent=2))
