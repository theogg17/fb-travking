"""Create a local reviewer and independently score an exported human CSV."""

import json
import sys
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from scripts.m310_report import MATCHES, OLD, ROOT, classify, point, reference, rows


def compact(r, prefix=""):
    pos = point(r, prefix)
    return pos.tolist() if np.isfinite(pos).all() else None


def build(dest):
    data = []
    base = ROOT / "review"
    paths = []
    for m in MATCHES:
        refs = reference(m)
        pred = rows(OLD / f"M39_{m}.csv")
        for start in range(0, len(refs), 11):
            group = []
            for r in refs[start : start + 11 : 5]:
                t = int(r["frame"])
                if int(pred[t]["frame"]) != t:
                    raise ValueError(t)
                group.append(
                    {
                        "m": m,
                        "f": t,
                        "ref": compact(r),
                        "obs": compact(pred[t]),
                        "est": compact(pred[t], "estimated_"),
                    }
                )
                paths.append(base / f"img/{m}-{t}.jpg")
            data.append(group)
    html = (
        Path("templates/m310.html")
        .read_text()
        .replace("__DATA__", json.dumps(data, allow_nan=False))
    )
    index = base / "M310_Revision.html"
    index.write_text(html)
    with zipfile.ZipFile(dest, "w") as z:
        for path in [index, *paths]:
            z.write(path, path.relative_to(base))


def validate(r):
    m = r["match"]
    t = int(r["frame"])
    w = int(r["window"])
    if (
        m not in MATCHES
        or w not in range(150, 5900, 300)
        or t - w not in (-5, 0, 5)
        or r["comparison_seen"] not in ("0", "1")
    ):
        raise ValueError("Invalid image or review status")
    if r["state"] == "visible":
        x, y = point(r)
        pad = 670 if m == "132831" else 0
        if not (
            pad <= x < 4096 - pad
            and 0 <= y < 1080
            and 1 <= float(r["diameter_px"]) <= 50
        ):
            raise ValueError("Invalid position or size")
    elif r["state"] not in ("occluded", "uncertain", "absent") or any(
        r[k] for k in ("x_px", "y_px", "diameter_px")
    ):
        raise ValueError("Invalid annotation")
    return m, t


def score(path):
    preds = {m: rows(OLD / f"M39_{m}.csv") for m in MATCHES}
    seen = set()
    results = defaultdict(Counter)
    for r in rows(path):
        m, t = validate(r)
        if (m, t) in seen:
            raise ValueError("Duplicate image")
        seen.add((m, t))
        p = preds[m][t]
        if int(p["frame"]) != t:
            raise ValueError("Prediction clock")
        label = classify(r, point(p))
        if label == "absent":
            label = "false_on_absent" if p["x_px"] else "clear_on_absent"
        mode = "assisted" if r["comparison_seen"] == "1" else "blind_in_session"
        results[mode + "_" + m][label] += 1
    if not seen:
        raise ValueError("No annotations")
    return results


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("Expected output.zip or input.csv")
    path = Path(sys.argv[1])
    if path.suffix == ".zip":
        build(path)
    elif path.suffix == ".csv":
        print(json.dumps(score(path), indent=2))
    else:
        raise SystemExit("Expected output.zip or input.csv")
