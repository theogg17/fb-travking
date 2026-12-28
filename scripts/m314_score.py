"""Source-pixel paired audit, independent of visual inference."""

import csv
import json
from pathlib import Path

import numpy as np

from scripts.m312_score import digest, point, rows, write
from scripts.m314_run import DATA, OUT, profile, source_index

ARMS = ("prior", "base", "vision", "context")


def invert(xy, drone):
    w, h, width, pad = profile(drone)
    return (xy - [pad, 0] + 0.5) * [w / width, h / 1000] - 0.5


def reference(m, directory=DATA, manifest="docs/m314-inputs.sha256"):
    ref = {}
    if not m.startswith("D_"):
        for r in rows("docs/m314-review.csv"):
            if r["clip"] != m:
                continue
            i = int(r["frame"])
            if i in ref or not 0 <= i < 750:
                raise ValueError("frame")
            if r["sample"] == "grid" and abs(i % 125 - 62) > 5:
                raise ValueError("grid")
            ref[i] = (float(r["x"]), float(r["y"]), float(r["diameter"]), r["sample"])
    else:
        file = directory / (m + ".csv")
        if f"{digest(file)}  {file}" not in Path(manifest).read_text().splitlines():
            raise ValueError("source")
        with file.open() as f:
            team, player, attr, _index, *a = csv.reader(f)
        if not (
            team[-4:] == player[-4:] == ["BALL"] * 4
            and attr[-4:] == ["bb_height", "bb_left", "bb_top", "bb_width"]
            and len(a) == 900
            and all(int(row[0]) == j + 1 for j, row in enumerate(a))
        ):
            raise ValueError("schema")
        for i in range(750):
            r = a[source_index(i, True)]
            h, x, y, w = [float(v or "nan") for v in r[-4:]]
            if (
                np.isfinite([x, y, h, w]).all()
                and min(h, w) > 0
                and 0 <= x + w / 2 < 3840
                and 0 <= y + h / 2 < 2160
            ):
                ref[i] = (x + w / 2, y + h / 2, (h + w) / 2, "drone")
    return ref


def classify(xy, ref):
    if np.isnan(xy).all():
        return "empty", ""
    if not np.isfinite(xy).all():
        raise ValueError("partial")
    if ref is None:
        return "unrated", ""
    x, y, d, _ = ref
    if not np.isfinite([x, y, d]).all() or d <= 0:
        raise ValueError("reference")
    r = float(np.linalg.norm(xy - [x, y]) / d)
    return ("hit" if r <= 1 else "wrong"), r


def summary(a):
    result = {"frames": len(a)}
    for k in ARMS:
        result[k] = {
            name: sum(r[k] == name for r in a)
            for name in ("hit", "wrong", "empty", "unrated")
        }
        result[k]["half"] = sum(
            r[k + "_error"] != "" and r[k + "_error"] <= 0.5 for r in a
        )
        result[k]["estimates"] = sum(r[k + "_state"] == "estimated" for r in a)
        result[k]["estimated_hits"] = sum(
            r[k + "_state"] == "estimated" and r[k] == "hit" for r in a
        )
    result["lost"] = sum(r["prior"] == "hit" and r["base"] != "hit" for r in a)
    result["gained"] = sum(r["prior"] != "hit" and r["base"] == "hit" for r in a)
    return result


def run():
    for name in ["review", "predictions"]:
        for line in Path(f"docs/m314-{name}.sha256").read_text().splitlines():
            h, p = line.split()
            if digest(Path(p)) != h:
                raise ValueError(p)
    a = []
    for p in sorted(OUT.glob("base-*.csv")):
        m = p.stem[5:]
        if m.startswith("SNMOT-"):
            continue
        drone = m.startswith("D_")
        refs = reference(m)
        data = {k: rows(OUT / f"{k}-{m}.csv") for k in ARMS}
        if any(len(b) != 750 for b in data.values()):
            raise ValueError(m)
        for i in range(750):
            ref = refs.get(i)
            x, y, d, tag = ref or ("", "", "", "unknown")
            row = {
                "clip": m,
                "frame": i,
                "original": source_index(i, drone),
                "sample": tag,
                "x": x,
                "y": y,
                "diameter": d,
            }
            for k, b in data.items():
                r = b[i]
                if int(r["frame"]) != i or int(r["ms"]) != 40 * i:
                    raise ValueError("clock")
                xy = invert(point(r), drone)
                row[k], row[k + "_error"] = classify(xy, ref)
                row[k + "_state"] = r["state"] if r["x_px"] else "unresolved"
                row[k + "_x"], row[k + "_y"] = xy if r["x_px"] else ("", "")
                if (
                    k in ("context", "vision")
                    and data["base"][i]["x_px"]
                    and not np.array_equal(point(r), point(data["base"][i]))
                ):
                    raise ValueError("overwrite")
            a.append(row)
    if len(a) != 4500:
        raise ValueError("incomplete")
    write(OUT / "ledger.csv", a)
    report = {}
    for tag in ["grid", "directed", "drone", "unknown"]:
        b = [r for r in a if r["sample"] == tag]
        report[tag] = {
            "total": summary(b),
            **{
                m: summary([r for r in b if r["clip"] == m])
                for m in sorted({r["clip"] for r in b})
            },
        }
    Path("docs/m314-results.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    run()
