"""Source-coordinate paired evaluation. Never count estimates as observations."""

import json
from collections import Counter
from pathlib import Path

import numpy as np

from scripts.m314_score import classify, digest, rows, write
from scripts.m316_extract import CHECK, DEV, OUT, PANO, N
from scripts.m316_track import base


def refs(m, t):
    if t in DEV:
        key = m + ("-90" if t == 2250 else "")
        return {
            int(r["frame"]): (
                float(r["x"]),
                float(r["y"]),
                float(r["diameter"]),
                r["sample"],
            )
            for name in ["dev", "test"]
            for r in rows(f"runs/m315/{name}.csv")
            if r["clip"] == key
        }
    extra = {
        int(r["frame"]): (
            float(r["x"]),
            float(r["y"]),
            float(r["diameter"]),
            r["sample"],
        )
        for r in rows("docs/m316-extra.csv")
        if r["clip"] == m and int(r["start"]) == t
    }
    if m == "118576":
        return extra
    file = "m36" if m == "128057" else "m37"
    a = extra
    for r in rows("docs/" + file + "-validation.csv"):
        i = int(r["frame"]) - t
        if 0 <= i < N and r["state"] == "visible":
            if i in a:
                raise ValueError("duplicate")
            a[i] = (
                float(r["x_px"]),
                float(r["y_px"]),
                float(r["diameter_px"]),
                "history",
            )
    return a


def score(m, t):
    b = base(m, t)
    obs = rows(OUT / f"track-{m}-{t}.csv")
    loose = rows(OUT / f"loose-{m}-{t}.csv")
    truth = refs(m, t)
    a = []
    for i, (r, q, u) in enumerate(zip(b, obs, loose, strict=True)):
        for item in [r, q, u]:
            if int(item["source_frame"]) != t + i or int(item["frame"]) != i:
                raise ValueError("time")
            if item["state"] not in ("observed", "estimated", "unresolved"):
                raise ValueError("state")
            if item["state"] == "unresolved":
                if item["x_px"] or item["y_px"]:
                    raise ValueError("unresolved coordinates")
            elif not (
                0 <= float(item["x_px"]) < 4096 and 0 <= float(item["y_px"]) < 1080
            ):
                raise ValueError("bounds")
        if r["x_px"] and any(
            item[k] != r[k] for item in [q, u] for k in ["state", "x_px", "y_px"]
        ):
            raise ValueError("baseline changed")
        if i not in truth:
            continue
        x, y, d, s = truth[i]
        row = {
            "clip": m,
            "start": t,
            "frame": i,
            "source_frame": t + i,
            "sample": s,
            "x": x,
            "y": y,
            "diameter": d,
            "origin": q["origin"],
        }
        for name, item in [("baseline", r), ("loose", u), ("selected", q)]:
            xy = (
                np.array([float(item[c + "_px"]) for c in "xy"])
                if item["state"] == "observed"
                else np.full(2, np.nan)
            )
            row[name], row[name + "_error"] = classify(xy, truth[i])
            for c, j in zip("xy", xy):
                row[name + "_" + c] = j if np.isfinite(j) else ""
        a.append(row)
    return a, Counter(r["origin"] for r in obs)


def stats(data):
    result = {"n": len(data)}
    for name in ["baseline", "loose", "selected"]:
        c = Counter(r[name] for r in data)
        result[name] = {k: c[k] for k in ["hit", "wrong", "empty"]}
        result[name]["half"] = sum(
            r[name + "_error"] != "" and r[name + "_error"] <= 0.5 for r in data
        )
    return result


def run():
    for line in Path("docs/m316-predictions.sha256").read_text().splitlines():
        h, p = line.split()
        if digest(Path(p)) != h:
            raise ValueError(p)
    report = {}
    for tag, starts in [("dev", DEV), ("test", CHECK)]:
        data = []
        by_clip = {}
        all_frames = []
        for m in PANO:
            for t in starts:
                a, count = score(m, t)
                by_clip[f"{m}-{t}"] = dict(stats(a), origins=count)
                data.extend(a)
                all_frames.extend(
                    dict(clip=m, start=t, **r) for r in rows(OUT / f"track-{m}-{t}.csv")
                )
        result = {
            k: stats([r for r in data if r["sample"] == k])
            for k in sorted({r["sample"] for r in data})
        }
        print(tag, result)
        report[tag] = {
            "samples": result,
            "by_clip": by_clip,
            "origins": Counter(r["origin"] for r in all_frames),
        }
        write(OUT / (tag + ".csv"), data)
        write(OUT / ("positions-" + tag + ".csv"), all_frames)
    Path("docs/m316-results.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    run()
