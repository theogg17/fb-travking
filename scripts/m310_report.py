"""Score fixed windows separately from directed event extensions."""

import csv
import json
from collections import Counter
from itertools import groupby
from pathlib import Path

import numpy as np

from scripts.check117092 import digest
from scripts.m35_track import inputs
from scripts.m37_sky import profile, read
from scripts.m37_view import point
from scripts.m39_report import evaluate
from scripts.m39_review import ROOT as OLD

MATCHES = ("118578", "128058", "132831")
ROOT = Path("runs/m310")
VERSIONS = (
    "m35",
    "m36",
    "before_sky",
    "m37",
    "small_full",
    "joint_full",
    "shift_safe",
    "m38",
    "m39",
)


def rows(path):
    with Path(path).open() as f:
        return list(csv.DictReader(f))


def write(path, records):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(records[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(records)


def reference(m, events=False):
    grid = rows(f"docs/m310-{m}.csv")
    expected = [(u, t) for u in range(150, 5900, 300) for t in range(u - 5, u + 6)]
    if [(int(r["window"]), int(r["frame"])) for r in grid] != expected:
        raise ValueError("Incomplete reference")
    if events:
        extra = [r for r in rows("docs/m310-events.csv") if r["match"] == m]
        grid = sorted(
            extra + [r for r in grid if r["window"] in {z["window"] for z in extra}],
            key=lambda r: int(r["frame"]),
        )
    seen = set()
    for r in grid:
        t = int(r["frame"])
        if t in seen or not 0 <= t < profile(m)[1] or r["match"] != m:
            raise ValueError("Reference clock")
        seen.add(t)
        if r["state"] == "visible":
            if not (
                0 < float(r["diameter_px"]) <= 50
                and (point(r) >= 0).all()
                and (point(r) < [4096, 1080]).all()
            ):
                raise ValueError("Bad mark")
        elif r["state"] not in ("uncertain", "occluded", "absent") or any(
            r[k] for k in ("x_px", "y_px", "diameter_px")
        ):
            raise ValueError("Bad visibility")
    return grid


def classify(r, xy):
    if r["state"] != "visible":
        return r["state"]
    if np.isnan(xy).all():
        return "empty"
    if not np.isfinite(xy).all():
        raise ValueError("Partial point")
    return (
        "hit" if np.linalg.norm(xy - point(r)) <= float(r["diameter_px"]) else "wrong"
    )


def metrics(records, version):
    counts = Counter(r[version] for r in records)
    hits, wrong, miss = counts["hit"], counts["wrong"], counts["empty"]
    return {"hits": hits, "wrong": wrong, "empty": miss, "visible": hits + wrong + miss}


def episodes(records):
    """Runs end at gaps. Measure time to first hit, including intervening abstentions."""
    out = []
    for i, r in enumerate(records):
        if r["m39"] != "wrong" or (i and records[i - 1]["m39"] == "wrong"):
            continue
        end = i
        while end < len(records) and records[end]["m39"] == "wrong":
            end += 1
        j = end
        while j < len(records) and records[j]["m39"] in ("empty", "wrong"):
            j += 1
        recovered = j < len(records) and records[j]["m39"] == "hit"
        out.append(
            {
                "start": r["frame"],
                "wrong_ms": (end - i) * 40,
                "to_hit_ms": (j - i) * 40 if recovered else None,
            }
        )
    return out


def window(records):
    a = records[0]
    if any(
        v["frame"] != a["frame"] + i
        or v["match"] != a["match"]
        or v["window"] != a["window"]
        for i, v in enumerate(records)
    ):
        raise ValueError("Window gap")
    gaps = episodes(records)
    return dict(
        match=a["match"],
        window=a["window"],
        situation=a["situation"],
        **metrics(records, "m39"),
        previous_hits=metrics(records, "m38")["hits"],
        max_wrong_ms=max((x["wrong_ms"] for x in gaps), default=0),
        censored=sum(x["to_hit_ms"] is None for x in gaps),
        any_candidate=sum(r["near"] for r in records),
        estimated=sum(r["estimate"] in ("hit", "wrong") for r in records),
    )


def detail(ref, tracks, est, pools):
    result = []
    for r in ref:
        i = int(r["frame"])
        pos = tracks["m39"][i]
        d = {
            "match": r["match"],
            "window": int(r["window"]),
            "frame": i,
            "situation": r["situation"],
        }
        d.update({k: classify(r, a[i]) for k, a in tracks.items()})
        d["estimate"] = classify(r, est[i])
        visible = r["state"] == "visible"
        d["half_hit"] = int(
            visible and np.linalg.norm(pos - point(r)) <= float(r["diameter_px"]) / 2
        )
        for name, pool in pools.items():
            d[name] = int(
                visible
                and np.any(
                    np.linalg.norm(pool[i] - point(r), axis=1)
                    <= float(r["diameter_px"])
                )
            )
        d["near"] = int(any(d[name] for name in pools))
        # Compare proximity with the same pools at unrelated times within the clip.
        d["near_half"] = int(
            visible
            and any(
                np.any(
                    np.linalg.norm(pool[i] - point(r), axis=1)
                    <= float(r["diameter_px"]) / 2
                )
                for pool in pools.values()
            )
        )
        d["control_hits"] = sum(
            int(
                visible
                and any(
                    np.any(
                        np.linalg.norm(
                            pool[(i + offset) % len(pool)] - point(r), axis=1
                        )
                        <= float(r["diameter_px"])
                    )
                    for pool in pools.values()
                )
            )
            for offset in (-1500, -750, 750, 1500)
        )
        result.append(d)
    return result


def summary(records):
    visible = [r for r in records if r["m39"] in ("hit", "empty", "wrong")]
    return {
        "scores": {v: metrics(records, v) for v in VERSIONS},
        "uncertain": sum(r["m39"] == "uncertain" for r in records),
        "half_hits": sum(r["half_hit"] for r in visible),
        "estimates": dict(
            Counter(r["estimate"] for r in visible if r["estimate"] != "empty")
        ),
        "pool_on_misses": dict(
            Counter(
                "near" if r["near"] else "none" for r in visible if r["m39"] != "hit"
            )
        ),
        "pool_half_on_misses": sum(
            r["near_half"] for r in visible if r["m39"] != "hit"
        ),
        "control_hits_on_misses": sum(
            r["control_hits"] for r in visible if r["m39"] != "hit"
        ),
        "situations": {
            a: metrics([r for r in visible if r["situation"] == a], "m39")
            for a in sorted({r["situation"] for r in visible})
        },
        "transitions": dict(Counter(r["m38"] + "_to_" + r["m39"] for r in visible)),
    }


def native(m, p):
    if m != "132831" or not np.isfinite(p).all():
        return p
    if not 670 <= p[0] < 3426:
        return np.full(2, np.nan)
    return (np.asarray(p) - [670, 0] + 0.5) * [3840 / 2756, 1504 / 1080] - 0.5


def export_native(m, predictions):
    first = 88290 if m == "132831" else profile(m)[2]
    out = []
    for i, r in enumerate(predictions):
        a = {
            "frame": i,
            "ms": i * 40,
            "original_pts": first + 3600 * i,
            "time_base": "1/90000",
            "state": r["state"],
        }
        for prefix in ("", "estimated_"):
            xy = native(m, point(r, prefix))
            for k, v in zip("xy", xy):
                a[prefix + k + "_px"] = round(v, 3) if np.isfinite(v) else ""
        a["padding"] = int(any(r[k] and a[k] == "" for k in ("x_px", "estimated_x_px")))
        a["projection"] = "blocked" if a["padding"] else r["projection"]
        out.append(a)
    write(ROOT / f"native-{m}.csv", out)


def reappearance(records):
    hidden = [i for i, r in enumerate(records) if r["m39"] == "occluded"]
    if not hidden:
        return None
    i = hidden[-1] + 1
    while i < len(records) and records[i]["m39"] == "uncertain":
        i += 1
    j = i
    while j < len(records) and records[j]["m39"] in ("wrong", "empty"):
        j += 1
    found = j < len(records) and records[j]["m39"] == "hit"
    return {
        "first_visible": records[i]["frame"]
        if i < len(records) and records[i]["m39"] in ("wrong", "empty", "hit")
        else None,
        "hit_delay_ms": (j - i) * 40 if found else None,
        "censored": not found,
        "followup_visible_frames": j - i + int(found),
    }


def run():
    ROOT.mkdir(parents=True, exist_ok=True)
    for line in Path("docs/m310.sha256").read_text().splitlines():
        sha, file = line.split()
        if digest(Path(file)) != sha:
            raise ValueError(file)
    allrows = []
    windows = []
    events = []
    audits = {}
    with (ROOT / "jumps.csv").open("w") as f:
        jumps = csv.writer(f, lineterminator="\n")
        jumps.writerow(["match", "start", "end", "px_per_frame", "air"])
        for m in MATCHES:
            ref = reference(m)
            audits[m] = evaluate(m, jumps, ref)
            pred = rows(OLD / f"M39_{m}.csv")
            export_native(m, pred)
            with (
                np.load(f"runs/m36/tracks-{m}.npz") as a,
                np.load(f"runs/m38/arms-{m}.npz") as b,
                np.load(f"runs/m37/arms-{m}.npz") as c,
            ):
                tracks = {
                    "m35": a["m35"],
                    "m36": a["selected"],
                    "before_sky": c["motion"],
                    "m37": b["m37"],
                    "small_full": b["small_full"],
                    "joint_full": b["joint_full"],
                    "shift_safe": b["shift_safe"],
                    "m38": b["selected"],
                    "m39": np.array([point(r) for r in pred]),
                }
            est = np.array([point(r, "estimated_") for r in pred])
            pools = {
                "ground": inputs(m)[-1],
                "small": np.load(f"runs/m38/small-{m}.npy")[:, :, :2],
                "sky": read(m)[:, :, :2],
            }
            data = detail(ref, tracks, est, pools)
            allrows.extend(data)
            windows.extend(
                window(list(group))
                for _, group in groupby(data, key=lambda r: r["window"])
            )
            extra = detail(reference(m, True), tracks, est, pools)
            if extra:
                events.extend(extra)
    write(ROOT / "windows.csv", windows)
    write(ROOT / "grid.csv", allrows)
    write(ROOT / "events.csv", events)
    report = {"grid": summary(allrows), "matches": {}, "events": {}}
    for m in MATCHES:
        data = [r for r in allrows if r["match"] == m]
        check = summary(data)
        if check["scores"]["m39"]["hits"] != audits[m]["scores"]["m39"]["hits"]:
            raise ValueError("Score mismatch")
        report["matches"][m] = dict(
            **check, audit=audits[m], csv_sha256=digest(OLD / f"M39_{m}.csv")
        )
        extra = [r for r in events if r["match"] == m]
        if extra:
            report["events"][m] = dict(
                **window(extra),
                scores=summary(extra)["scores"],
                errors=episodes(extra),
                reappearance=reappearance(extra),
                occluded_frames=[r["frame"] for r in extra if r["m39"] == "occluded"],
                hit_frames=[r["frame"] for r in extra if r["m39"] == "hit"],
            )
    (ROOT / "results.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    run()
