"""Paired replay. Score visual observations only at original M3.12 tolerance."""

import json
from collections import Counter

import numpy as np

from scripts.m310_report import write
from scripts.m313_eval import pick
from scripts.m3138_merge import combine
from scripts.m3138_portable import export
from scripts.m3138_regions import ALL, DEST, FILES, ROOT, rows


def kinds(y, g, d):
    r = np.linalg.norm((y - g) * [4096 / 6500, 0.63], axis=1) / d
    return np.where(np.isnan(r), "empty", np.where(r <= 1, "hit", "wrong"))


def speed(g):
    i = np.arange(len(g))
    lo = np.maximum(0, i - 5)
    hi = np.minimum(i + 5, len(g) - 1)
    return np.linalg.norm(g[hi] - g[lo], axis=1) / (hi - lo)


def summary(data):
    out = {}
    for field in ("old", "verified", "fusion", "local", "without_legacy", "new"):
        a = Counter(r[field] for r in data)
        out[field] = {key: a[key] for key in ("hit", "wrong", "empty")}
    for label, rule in [
        ("slow", lambda r: r["speed"] <= 0.5),
        ("still", lambda r: r["speed"] <= 0.12),
        ("small", lambda r: r["diameter_4096"] < 6),
    ]:
        block = [r for r in data if rule(r)]
        out[label] = {
            "frames": len(block),
            **{
                k: sum(r[k] == "hit" for r in block)
                for k in ("old", "verified", "fusion", "local", "new")
            },
            "new_wrong": sum(r["new"] == "wrong" for r in block),
        }
    out["changes"] = dict(Counter(r["old"] + "_to_" + r["new"] for r in data))
    out["recovered_legacy"] = sum(
        r["legacy"] == "hit" and r["old"] != "hit" and r["new"] == "hit" for r in data
    )
    out["missed_legacy"] = sum(r["legacy"] == "hit" and r["old"] != "hit" for r in data)
    out["sources"] = {
        s: dict(Counter(r["new"] for r in data if r["source"] == s))
        for s in ("verified", "legacy", "local", "background")
    }
    return out


def run():
    ledger = rows(ROOT / "paired.csv")
    records = []
    report = {}
    for m in ALL:
        b = [r for r in ledger if r["clip"] == m]
        g = np.array([[float(r["reference_x"]), float(r["reference_y"])] for r in b])
        d = np.array([float(r["diameter_4096"]) for r in b])
        with np.load(DEST / f"probs-{m}.npz") as z:
            x, p = z["x"], z["p"]
        ids = combine(x, p)
        variants = {
            "verified": combine(x, p, False, False),
            "fusion": combine(x, p, False),
            "local": combine(x[:, :66], p[:, :66]),
            "without_legacy": combine(x, p, True, False),
            "new": ids,
        }
        status = {k: kinds(pick(x, j), g, d) for k, j in variants.items()}
        pred = export(x, p, ids)
        write(DEST / f"M3138_{m}.csv", pred)
        v = speed(g)
        block = []
        for i, r in enumerate(b):
            block.append(
                dict(
                    clip=m,
                    frame=i,
                    reference_x=g[i, 0],
                    reference_y=g[i, 1],
                    diameter_4096=d[i],
                    speed=v[i],
                    legacy=r["old"],
                    old=r["new"],
                    source=pred[i]["source"],
                    **{k: str(a[i]) for k, a in status.items()},
                )
            )
        report[m] = summary(block)
        records.extend(block)
        print(m, report[m]["new"], report[m]["slow"], flush=True)
    for cohort in ["dev", "replay"]:
        report[cohort] = summary(
            [r for r in records if (r["clip"] in FILES) == (cohort == "dev")]
        )
        print(cohort, report[cohort])
    write(DEST / "paired.csv", records)
    write(
        DEST / "regressions.csv",
        [r for r in records if r["old"] == "hit" and r["new"] != "hit"],
    )
    (DEST / "results.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    run()
