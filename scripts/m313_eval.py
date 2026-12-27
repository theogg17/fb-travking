"""Paired visual-only ablations and development exports on SoccerTrack."""

import json
import sys
import time
from pathlib import Path

import numpy as np

from scripts.m312_score import OUT, digest, rows, write
from scripts.m313_model import FILES, geometry, split
from scripts.m313_native import ROOT
from scripts.m313_track import adaptive, decode, estimates, people, refine


def metrics(err, small):
    hit = err <= 1
    return {
        "hit": int(hit.sum()),
        "wrong": int((err > 1).sum()),
        "empty": int(np.isnan(err).sum()),
        "small": int(hit[small].sum()),
        "half": int((err <= 0.5).sum()),
    }


def pick(x, j):
    y = x[np.arange(len(x)), j].astype(float)
    y[j < 0] = np.nan
    return y


def evaluate(cache, m):
    start = time.perf_counter()
    with np.load(cache / (m + ".npz")) as z:
        features = z["features"]
        x = features[:, :, :2]
        a = people(z["people"], len(x))
        runtime = float(z["seconds"])
    with np.load(cache / ("scores-" + m + ".npz")) as z:
        p = z["body"]
        core = z["core"]
        runtime += float(z["body_predict"])
    j = decode(x, adaptive(features, p), a)
    selected = refine(x, p, j)
    y = pick(x, selected)
    est, kind = estimates(y, a)
    runtime += time.perf_counter() - start
    with np.load(cache / (m + "-scaled.npz")) as z:
        xs = z["features"][:, :, :2]
    with np.load(cache / ("scores-" + m + "-scaled.npz")) as z:
        ps = z["body"]

    def top(scores):
        return np.where(scores.max(1) >= 0.5, scores.argmax(1), -1)

    variants = {
        "scaled": pick(xs, decode(xs, ps)),
        "native": pick(x, decode(x, p)),
        "core": pick(x, decode(x, core)),
        "single": pick(x, top(p)),
        "agents": pick(x, decode(x, p, a)),
        "adaptive": pick(x, j),
        "fixed_refined": pick(x, refine(x, p, decode(x, p, a))),
        "without_agents": pick(x, refine(x, p, decode(x, adaptive(features, p)))),
        "selected": y,
        "estimated_only": est,
    }
    for v in (0.22, 0.32, 0.42, 0.52):
        variants[str(v)] = pick(x, refine(x, p, decode(x, p, a, v)))
    g, _d = geometry(m)
    gs, ds = geometry(m, True)
    oldpath = OUT / f"M311_{m}.csv"
    if (
        digest(oldpath)
        != json.loads(Path("docs/m312-results.json").read_text())[m]["sha256"]
    ):
        raise ValueError("Wrong baseline")
    old = rows(oldpath)
    r = np.array([[float(row[c] or "nan") for c in ("x_px", "y_px")] for row in old])
    r[:, 1] -= 224
    variants["baseline"] = r
    small = ds < 6
    scores = {}
    for key, v in variants.items():
        err = (
            np.linalg.norm(v - gs, axis=1) / ds
            if key in ("baseline", "scaled")
            else np.linalg.norm((v + 0.5) * [4096 / 6500, 0.63] - 0.5 - gs, axis=1) / ds
        )
        scores[key] = metrics(err, small)
    for key, candidates in [
        ("proposals_native", (x + 0.5) * [4096 / 6500, 0.63] - 0.5),
        ("proposals_scaled", xs),
    ]:
        err = np.linalg.norm(candidates - gs[:, None], axis=2).min(1) / ds
        scores[key] = metrics(np.where(err <= 1, err, np.nan), small)
    records = []
    evalrows = []

    def pair(v):
        return list(v) if np.isfinite(v).all() else ["", ""]

    for i, v in enumerate(y):
        if int(old[i]["frame"]) != i:
            raise ValueError("clock")
        xx, yy = pair(v)
        ex, ey = pair(est[i])
        obs = selected[i] >= 0
        if obs and ex != "":
            raise ValueError("mixed evidence")
        state = "visual" if obs else kind[i] or "unresolved"
        records.append(
            {
                "frame": i,
                "ms": i * 40,
                "x_px": xx,
                "y_px": yy,
                "state": state,
                "estimated_x_px": ex,
                "estimated_y_px": ey,
                "score": p[i, selected[i]] if obs else "",
                "source": "weak_peak"
                if obs and selected[i] != j[i]
                else "native"
                if obs
                else "",
                "projection": "blocked",
            }
        )
        target = (v + 0.5) * [4096 / 6500, 0.63] - 0.5
        e = np.linalg.norm(target - gs[i]) / ds[i]
        e0 = np.linalg.norm(r[i] - gs[i]) / ds[i]

        def tag(q):
            return "empty" if np.isnan(q) else "hit" if q <= 1 else "wrong"

        evalrows.append(
            {
                "clip": m,
                "frame": i,
                "old": tag(e0),
                "new": tag(e),
                "diameter": ds[i],
                "error": e if obs else "",
                "x": g[i, 0],
                "y": g[i, 1],
            }
        )
    path = ROOT / f"M313_{m}.csv"
    write(path, records)
    return (
        scores,
        evalrows,
        {"train": split(m), "seconds": round(runtime, 2), "sha256": digest(path)},
    )


def run(cache):
    ROOT.mkdir(exist_ok=True, parents=True)
    allrows = []
    result = {}
    meta = {}
    for m in FILES:
        scores, records, info = evaluate(cache, m)
        allrows.extend(records)
        result[m] = scores
        meta[m] = info
        print(m, scores["selected"], flush=True)
    total = {
        k: {col: sum(v[k][col] for v in result.values()) for col in scores[k]}
        for k in scores
    }
    print(total, flush=True)
    write(ROOT / "frames.csv", allrows)
    (ROOT / "results.json").write_text(
        json.dumps({"total": total, "clips": result, "metadata": meta}, indent=2) + "\n"
    )


if __name__ == "__main__":
    run(Path(sys.argv[1]))
