"""Transfer model. Clip-level splits, never use absolute positions as inputs."""

from pathlib import Path

import numpy as np
from sklearn.ensemble import ExtraTreesClassifier

from scripts.m313_track import decode
from scripts.m314_broadcast import convert
from scripts.m314_score import invert, rows, write
from scripts.m315_features import OUT, describe
from scripts.m315_fetch import DRONE, TV

PANO = ["118576", "118577", "128057"]
TRAIN = ["SNMOT-060", "SNMOT-061"] + [
    f"D_20220220_1_{t:04}_{t + 30:04}" for t in (300, 900, 1500)
]
TEST = DRONE + TV + [m + "-90" for m in PANO]
ARMS = ["original", "appearance", "trajectory", "context", "safe"]


def source(m, xy):
    return convert(xy) if m.startswith("SNMOT") else invert(xy, m.startswith("D_"))


def development(m):
    if m not in TRAIN + PANO:
        raise ValueError("reserved")
    file = "broadcast" if m.startswith("SNMOT") else "ledger"
    return {
        int(r["frame"]): (
            float(r["x"]),
            float(r["y"]),
            float(r["diameter"]),
            r.get("sample", "tv"),
        )
        for r in rows(Path("runs/m314") / (file + ".csv"))
        if r["clip"] == m and r["x"]
    }


def inputs(m):
    with np.load(OUT / (m + ".npz")) as z:
        f = z["features"]
    with np.load(OUT / f"aux-{m}.npz") as z:
        a = {k: z[k] for k in z.files}
    xy = f[:, :, :2]
    feat = np.concatenate([describe(f), a["vel"]], axis=2)
    return xy, feat, a


def sample(m):
    if m not in TRAIN:
        raise ValueError("not a training clip")
    xy, feat, a = inputs(m)
    truth = development(m)
    ref = np.array([truth.get(i, [np.nan] * 3)[:3] for i in range(len(xy))])
    d = np.linalg.norm(source(m, xy) - ref[:, None, :2], axis=2) / ref[:, 2, None]
    pos = d <= 0.52
    rng = np.random.default_rng(315)
    neg = (d > 1.15) & (
        (rng.random(d.shape) < 0.05)
        | (np.arange(d.shape[1]) < 4)
        | (a["p"] > 0.2)
        | ((a["vel"][:, :, 0] < 4) & (rng.random(d.shape) < 0.18))
    )
    select = (pos | neg) & (xy[:, :, 0] > 0)
    return feat[select], pos[select]


def fit(data, exclude=None):
    if any(m not in TRAIN for m in data):
        raise ValueError("training partition")
    x, y = map(np.concatenate, zip(*(v for m, v in data.items() if m != exclude)))
    models = []
    for width in [x.shape[1] - 5, x.shape[1]]:
        clf = ExtraTreesClassifier(
            n_estimators=48,
            min_samples_leaf=2,
            max_features="sqrt",
            random_state=315,
            n_jobs=2,
            class_weight="balanced",
        )
        models.append(clf.fit(x[:, :width], y))
    return models


def predict_proba(models, feat, valid):
    result = []
    for clf in models:
        w = clf.n_features_in_
        y = clf.predict_proba(feat[:, :, :w].reshape(-1, w))[:, 1].reshape(valid.shape)
        result.append(np.where(valid, y.round(6), 0))
    return result


def trajectories(xy, score, threshold=0.31, opening=1.3):
    # Require motion or strong appearance, reject isolated jumps.
    ids = decode(xy, score, threshold=threshold, opening=opening)
    t = np.flatnonzero(ids >= 0)
    if len(t):
        dt = np.diff(t)
        d = np.linalg.norm(np.diff(xy[t, ids[t]], axis=0), axis=1)
        for seg in np.split(t, np.flatnonzero((dt > 5) | (d > 60 * dt)) + 1):
            pt = xy[seg, ids[seg]]
            if len(seg) < 5 or np.linalg.norm(np.ptp(pt, axis=0)) < 8:
                ids[seg] = -1
    return ids


def choose(xy, vis, motion, aux):
    valid = xy[:, :, 0] > 0
    # Uncertain motion can still be supported by appearance at contact.
    q = np.where(valid, np.clip(0.75 * motion + 0.25 * vis, 0, 1), 0)
    ctx = np.where(q >= 0.065, np.clip(q + 0.6 * aux["ctx"], 0, 1), 0)
    ids = {
        "original": aux["final"],
        "appearance": trajectories(xy, vis),
        "trajectory": trajectories(xy, q),
        "context": trajectories(xy, ctx),
    }
    backward = trajectories(xy[::-1], ctx[::-1])[::-1]
    idx = ids["context"]
    ids["safe"] = np.where(
        (backward == idx) & (ctx[np.arange(len(idx)), idx] >= 0.2), idx, -1
    )
    return ids


def infer(m, models):
    xy, f, a = inputs(m)
    v, t = predict_proba(models, f, xy[:, :, 0] > 0)
    np.savez_compressed(
        OUT / f"scores-{m}.npz", vis=v.astype("f"), motion=t.astype("f")
    )
    ids = choose(xy, v, t, a)
    rec = []
    for i in range(len(xy)):
        r = {
            "frame": i,
            "source_frame": i + 2250
            if m.endswith("-90")
            else 750 + i
            if m in PANO
            else round(i * 2997 / 2500)
            if m.startswith("D_")
            else i,
        }
        for name, arr in ids.items():
            k = int(arr[i])
            r[name + "_id"] = k
            r[name + "_x"], r[name + "_y"] = source(m, xy[i, k]) if k >= 0 else ("", "")
        rec.append(r)
    write(OUT / f"pred-{m}.csv", rec)
    print(m, flush=True)


def run():
    train = {m: sample(m) for m in TRAIN}
    for m in TRAIN:
        infer(m, fit(train, m))
    models = fit(train)
    for m in PANO:
        infer(m, models)


if __name__ == "__main__":
    run()
