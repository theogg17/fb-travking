"""Two classifiers trained on the same examples to isolate the value of motion."""

import json
import sys
from pathlib import Path

import numpy as np
from sklearn.ensemble import ExtraTreesClassifier

from scripts.m36_features import DEV, ROOT, TEST, TRAIN


def load(m):
    with np.load(ROOT / f"{m}.npz") as z:
        return z["x"], z["ok"], np.concatenate([z["f"], z["ctx"]], 2)


def examples(m):
    if m not in TRAIN:
        raise ValueError("Reserved game")
    labels = json.loads(
        Path("docs/m3" + ("4" if m == TRAIN[0] else "5") + "-anchors.json").read_text()
    )
    if labels["match"] != m:
        raise ValueError("Wrong anchors")
    x, valid, features = load(m)
    centers = np.full((len(x), 2), np.nan)
    for seg in labels["segments"]:
        t, u, v = np.array(seg).T
        frames = np.arange(t[0], t[-1] + 1)
        centers[frames] = np.c_[np.interp(frames, t, u), np.interp(frames, t, v)]
    dist = np.linalg.norm(x - centers[:, None], axis=2)
    keep = valid & ((dist <= 3) | (dist >= 22))
    y = dist[keep] <= 3
    print(m, int(y.sum()), int((~y).sum()), flush=True)
    return features[keep], y


def fit():
    a, y = map(np.concatenate, zip(*(examples(m) for m in TRAIN)))
    if y.sum() < 100:
        raise ValueError("Too few positives")
    models = {}
    for key, k in [("visual", 58), ("sequence", 100)]:
        clf = ExtraTreesClassifier(
            n_estimators=128,
            min_samples_leaf=3,
            max_features=0.3,
            class_weight="balanced",
            random_state=36,
            n_jobs=2,
        )
        models[key] = clf.fit(a[:, :k], y)
    return models


def predict(models, m):
    if m not in (*DEV, TEST, "118577", "118578", "128058", "132831"):
        raise ValueError(m)
    x, valid, f = load(m)
    out = {}
    for name, model in models.items():
        a = np.zeros(valid.shape)
        a[valid] = np.round(
            model.predict_proba(f[valid, : model.n_features_in_])[:, 1], 6
        )
        out[name] = a
    np.savez(ROOT / f"pred-{m}.npz", x=x, **out)
    print(m, flush=True)


if __name__ == "__main__":
    models = fit()
    for m in sys.argv[1:]:
        predict(models, m)
