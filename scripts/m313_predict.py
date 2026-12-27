"""Fit on development clips only, export visual coordinates before opening evaluation labels."""

import sys
from pathlib import Path

import numpy as np
from sklearn.ensemble import ExtraTreesClassifier

from scripts.m310_report import write
from scripts.m313_eval import pick
from scripts.m313_model import FILES, training
from scripts.m313_native import EXTRA, ROOT
from scripts.m313_track import adaptive, decode, estimates, people, refine


def model(cache):
    samples = []
    for m in FILES:
        with np.load(cache / (m + ".npz")) as z:
            samples.append(training(z["features"], m, False))
    x, y = map(np.concatenate, zip(*samples))
    return ExtraTreesClassifier(
        n_estimators=64,
        min_samples_leaf=2,
        random_state=313,
        n_jobs=3,
        class_weight="balanced",
        max_features="sqrt",
    ).fit(x, y)


def predict(clf, features, lowres):
    x = features[:, :, :2]
    p = clf.predict_proba(features[:, :, 2:].reshape(-1, features.shape[2] - 2))[
        :, 1
    ].reshape(x.shape[:2])
    p = np.where(x[:, :, 0] > 0, p.round(6), 0)
    a = people(lowres, len(x))
    j = decode(x, adaptive(features, p), a)
    ids = refine(x, p, j)
    y = pick(x, ids)
    est, kind = estimates(y, a)
    records = []
    for i, v in enumerate(y):
        obs = ids[i] >= 0
        if obs and np.isfinite(est[i]).any():
            raise ValueError("mixed evidence")
        records.append(
            {
                "frame": i,
                "ms": i * 40,
                "x_px": v[0] if obs else "",
                "y_px": v[1] if obs else "",
                "state": "visual" if obs else kind[i] or "unresolved",
                "estimated_x_px": est[i, 0] if kind[i] else "",
                "estimated_y_px": est[i, 1] if kind[i] else "",
                "score": p[i, ids[i]] if obs else "",
                "source": "weak_peak"
                if obs and ids[i] != j[i]
                else "native"
                if obs
                else "",
                "projection": "blocked",
            }
        )
    return records


def run(cache):
    clf = model(cache)
    ROOT.mkdir(exist_ok=True, parents=True)
    for m in EXTRA:
        with np.load(cache / (m + ".npz")) as z:
            records = predict(clf, z["features"], z["people"])
        write(ROOT / f"M313_{m}.csv", records)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
