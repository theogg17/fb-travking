"""Cross-fit per complete clip. No absolute coordinates, timestamps or ID in features."""

import sys
import time
from pathlib import Path

import numpy as np
from sklearn.ensemble import ExtraTreesClassifier

from scripts.m312_run import DATA, FILES, ROOT, digest
from scripts.m312_score import reference


def geometry(m, scaled=False):
    g, d = map(np.array, zip(*reference(m)))
    g[:, 1] -= 224
    if not scaled:
        g = (g + 0.5) * [6500 / 4096, 1000 / 630] - 0.5
        d = d * 6500 / 4096
    return g, d


def training(f, m, scaled):
    g, d = geometry(m, scaled)
    r = np.linalg.norm(f[:, :, :2] - g[:, None], axis=2) / d[:, None]
    good = f[:, :, 0] > 0
    y = r <= 0.52
    # Sample negatives uniformly and keep the leading distractors.
    rng = np.random.default_rng(313)
    select = good & (
        y | ((r > 1.25) & ((rng.random(r.shape) < 0.045) | (np.arange(r.shape[1]) < 3)))
    )
    return f[select][:, 2:], y[select]


def split(test):
    if test not in FILES:
        raise ValueError(test)
    return [m for m in FILES if m != test]


def fit_predict(cache, scaled=False):
    for row in (ROOT / "docs/m312.sha256").read_text().splitlines():
        sha, path = row.split()
        if digest(DATA / Path(path).name) != sha:
            raise ValueError(path)
    tag = "-scaled" if scaled else ""
    train = {}
    for m in FILES:
        with np.load(cache / (m + tag + ".npz")) as z:
            train[m] = training(z["features"], m, scaled)
    for m in FILES:
        with np.load(cache / (m + tag + ".npz")) as z:
            f = z["features"]
        x, y = map(np.concatenate, zip(*(train[k] for k in split(m))))
        out = {}
        for key, n in [("core", 35), ("body", x.shape[1])]:
            if scaled and key == "core":
                continue
            start = time.perf_counter()
            clf = ExtraTreesClassifier(
                n_estimators=64,
                min_samples_leaf=2,
                random_state=313,
                n_jobs=3,
                class_weight="balanced",
                max_features="sqrt",
            )
            clf.fit(x[:, :n], y)
            t = time.perf_counter()
            p = clf.predict_proba(f[:, :, 2 : 2 + n].reshape(-1, n))[:, 1].reshape(
                f.shape[:2]
            )
            out[key] = np.where(f[:, :, 0] > 0, p.round(6), 0)
            out[key + "_train"] = t - start
            out[key + "_predict"] = time.perf_counter() - t
        np.savez(cache / ("scores-" + m + tag + ".npz"), **out)
        print(m, tag, y.sum(), flush=True)


if __name__ == "__main__":
    fit_predict(Path(sys.argv[1]), len(sys.argv) > 2)
