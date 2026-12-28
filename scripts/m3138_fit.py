"""Local rescoring trained only on the six development clips."""

import numpy as np
from sklearn.ensemble import ExtraTreesClassifier

from scripts.m313_model import geometry
from scripts.m3138_regions import DEST, EXTRA, FILES


def sample(m):
    if m not in FILES:
        raise ValueError("not development")
    f = np.load(DEST / (m + ".npy"))
    g, d = geometry(m)
    r = np.linalg.norm(f[:, :, :2] - g[:, None], axis=2) / d[:, None]
    hit = r <= 0.55
    keep = (f[:, :, 0] > 0) & (
        hit
        | (
            (r > 1.1)
            & (
                (np.arange(f.shape[1]) < 2)
                | (np.random.default_rng(138).random(r.shape) < 0.075)
            )
        )
    )
    return f[keep][:, 2:], hit[keep]


def fit(samples, test):
    if test in samples:
        raise ValueError("target leakage")
    if not set(samples) <= set(FILES):
        raise ValueError("reserved labels")
    x, y = map(np.concatenate, zip(*samples.values()))
    return ExtraTreesClassifier(
        n_estimators=80,
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=138,
        n_jobs=3,
    ).fit(x, y)


def score(m, clf):
    f = np.concatenate(
        [np.load(DEST / (k + m + ".npy")) for k in ("", "slow-")], axis=1
    )
    p = clf.predict_proba(f[:, :, 2:].reshape(-1, f.shape[2] - 2))[:, 1].reshape(
        f.shape[:2]
    )
    np.savez(
        DEST / ("probs-" + m + ".npz"),
        x=np.nan_to_num(f[:, :, :2]),
        p=np.where(f[:, :, 0] > 0, p.round(6), 0),
    )
    print(m, flush=True)


def run():
    samples = {m: sample(m) for m in FILES}
    for m in FILES:
        score(m, fit({k: v for k, v in samples.items() if k != m}, m))
    clf = fit(samples, None)
    trees = {}
    for i, e in enumerate(clf.estimators_):
        t = e.tree_
        v = t.value[:, 0]
        trees[str(i)] = np.c_[
            t.children_left,
            t.children_right,
            t.feature,
            t.threshold,
            v[:, 1] / v.sum(1),
        ]
    np.savez_compressed(DEST / "local.npz", **trees)
    for m in EXTRA:
        score(m, clf)


if __name__ == "__main__":
    run()
