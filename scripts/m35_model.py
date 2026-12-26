"""Fit only two training games, never reference positions from scored games."""

import json
from pathlib import Path

import numpy as np
from sklearn.ensemble import ExtraTreesClassifier

from scripts.m35_extract import ROOT, profile


def read(match, names):
    sha, n, _ = profile(match)
    chunks = []
    for t in range(0, n, 250):
        with np.load(ROOT / match / f"{t:05}.npz") as z:
            if str(z["video"]) != sha:
                raise ValueError("Wrong cache")
            blocks = [z[k] for k in names]
            if any(
                len(b) != min(250, n - t) or not np.isfinite(b).all() for b in blocks
            ):
                raise ValueError("Incomplete cache")
            chunks.append(blocks)
    return tuple(map(np.concatenate, zip(*chunks)))


def examples(match, path):
    anchors = json.loads(path.read_text())
    if match not in ("118575", "118576") or anchors["match"] != match:
        raise ValueError("Reserved match")
    obs, f = read(match, ["obs", "feat"])
    pos = np.full((len(obs), 2), np.nan)
    for segment in anchors["segments"]:
        t, x, y = np.array(segment).T
        if not (0 <= t[0] < t[-1] < len(obs) and np.all(np.diff(t) > 0)):
            raise ValueError("Broken anchor")
        k = np.arange(t[0], t[-1] + 1)
        pos[k] = np.c_[np.interp(k, t, x), np.interp(k, t, y)]
    d = np.linalg.norm(obs[:, :, :2] - pos[:, None], axis=2)
    ok = ((d <= 3) | (d >= 22)) & (obs[:, :, 0] > 0)
    y = d[ok] <= 3
    print(match, "positive", int(y.sum()), "negative", int((~y).sum()), flush=True)
    return f[ok], y


def train():
    X, y = map(
        np.concatenate,
        zip(
            examples("118575", Path("docs/m34-anchors.json")),
            examples("118576", Path("docs/m35-anchors.json")),
        ),
    )
    rng = np.random.default_rng(35)
    xs = [X]
    ys = [y]
    for _ in range(3):
        idx = y | (rng.random(len(y)) < 0.2)
        xs.append(
            X[idx] * rng.uniform(0.4, 1.2, (idx.sum(), 1))
            + rng.normal(0, 1.4, X[idx].shape)
        )
        ys.append(y[idx])
    model = ExtraTreesClassifier(
        n_estimators=112,
        random_state=35,
        n_jobs=2,
        class_weight="balanced",
        min_samples_leaf=3,
        max_features=0.35,
    )
    return model.fit(np.vstack(xs), np.concatenate(ys))


def predict(model, m):
    obs, feat = read(m, ["obs", "feat"])
    p = model.predict_proba(feat.reshape(-1, 52))[:, 1].reshape(obs.shape[:2])
    p[obs[:, :, 0] == 0] = 0
    np.savez(ROOT / f"visual-{m}.npz", obs=obs, p=np.round(p, 6))


if __name__ == "__main__":
    import sys

    clf = train()
    for m in sys.argv[1:]:
        predict(clf, m)
