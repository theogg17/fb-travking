"""Learn only from 118575. No position, time or match identifier in features."""

import json
from pathlib import Path

import numpy as np
from sklearn.ensemble import ExtraTreesClassifier

ROOT = Path("runs/m34")


def features(p):
    a = p[:, :2304].reshape(-1, 48, 48).astype(np.float32)
    uv = p[:, 2304:].reshape(-1, 2, 24, 24).astype(np.float32)
    c = a[:, 23:26, 23:26].mean((1, 2))
    ans = []
    for r in [2, 3, 4, 5, 7, 10, 14, 19]:
        theta = np.arange(16) * np.pi / 8
        v = a[
            :,
            24 + np.rint(r * np.sin(theta)).astype(int),
            24 + np.rint(r * np.cos(theta)).astype(int),
        ]
        ans.extend(
            [
                c - v.mean(1),
                c - v.max(1),
                c - v.min(1),
                v.std(1),
                np.abs(v[:, :8] - v[:, 8:]).mean(1),
            ]
        )
    for r in [2, 4, 8]:
        v = uv[:, :, 12 - r : 13 + r, 12 - r : 13 + r]
        ans.extend(
            [
                *v.std((2, 3)).T,
                *((uv[:, :, 11:14, 11:14].mean((2, 3)) - v.mean((2, 3))).T),
            ]
        )
    return np.column_stack(ans)


def batches(match):
    if match not in ("117092", "117093", "118575"):
        raise ValueError("No profile")
    if match == "117092":
        with np.load(ROOT / "input.npz") as f:
            for j in range(12):
                block = slice(500 * j, 500 * j + 500)
                yield f["xy"][block], f["s"][block], np.load(ROOT / f"patch{j:02}.npy")
    else:
        for j in range(12):
            with np.load(ROOT / match / f"{j:02}.npz") as f:
                yield f["xy"], f["s"], f["patch"]


def augment(patches, y):
    from scipy.ndimage import gaussian_filter

    rng = np.random.default_rng(34)
    X = [features(patches)]
    Y = [y]
    for i in range(6):
        idx = np.flatnonzero(y | (rng.random(len(y)) < 0.32))
        b = patches[idx].astype(np.float32)
        scale = rng.uniform(0.3, 1.1, (len(idx), 1))
        for k, n, offset in ((0, 48, 0), (1, 24, 2304), (2, 24, 2880)):
            plane = b[:, offset : offset + n * n].reshape(-1, n, n)
            if i % 3:
                grid = (np.arange(n) - n // 2) / (1.4 if i % 3 == 1 else 1.95) + n // 2
                u = grid.astype(int)
                w = grid - u
                a = plane[:, u, :] * (1 - w[:, None]) + plane[:, u + 1, :] * w[:, None]
                plane[:] = a[:, :, u] * (1 - w) + a[:, :, u + 1] * w
            if i >= 3:
                plane[:] = gaussian_filter(plane, (0, 0.7, 0.7))
        b = (b - 128) * scale + 128 + rng.normal(0, 2, b.shape)
        X.append(features(b))
        Y.append(y[idx])
    return np.concatenate(X), np.concatenate(Y)


def train(aug=True):
    a = json.loads(Path("docs/m34-anchors.json").read_text())
    if a["match"] != "118575":
        raise ValueError("Reserved match")
    pos = np.full((6000, 2), np.nan)
    for seg in a["segments"]:
        t, x, y = np.array(seg).T
        k = np.arange(t[0], t[-1] + 1)
        pos[k] = np.c_[np.interp(k, t, x), np.interp(k, t, y)]
    X = []
    Y = []
    for j, (xy, s, p) in enumerate(batches(a["match"])):
        d = np.linalg.norm(xy - pos[500 * j : 500 * j + len(s), None], axis=2)
        ok = ((d <= 3) | (d >= 22)) & (s > -900)
        X.append(p[ok])
        Y.append(d[ok] <= 3)
    patches = np.concatenate(X)
    y = np.concatenate(Y)
    if y.sum() < 100:
        raise ValueError("Insufficient anchors")
    print("Training", int(y.sum()), int((~y).sum()), flush=True)
    model = ExtraTreesClassifier(
        n_estimators=128,
        random_state=34,
        n_jobs=2,
        class_weight="balanced",
        min_samples_leaf=3,
        max_features=0.4,
    )
    return model.fit(*augment(patches, y)) if aug else model.fit(features(patches), y)


def predict(model, match):
    rows = []
    for x, s, p in batches(match):
        prob = model.predict_proba(features(p.reshape(-1, 3456)))[:, 1].reshape(s.shape)
        prob[s <= -900] = 0
        rows.append((x, s, np.round(prob, 6)))
    xy, s, prob = map(np.concatenate, zip(*rows))
    np.savez(ROOT / f"features-{match}.npz", xy=xy, s=s, prob=prob)


if __name__ == "__main__":
    clf = train()
    for match in ["117092", "117093"]:
        predict(clf, match)
