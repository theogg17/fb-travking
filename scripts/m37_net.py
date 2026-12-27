"""Ball candidate verifier with image patches and temporal features, CPU only."""

import json
import sys
from pathlib import Path

import numpy as np
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from scripts.m36_features import TRAIN, blocks
from scripts.m36_model import load
from scripts.m37_sky import ROOT


def patch(p):
    y = p[:, :2304].reshape(-1, 48, 48).astype("f")
    crop = y[:, 8:40, 8:40].reshape(-1, 16, 2, 16, 2).mean((2, 4)).reshape(-1, 256)
    return (crop - crop.mean(1, keepdims=True)) / np.maximum(
        12, crop.std(1, keepdims=True)
    )


def dataset(m):
    x, valid, f = load(m)
    i = 0
    for u, s, p in blocks(m):
        end = i + len(u)
        if not np.array_equal(u, x[i:end]):
            raise ValueError("Misaligned crops")
        a, b = np.where(valid[i:end])
        yield a + i, b, np.c_[f[a + i, b], patch(p[a, b])]
        i = end


def examples(m):
    if m not in TRAIN:
        raise ValueError("Reserved match")
    doc = json.loads(
        Path("docs/m3" + ("4" if m == TRAIN[0] else "5") + "-anchors.json").read_text()
    )
    if doc["match"] != m:
        raise ValueError("Wrong game")
    x, _, _ = load(m)
    target = np.full((len(x), 2), np.nan)
    for seg in doc["segments"]:
        t, u, v = np.array(seg).T
        j = np.arange(t[0], t[-1] + 1)
        target[j] = np.c_[np.interp(j, t, u), np.interp(j, t, v)]
    for i, j, f in dataset(m):
        d = np.linalg.norm(x[i, j] - target[i], axis=1)
        keep = (d <= 3) | (d >= 22)
        yield f[keep], d[keep] <= 3


def train():
    x, y = map(np.concatenate, zip(*(batch for m in TRAIN for batch in examples(m))))
    norm = StandardScaler().fit(x)
    a = np.clip(norm.transform(x), -4, 4)
    model = MLPClassifier(
        hidden_layer_sizes=(64, 16),
        random_state=37,
        max_iter=50,
        batch_size=256,
        n_iter_no_change=5,
    )
    model.fit(a, y, sample_weight=np.where(y, 5.0, 1.0))
    hard = (~y) & (model.predict_proba(a)[:, 1] > 0.08)
    print("train", sum(y), sum(~y), sum(hard), flush=True)
    model = MLPClassifier(
        hidden_layer_sizes=(64, 16),
        random_state=37,
        max_iter=60,
        batch_size=256,
        n_iter_no_change=6,
    )
    model.fit(a, y, sample_weight=np.where(y, 5.0, np.where(hard, 4.0, 1.0)))
    return norm, model


def predict(m, norm, model):
    x, _, _ = load(m)
    p = np.zeros(x.shape[:2])
    for i, j, f in dataset(m):
        p[i, j] = model.predict_proba(np.clip(norm.transform(f), -4, 4))[:, 1]
    np.save(ROOT / f"net-{m}.npy", p.round(6))
    print(m, flush=True)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        pair = train()
        for m in sys.argv[1:]:
            predict(m, *pair)
