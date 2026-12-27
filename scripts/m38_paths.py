"""Independent ball hypotheses, including fast passes and low-contrast small peaks."""

import sys

import numpy as np

from scripts.m37_flight import arcs
from scripts.m38_small import ROOT


def candidates(m, extra):
    with np.load(f"runs/m36/pred-{m}.npz") as p:
        pt = p["x"]
        confidence = (p["visual"] + p["sequence"]) / 2
    n = len(pt)
    obs = np.zeros((n, 44, 5))
    # The leading detector is much less selective in the night profile.
    quality = confidence * (0.5 if m == "117092" else 1.0)
    order = np.argsort(-quality, axis=1, kind="stable")[:, :20]
    a = np.arange(n)[:, None]
    obs[:, :20, :2] = pt[a, order]
    obs[:, :20, 2] = 100 * quality[a, order]
    if extra:
        s = np.load(ROOT / f"small-{m}.npy")[:, :24]
        if len(s) != n:
            raise ValueError(m)
        obs[:, 20:, :3] = s
        obs[:, 20:, 3] = 1
    return obs


def run(m):
    for extra in (False, True):
        obs = candidates(m, extra)
        rows = []
        for j, (t, u, _, _) in enumerate(arcs(obs, ground=True)):
            match = (obs[t, :, :2] == u[:, None, :]).all(-1)
            idx = np.argmax(np.where(match, obs[t, :, 2], -np.inf), axis=1)
            rows.append(np.c_[np.full(len(t), j), t, u, obs[t, idx, 2:4]])
        np.save(
            ROOT / f"paths-{m}-{int(extra)}.npy",
            np.vstack(rows) if rows else np.empty((0, 6)),
        )
        print(m, extra, len(rows), flush=True)


if __name__ == "__main__":
    for m in sys.argv[1:]:
        run(m)
