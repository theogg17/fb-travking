"""Competing motion hypotheses over observed peaks. No reference data."""

import sys
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist

from scripts.m37_sky import profile, read

ROOT = Path("runs/m311")


def candidates(m):
    sky = read(m)
    small = np.load(f"runs/m38/small-{m}.npy")
    if len(sky) != len(small) or len(sky) != profile(m)[1]:
        raise ValueError("Inconsistent clock")
    # Strong dark peaks are kept in the legacy tracker only.
    sky = sky.copy()
    sky[:, :, 2] = np.where(sky[:, :, 3] == 0, sky[:, :, 2] + 6, 0)
    v = np.concatenate((small, sky[:, :, :3]), axis=1).astype(float)
    v = np.concatenate(
        [
            v,
            np.broadcast_to(np.arange(v.shape[1]) >= small.shape[1], v.shape[:2])[
                :, :, None
            ],
        ],
        2,
    )
    return v


def build(v):
    # Each incoming edge carries a distinct velocity hypothesis. A missing
    # intermediate peak is allowed. Backtracking uses all future evidence.
    hist = []
    nodes = []
    count = 0
    initial = {}
    pts = [np.flatnonzero((p[:, 2] >= 60) & (p[:, 0] > 0)) for p in v]
    for t, jj in enumerate(pts):
        links = []
        for dt in (1, 2):
            if t < dt:
                continue
            ii = pts[t - dt]
            d = cdist(v[t - dt, ii, :2], v[t, jj, :2]) / dt
            a, b = np.where(d <= 43)
            if not len(a):
                continue
            i, j = ii[a], jj[b]
            vel = (v[t, j, :2] - v[t - dt, i, :2]) / dt
            weight = np.zeros(len(i))
            parent = np.full(len(i), -1, int)
            prev = hist[t - dt]
            if prev is not None:
                end, pv, score, ids = prev
                a, b = np.where(i[:, None] == end)
                err = np.linalg.norm(vel[a] - pv[b], axis=1)
                val = score[b] - 0.14 * err - 0.38 * (dt - 1)
                ok = (err < 5.8) & (val > 0)
                a, b, val = a[ok], b[ok], val[ok]
                np.maximum.at(weight, a, val)
                use = weight[a] == val
                parent[a[use]] = ids[b[use]]
            weight += np.clip(v[t, j, 2] / 100, 0.55, 1.3)
            ids = np.arange(count, count + len(j))
            if t == dt:
                initial.update(zip(ids, i))
            count += len(j)
            nodes.append(np.column_stack((np.full(len(j), t), j, parent, weight)))
            links.append((j, vel, weight, ids))
        hist.append(tuple(map(np.concatenate, zip(*links))) if links else None)
    if not nodes:
        return
    graph = np.concatenate(nodes)
    used = np.zeros(v.shape[:2], bool)
    for k in np.argsort(-graph[:, 3], kind="stable"):
        if graph[k, 3] < 7:
            break
        seq = []
        while k >= 0:
            edge = k
            t, j, k = map(int, graph[k, :3])
            if used[t, j]:
                # At an exact crossing two equal observations can have shared
                # the same optimal predecessor. Consume the other copy once.
                copies = np.flatnonzero((v[t] == v[t, j]).all(1) & ~used[t])
                if not len(copies):
                    break
                j = copies[0]
            seq.append((t, j))
            if edge in initial and not used[0, initial[edge]]:
                seq.append((0, initial[edge]))
        if len(seq) < 8:
            continue
        t, j = np.array(seq[::-1]).T
        used[t, j] = True
        xy = v[t, j, :2]
        if np.linalg.norm(np.ptp(xy, axis=0)) < 22:
            continue
        yield np.c_[t, v[t, j]]


def run(m):
    ROOT.mkdir(exist_ok=True, parents=True)
    paths = [np.c_[np.full(len(p), i), p] for i, p in enumerate(build(candidates(m)))]
    np.save(
        ROOT / f"paths-{m}.npy", np.concatenate(paths) if paths else np.empty((0, 6))
    )
    print(m, len(paths), flush=True)


if __name__ == "__main__":
    for m in sys.argv[1:]:
        run(m)
