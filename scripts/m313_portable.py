"""Export fitted trees as arrays and run one previously unseen 30 s panorama."""

import argparse
import tempfile
import time
from pathlib import Path

import numpy as np

from scripts.m310_report import write
from scripts.m313_native import EXTRA, ROOT, extract_video
from scripts.m313_predict import model, predict


class Forest:
    def __init__(self, path, count=64, width=127):
        self.width=width
        with np.load(path, allow_pickle=False) as z:
            self.trees = [z[k] for k in z.files]
        if len(self.trees) != count:
            raise ValueError("tree count")
        for tree in self.trees:
            if tree.ndim != 2 or tree.shape[1] != 5 or not np.isfinite(tree).all():
                raise ValueError("tree")
            branch = np.flatnonzero(tree[:, 0] >= 0)
            children = tree[branch, :2]
            if (
                (children <= branch[:, None]).any()
                or (children >= len(tree)).any()
                or (tree[branch, 2] < 0).any()
                or (tree[branch, 2] >= width).any()
                or (tree[:, :3] != np.floor(tree[:, :3])).any()
            ):
                raise ValueError("invalid node")

    def predict_proba(self, x):
        if x.shape[1] != self.width or not np.isfinite(x).all():
            raise ValueError("features")
        y = np.zeros(len(x))
        for tree in self.trees:
            idx = np.zeros(len(x), dtype=int)
            while True:
                live = np.flatnonzero(tree[idx, 0] >= 0)
                if not len(live):
                    break
                node = idx[live]
                right = x[live, tree[node, 2].astype(int)] > tree[node, 3]
                idx[live] = tree[node, right.astype(int)].astype(int)
            y += tree[idx, 4]
        y /= len(self.trees)
        return np.c_[1 - y, y]


def export(cache, path):
    clf = model(cache)
    trees = {}
    for i, est in enumerate(clf.estimators_):
        t = est.tree_
        v = t.value[:, 0, :]
        trees[str(i)] = np.c_[
            t.children_left,
            t.children_right,
            t.feature,
            t.threshold,
            v[:, 1] / v.sum(1),
        ]
    np.savez_compressed(path, **trees)
    portable = Forest(path)
    for m in EXTRA:
        with np.load(cache / (m + ".npz")) as z:
            actual = predict(portable, z["features"], z["people"])
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "check.csv"
            write(p, actual)
            if p.read_bytes() != (ROOT / f"M313_{m}.csv").read_bytes():
                raise ValueError(m)
        print(m, "verified", flush=True)


def run(video, weights, out):
    if out.exists():
        raise FileExistsError(out)
    with tempfile.TemporaryDirectory() as d:
        extract_video(video, Path(d), "input", False, time.perf_counter())
        with np.load(Path(d) / "input.npz") as z:
            actual = predict(Forest(weights), z["features"], z["people"])
        write(out, actual)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("weights", type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--export", type=Path)
    mode.add_argument("--video", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.export:
        export(args.export, args.weights)
    elif args.out:
        run(args.video, args.weights, args.out)
    else:
        parser.error("Specify --out")
