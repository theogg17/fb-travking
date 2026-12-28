"""Predict held-out video before loading any evaluation labels."""

import numpy as np

from scripts.m315_model import OUT, TEST, TRAIN, fit, infer, sample


def selected(m):
    return "appearance" if m.startswith("SNMOT-") else "safe"


def run():
    models = fit({m: sample(m) for m in TRAIN})
    for name, clf in zip(["appearance", "velocity"], models):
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
        np.savez_compressed(OUT / f"{name}.npz", **trees)
    for m in TEST:
        infer(m, models)


if __name__ == "__main__":
    run()
