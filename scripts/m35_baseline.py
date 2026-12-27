"""Apply the unchanged M3.4 external detector and path settings to another external clip."""

import numpy as np

from scripts import m34_external as ext
from scripts.m34_paths import methods
from scripts.m34_visual import ROOT, features, train
from scripts.m35_extract import ROOT as OUT
from scripts.m35_extract import profile


def extract(m):
    if m not in ("132877", "128057", "118577", "118578", "128058", "132831", "118576"):
        raise ValueError("Unknown external clip")
    spec = profile(m)
    ext.CONFIG[m] = spec
    try:
        ext.run(m)
    finally:
        del ext.CONFIG[m]


def run(m="132877"):
    extract(m)
    if m == "118576":
        return
    clf = train()
    rows = []
    for j in range(12):
        with np.load(ROOT / m / f"{j:02}.npz") as z:
            s = z["s"]
            p = clf.predict_proba(features(z["patch"].reshape(-1, 3456)))[:, 1].reshape(
                s.shape
            )
            p[s <= -900] = 0
            rows.append((z["xy"], s, np.round(p, 6)))
    x, s, p = map(np.concatenate, zip(*rows))
    out = {"xy": x}
    for name, q, idx in methods(x, s, p, external=True):
        if name in ("fusion_paths_12", "fusion_paths_27"):
            pred = x[np.arange(len(x)), idx].astype(float)
            pred[idx < 0] = np.nan
            out[name] = pred
    OUT.mkdir(exist_ok=True, parents=True)
    np.savez(OUT / f"base-{m}.npz", **out)


if __name__ == "__main__":
    import sys

    run(*sys.argv[1:])
