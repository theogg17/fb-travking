"""Retrospective explanation of a missed arc, never used by inference."""

import json

import numpy as np

from scripts.m37_flight import arcs
from scripts.m310_report import ROOT, point, read, reference


def inspect():
    match = "128058"
    labels = reference(match, True)
    frames = np.array([int(r["frame"]) for r in labels])
    ref = np.array([point(r) for r in labels])
    sky = read(match)
    # Reference-assisted nearest neighbours are a diagnostic upper bound.
    dist = np.linalg.norm(sky[frames, :, :2] - ref[:, None, :], axis=2)
    idx = dist.argmin(axis=1)
    best = sky[frames, idx]
    h = frames - frames.mean()
    design = np.c_[np.ones(len(h)), h, h**2]
    coef = np.linalg.lstsq(design, best[:, :2], rcond=None)[0]
    err = np.linalg.norm(design @ coef - best[:, :2], axis=1)
    diameter = np.array([float(r["diameter_px"]) for r in labels])
    overlap = []
    for t, xy, _, _ in arcs(sky):
        _, i, j = np.intersect1d(t, frames, return_indices=True)
        if len(i):
            overlap.append(
                int((np.linalg.norm(xy[i] - ref[j], axis=1) <= diameter[j]).sum())
            )
    return {
        "frames": len(frames),
        "near": int((dist.min(axis=1) <= diameter).sum()),
        "above_score_floor": int((best[:, 2] > 10).sum()),
        "outside_ground_search": int(best[:, 4].sum()),
        "proposed_arcs_overlapping_time": len(overlap),
        "max_near_points_per_proposed_arc": max(overlap, default=0),
        "reference_assisted_fit": {
            "p90_residual_px": round(float(np.percentile(err, 90)), 3),
            "mid_speed_px_per_frame": round(float(np.linalg.norm(coef[1])), 3),
            "vertical_quadratic": round(float(coef[2, 1]), 4),
        },
    }


if __name__ == "__main__":
    ROOT.mkdir(parents=True, exist_ok=True)
    (ROOT / "flight.json").write_text(json.dumps(inspect(), indent=2) + "\n")
