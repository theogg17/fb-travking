"""Post hoc source audit. Keep uncalibrated fallback proposals for review only."""

import json
from collections import Counter
from pathlib import Path

import numpy as np

from scripts.m314_score import OUT, classify, invert, point, rows, write


def conservative(r, drone):
    xy = invert(point(r), drone)
    # Reject malformed rows and synthetic padding.
    inside = (
        np.isfinite(xy).all()
        and min(xy) >= 0
        and xy[0] < (3840 if drone else 4096)
        and xy[1] < (2160 if drone else 1080)
    )
    valid = inside and r["state"] == "visual" and r["source"] == "verified"
    return xy if valid else np.full(2, np.nan)


def run():
    ledger = rows(OUT / "ledger.csv")
    checked = []
    for m in sorted({r["clip"] for r in ledger}):
        drone = m.startswith("D_")
        with np.load(OUT / f"peaks-{m}.npz") as data:
            peaks = data["xy"]
        if peaks.shape != (750, 128, 2):
            raise ValueError("peaks")
        block = [r for r in ledger if r["clip"] == m]
        base = rows(OUT / f"base-{m}.csv")
        review = []
        for i, (r, b) in enumerate(zip(block, base, strict=True)):
            if int(b["frame"]) != i or int(r["frame"]) != i:
                raise ValueError("alignment")
            xy = conservative(b, drone)
            keep = np.isfinite(xy).all()
            review.append(
                {
                    "frame": i,
                    "original": r["original"],
                    "x_px": xy[0] if keep else "",
                    "y_px": xy[1] if keep else "",
                    "state": "visual" if keep else "unresolved",
                    "projection": "blocked",
                    "review_x": r["context_x"] if not keep else "",
                    "review_y": r["context_y"] if not keep else "",
                }
            )
            if r["sample"] == "unknown":
                continue
            ref = [float(r[k]) for k in ("x", "y", "diameter")] + [r["sample"]]
            pts = peaks[i]
            pts = invert(pts[pts[:, 0] > 0], drone)
            inside = np.linalg.norm(pts - ref[:2], axis=1) <= ref[2]
            checked.append(
                {
                    "clip": m,
                    "frame": i,
                    "sample": r["sample"],
                    "candidate": int(inside.any()),
                    "prior": r["prior"],
                    "base": r["base"],
                    "source": b["source"],
                    "verified_only": classify(xy, ref)[0],
                }
            )
        write(OUT / f"review-{m}.csv", review)
    write(OUT / "audit.csv", checked)
    results = {}
    for tag in ["grid", "directed", "drone"]:
        a = [r for r in checked if r["sample"] == tag]
        results[tag] = {
            "n": len(a),
            "candidate": sum(r["candidate"] for r in a),
            "candidate_but_not_prior": sum(
                r["candidate"] and r["prior"] != "hit" for r in a
            ),
            "source": dict(Counter(r["source"] + "_" + r["base"] for r in a)),
            "verified_only": dict(Counter(r["verified_only"] for r in a)),
        }
    Path("docs/m314-audit.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    run()
