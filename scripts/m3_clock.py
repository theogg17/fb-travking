"""Check the M2.5 join contract and keep its historical state immutable."""

import argparse
import csv
import json
import math
from pathlib import Path

from scripts.check117092 import VIDEO_HASH, digest
from scripts.m3_track import TRACK_HASH


def audit(track, clock):
    cfg = json.loads(clock.read_text())
    expected = {
        "video": VIDEO_HASH,
        "clip": "117092",
        "width": 3840,
        "height": 1906,
        "frames": 6000,
        "time_base": "1/90000",
        "first_pts": 0,
        "pts_step": 3600,
        "fps": 25,
        "keys": ["frame", "pts"],
    }
    if any(cfg.get(k) != v for k, v in expected.items()):
        raise ValueError("Incompatible M2.5 manifest")
    emitted = 0
    with track.open() as f:
        rows = list(csv.DictReader(f))
    if len(rows) != cfg["frames"]:
        raise ValueError("Wrong length")
    for i, r in enumerate(rows):
        if (int(r["frame"]), int(r["pts"]), int(r["ms"]), r["time_base"]) != (
            i,
            i * 3600,
            i * 40,
            cfg["time_base"],
        ):
            raise ValueError(f"Bad clock at {i}")
        raw = [r[k] for k in ("x_px", "y_px", "score_raw")]
        if r["state"] == "unresolved" and raw == ["", "", ""]:
            continue
        if r["state"] != "candidate":
            raise ValueError(f"Bad state at {i}")
        x, y, q = map(float, raw)
        if not (0 <= x < cfg["width"] and 0 <= y < cfg["height"] and math.isfinite(q)):
            raise ValueError(f"Bad candidate at {i}")
        emitted += 1
    return {
        **expected,
        "ball_status": "experimental_px",
        "people_join_target": cfg["people"],
        "people_feature_source": TRACK_HASH,
        "ball_csv_sha256": digest(track),
        "candidates": emitted,
        "unresolved": len(rows) - emitted,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("track", type=Path)
    p.add_argument("--clock", type=Path, default=Path("docs/m25-clock.json"))
    print(json.dumps(audit(**vars(p.parse_args())), indent=2))
