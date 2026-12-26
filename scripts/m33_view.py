"""Bundle all reviewed windows with synchronized frame-level overlays."""

import argparse
import base64
import json
from pathlib import Path

import cv2
import numpy as np

from scripts.m32_eval import digest, read_track, reference


def build(base, root, out):
    paths = [base, root / "guard.csv", root / "refined12.csv"]
    tracks = [read_track(p) for p in paths]
    data = []
    for part, folder in [
        ("final", "m32final"),
        ("check", "m32check"),
        ("reference", "m32"),
    ]:
        summary = json.loads(Path(f"docs/m33-{part}.json").read_text())
        path = Path(f"docs/m32-{part}.csv")
        if digest(path) != summary["reference_sha256"] or any(
            digest(p) != summary["methods"][m]["sha256"]
            for p, m in zip(paths, ["m31", "guard", "refined12"])
        ):
            raise ValueError("Input differs from report")
        rows = reference(path)
        folder = Path("runs") / folder
        origins = np.loadtxt(folder / "origins.csv", delimiter=",", dtype=int)
        for i, origin in enumerate(origins):
            seq = rows[20 * i : 20 * i + 20]
            frames = []
            for r in seq:
                t = int(r["frame"])
                im = cv2.imread(str(folder / f"{t}.png"))
                if im is None or im.shape != (500, 800, 3):
                    raise ValueError("Missing crop")
                crop = cv2.convertScaleAbs(im[90:410, 120:680], alpha=1.45)
                ok, jpeg = cv2.imencode(".jpg", crop, [1, 90])
                if not ok:
                    raise OSError()

                def local(point, origin=origin):
                    return (
                        (point - origin - [120, 90]).tolist()
                        if np.isfinite(point).all()
                        else None
                    )

                ref = (
                    local(np.array([int(r["x_px"]), int(r["y_px"])]))
                    if r["state"] == "visible"
                    else None
                )
                if ref and not (0 <= ref[0] < 560 and 0 <= ref[1] < 320):
                    raise ValueError(t)
                frames.append(
                    [
                        t,
                        ref,
                        int(r["diameter_px"] or 0),
                        [local(x[t]) for x in tracks],
                        base64.b64encode(jpeg).decode(),
                    ]
                )
            data.append([seq[0]["group"], frames])
    if len(data) != 36:
        raise ValueError("Incomplete sample")
    template = Path("templates/m33.html").read_text()
    out.write_text(template.replace("__DATA__", json.dumps(data, allow_nan=False)))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("base", "root", "out"):
        p.add_argument(k, type=Path)
    build(**vars(p.parse_args()))
