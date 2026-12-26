"""Paired exploration on the 31 old M3.1 points, independent of dense evaluation."""

import json
import time
from pathlib import Path

import av
import numpy as np
import onnxruntime as ort

from scripts.m3_onnx import MODEL, VIDEO_HASH, digest


def run():
    video = Path("data/117092.mp4")
    model = Path("runs/m3/y.onnx")
    if digest(video) != VIDEO_HASH or digest(model) != MODEL:
        raise ValueError("Unexpected input")
    points = np.loadtxt("docs/m3-points.csv", skiprows=1, delimiter=",", dtype=int)
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    session = ort.InferenceSession(str(model), opts, providers=["CPUExecutionProvider"])
    hits = np.zeros((2, 2), int)
    elapsed = 0
    with av.open(str(video)) as cap:
        stream = cap.streams.video[0]
        for t, x, y, d in points:
            cap.seek(int(t * 3600), stream=stream)
            frame = next(f for f in cap.decode(stream) if f.pts >= t * 3600)
            if frame.pts != t * 3600:
                raise ValueError("Bad seek")
            im = frame.to_ndarray(format="bgr24")[320:1600]
            rows = []
            for k, starts in enumerate(((0, 1280, 2560), (640, 1920))):
                for start in starts:
                    tile = im[:, start : start + 1280, ::-1].transpose(2, 0, 1)[None]
                    before = time.perf_counter()
                    pred = session.run(
                        None, {"images": np.ascontiguousarray(tile, np.float32) / 255}
                    )[0][0].T
                    elapsed += time.perf_counter() - before
                    top = pred[pred[:, 4].argsort()[::-1][:20]].copy()
                    top[:, 0] += start
                    top[:, 1] += 320
                    rows.extend(top)
                best = []
                for p in sorted(rows, key=lambda p: -p[4]):
                    if all(np.linalg.norm(p[:2] - q[:2]) > 10 for q in best):
                        best.append(p)
                    if len(best) == 6:
                        break
                for i, n in enumerate((1, 6)):
                    hits[k, i] += any(
                        np.linalg.norm(p[:2] - [x, y]) <= d for p in best[:n]
                    )
            print(t, hits.tolist(), flush=True)
    print(
        json.dumps(
            {
                "points": len(points),
                "plain": hits[0].tolist(),
                "overlap": hits[1].tolist(),
                "seconds_per_tile": elapsed / (5 * len(points)),
            }
        )
    )


if __name__ == "__main__":
    run()
