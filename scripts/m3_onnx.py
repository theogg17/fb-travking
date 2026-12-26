"""Optional third-party benchmark at native resolution, with restartable output."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

from scripts.check117092 import VIDEO_HASH, digest

MODEL = "9fd2031e5bced9dff47a48bae8c6809dd56493124ef8924ae28a3ce26a17a441"


def run(video, model, out):
    if digest(video) != VIDEO_HASH or digest(model) != MODEL:
        raise ValueError("Unexpected video or weights")
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    session = ort.InferenceSession(str(model), opts, providers=["CPUExecutionProvider"])
    cap = cv2.VideoCapture(str(video))
    done = 0
    if out.exists():
        with out.open() as f:
            for line in f:
                if json.loads(line)[0] != done:
                    raise ValueError("Bad checkpoint")
                done += 50
    with out.open("a") as f:
        for i in range(6000):
            if not cap.grab():
                raise ValueError("Truncated video")
            if i % 50 or i < done:
                continue
            im = cap.retrieve()[1][320:1600]
            results = []
            for x in (0, 1280, 2560):
                tile = im[:, x : x + 1280, ::-1].transpose(2, 0, 1)[None]
                pred = session.run(
                    None, {"images": np.ascontiguousarray(tile, np.float32) / 255}
                )[0][0].T
                a = pred[pred[:, 4].argsort()[::-1][:20]].copy()
                a[:, 0] += x
                a[:, 1] += 320
                for p in a:
                    if all(np.linalg.norm(p[:2] - q[:2]) > 10 for q in results):
                        results.append(p)
            best = sorted([p.tolist() for p in results], key=lambda q: -q[-1])[:6]
            print(json.dumps([i, best], allow_nan=False), file=f, flush=True)
    cap.release()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("video", "model", "out"):
        p.add_argument(name, type=Path)
    run(**vars(p.parse_args()))
