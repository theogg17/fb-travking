"""Fixed-camera 117092 development detector. Takes video only, never reference positions."""

import argparse
import json
from collections import deque
from pathlib import Path

import av
import cv2
import numpy as np

from scripts.check117092 import VIDEO_HASH, digest


def luma(path):
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        stream.thread_count = 3
        for i, frame in enumerate(container.decode(stream)):
            if (frame.width, frame.height, frame.pts, str(frame.time_base)) != (
                3840,
                1906,
                i * 3600,
                "1/90000",
            ):
                raise ValueError("Unexpected timeline")
            yield np.asarray(frame.to_ndarray(format="yuv420p")[:1906])[320:1560].copy()


def mask():
    out = np.zeros((1240, 3840), np.uint8)
    pts = np.array(json.loads(Path("profiles/117092-pitch.json").read_text())["points"])
    upper = sorted((x, y) for u, v, x, y in pts if v == 0 or u in (0, 105))
    lower = sorted(((x, y) for u, v, x, y in pts if v == 68), reverse=True)
    polygon = np.array(
        [(x, y - 415) for x, y in upper] + [(x, y - 292) for x, y in lower]
    )
    cv2.fillPoly(out, [polygon.astype(np.int32)], 255)
    return out


def features(im, bg, prev, area, bright):
    small = cv2.blur(im, (3, 3))
    dog = cv2.subtract(small, cv2.blur(im, (13, 13)))
    delta = cv2.subtract(small, bg)
    peaks = cv2.compare(cv2.dilate(dog, np.ones((7, 7), np.uint8)), dog, cv2.CMP_EQ)
    peaks &= area
    peaks &= cv2.threshold(dog, 14, 255, cv2.THRESH_BINARY)[1]
    peaks &= cv2.threshold(delta, 9, 255, cv2.THRESH_BINARY)[1]
    y, x = np.nonzero(peaks)
    core = small[y, x].astype(float)
    rings = []
    for radius in (4, 7, 11, 16):
        v = np.arange(12) * np.pi / 6
        ring = small[
            y[:, None] + np.rint(radius * np.sin(v)).astype(int),
            x[:, None] + np.rint(radius * np.cos(v)).astype(int),
        ].astype(float)
        rings.append(
            np.stack([core - ring.mean(1), core - ring.max(1), ring.std(1)], 1)
        )
    h = np.stack(rings, axis=1)
    # Estimate apparent diameter from depth in this panorama.
    diam = np.clip((y + 320 - 380) / 67, 4, 16)
    idx = np.where(diam < 6, 0, np.where(diam < 10, 1, 2))
    c, m, s = h[np.arange(len(x)), idx].T
    score = 0.45 * c + 0.4 * m + 0.15 * dog[y, x] - 0.15 * s
    move = core - prev[y, x].astype(float)
    cols = np.column_stack(
        (
            x,
            y + 320,
            score,
            diam,
            core,
            delta[y, x],
            move,
            dog[y, x],
            h.reshape(len(x), 12),
        )
    )
    # Reject saturated stationary lamps even when the camera trembles.
    foreground = core - bright[y, x].astype(float)
    rank = score * 0.6 + 0.25 * foreground + 0.15 * move
    keep = np.argsort(-rank)[:100]
    return np.column_stack((cols, foreground))[keep]


def restore(tmp, buf):
    """Resume only at a complete 500-frame boundary in the same feature layout."""
    if not tmp.exists():
        return 0
    done = np.load(tmp)
    if (
        done.ndim != 3
        or done.shape[1:] != buf.shape[1:]
        or done.dtype != buf.dtype
        or not 0 < len(done) <= len(buf)
        or len(done) % 500
        or not np.isfinite(done).all()
    ):
        raise ValueError("Invalid M3 checkpoint")
    buf[: len(done)] = done
    return len(done)


def run(video, out):
    if digest(video) != VIDEO_HASH or out.exists():
        raise ValueError("Unexpected video or output exists")
    cv2.setNumThreads(1)
    area = mask()
    samples = [im for t, im in enumerate(luma(video)) if t % 200 == 50]
    bg = cv2.blur(np.median(np.stack(samples), axis=0).astype("uint8"), (3, 3))
    bright = cv2.dilate(bg, np.ones((11, 11), np.uint8))
    prior = deque(maxlen=4)
    tmp = out.with_suffix(".partial.npy")
    buf = np.zeros((6000, 100, 21), np.float32)
    start = restore(tmp, buf)
    for i, im in enumerate(luma(video)):
        if i < start:
            prior.append(cv2.blur(im, (3, 3)))
            continue
        f = features(im, bg, prior[0] if prior else bg, area, bright)
        prior.append(cv2.blur(im, (3, 3)))
        buf[i, : len(f)] = f
        if i % 500 == 499:
            print(i + 1, flush=True)
            np.save(out.with_suffix(".stage.npy"), buf[: i + 1])
            out.with_suffix(".stage.npy").replace(tmp)
    if i != 5999:
        raise ValueError("Truncated clip")
    out.with_suffix(".partial.npy").rename(out)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("video", type=Path)
    p.add_argument("out", type=Path)
    run(**vars(p.parse_args()))
