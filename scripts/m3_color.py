"""Native YUV detector. Use chroma and foreground shape to suppress stadium lights."""

import argparse
from collections import deque
from pathlib import Path

import av
import cv2
import numpy as np

from scripts.m3_candidates import VIDEO_HASH, digest, mask, restore


def planes(video):
    with av.open(str(video)) as c:
        c.streams.video[0].codec_context.thread_count = 4
        for i, f in enumerate(c.decode(video=0)):
            if (
                f.pts != 3600 * i
                or str(f.time_base) != "1/90000"
                or f.format.name != "yuv420p"
            ):
                raise ValueError("Unexpected timing or format")
            channels = []
            for j, ch in enumerate(f.planes):
                step = 2 if j else 1
                channels.append(
                    np.frombuffer(ch, dtype="uint8").reshape(-1, ch.line_size)[
                        320 // step : 1560 // step, : 3840 // step
                    ]
                )
            yield channels


def detect(yuv, area, old):
    raw, u, v = yuv
    small = cv2.resize(raw, (1920, 620), interpolation=cv2.INTER_AREA)
    smooth = cv2.blur(small, (2, 2))
    dog = cv2.subtract(smooth, cv2.blur(small, (8, 8)))
    peak = cv2.compare(cv2.dilate(dog, np.ones((4, 4), np.uint8)), dog, cv2.CMP_EQ)
    peak &= area
    peak &= cv2.threshold(dog, 19, 255, cv2.THRESH_BINARY)[1]
    peak &= cv2.inRange(u, 88, 130)
    peak &= cv2.inRange(v, 116, 137)
    pts = cv2.findNonZero(peak)
    if pts is None:
        return np.zeros((0, 12)), smooth
    x, y = pts.reshape(-1, 2).T
    strength = smooth[y, x].astype(float)
    # Approximate size prior. Compare with 16 sectors at two radii.
    diam = np.clip((y * 2 - 60) / 67, 4, 16)
    spread = []
    angles = np.arange(16) * np.pi / 8
    for r in (np.ceil(0.46 * diam) + 1, np.ceil(0.8 * diam) + 2):
        ring = smooth[
            y[:, None] + np.rint(r[:, None] * np.sin(angles)).astype(int),
            x[:, None] + np.rint(r[:, None] * np.cos(angles)).astype(int),
        ].astype(float)
        spread.append(
            strength - 0.65 * ring.max(1) - 0.35 * ring.mean(1) - 0.35 * ring.std(1)
        )
    blue = u[y, x].astype(float)
    red = v[y, x].astype(float)
    shift = strength - old[y, x].astype(float) if old is not None else np.zeros(len(y))
    color = np.clip((128 - blue) * 3, -25, 40) - abs(red - 127) * 3
    light = np.maximum(0, strength - 190)
    score = (
        0.30 * spread[0]
        + 0.25 * spread[1]
        + 0.30 * dog[y, x]
        + 0.15 * shift
        + color
        - 1.6 * light
    )
    xx, yy = x * 2, y * 2 + 320
    # Keep some overhead margin, but do not let the floodlights consume the shortlist.
    score -= np.clip((edge(xx) - yy - 8) * 2, 0, 100)
    candidates = np.column_stack(
        (xx, yy, score, diam, strength, blue, red, shift, dog[y, x], *spread, color)
    )
    return candidates[np.argsort(-score)[:100]], smooth


def edge(x):
    return np.interp(
        x,
        [
            230,
            507,
            690,
            940,
            1136,
            1488,
            1792,
            2122,
            2419,
            2614,
            2756,
            3027,
            3203,
            3409,
            3670,
        ],
        [1121, 988, 894, 776, 682, 609, 570, 559, 569, 584, 606, 703, 781, 867, 994],
    )


def run(video, out):
    if digest(video) != VIDEO_HASH or out.exists():
        raise ValueError("Unexpected video or output exists")
    cv2.setNumThreads(1)
    area = mask()[::2, ::2].copy()
    history = deque(maxlen=4)
    buf = np.zeros((6000, 100, 12), np.float32)
    tmp = out.with_suffix(".partial.npy")
    start = restore(tmp, buf)
    for i, frame in enumerate(planes(video)):
        if i < start - 4:
            continue
        preds, prev = detect(frame, area, history[0] if history else None)
        history.append(prev)
        if i < start:
            continue
        buf[i, : len(preds)] = preds
        if i % 500 == 499:
            np.save(out.with_suffix(".stage.npy"), buf[: i + 1])
            out.with_suffix(".stage.npy").replace(tmp)
            print(i + 1, flush=True)
    if i != 5999:
        raise ValueError("Incomplete")
    tmp.rename(out)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("video", type=Path)
    p.add_argument("out", type=Path)
    run(**vars(p.parse_args()))
