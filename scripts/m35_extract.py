"""Multi-radius peak search, independent of labels and of the fitted selector."""

import json
import sys
from pathlib import Path

import av
import cv2
import numpy as np

from scripts.check117092 import VIDEO_HASH, digest
from scripts.m3_candidates import mask
from scripts.m34_crops import crops
from scripts.m34_external import CONFIG
from scripts.m34_visual import features

ROOT = Path("runs/m35")
K = 64


def profile(match):
    if match == "117092":
        return VIDEO_HASH, 6000, 0
    if match in CONFIG:
        return CONFIG[match]
    return tuple(json.loads(Path("profiles/m35.json").read_text())[match])


def area(match):
    if match == "117092":
        return 320, mask()
    y, x = np.ogrid[114:780, 0:4096]
    q = ((x - 2048) / 2048) ** 2
    return 114, np.uint8(
        (x > 24) & (x < 4072) & (y > 135 + 195 * q) & (y < 749 - 85 * q)
    ) * 255


def peaks(y, zone, prev, top):
    small = cv2.blur(y, (3, 3))
    dog = cv2.subtract(small, cv2.blur(y, (13, 13)))
    pk = cv2.compare(dog, cv2.dilate(dog, np.ones((5, 5), np.uint8)), cv2.CMP_EQ)
    pk &= zone
    pk &= cv2.threshold(dog, 13, 255, cv2.THRESH_BINARY)[1]
    pk[:20] = pk[-20:] = 0
    pk[:, :20] = pk[:, -20:] = 0
    pts = cv2.findNonZero(pk)
    out = np.zeros((K, 7), np.float32)
    pool = np.zeros((256, 3), np.float32)
    if pts is None:
        return out, pool, small
    x, v = pts.reshape(-1, 2).T
    center = small[v, x].astype(np.float32)
    delta = center - prev[v, x] if prev is not None else np.zeros(len(x))
    contrast = dog[v, x].astype(float)
    initial = contrast + 0.3 * np.clip(delta, 0, 100)
    if len(x) > 1800:
        idx = np.argpartition(initial, -1800)[-1800:]
        x, v, center, delta, contrast = [
            a[idx] for a in (x, v, center, delta, contrast)
        ]
    theta = np.arange(12) * np.pi / 6
    scores = []
    for radius in (4, 7, 11, 16):
        ring = small[
            v[:, None] + np.rint(radius * np.sin(theta)).astype(int),
            x[:, None] + np.rint(radius * np.cos(theta)).astype(int),
        ].astype(np.float32)
        scores.append(
            center - 0.6 * ring.max(1) - 0.4 * ring.mean(1) - 0.65 * ring.std(1)
        )
    scores = np.stack(scores, 1)
    size = scores.argmax(1)
    shape = scores.max(1) * 0.6 + scores.mean(1) * 0.4
    base = 0.78 * shape + 0.22 * contrast
    dynamic = base + 0.32 * np.clip(delta, -15, 110)
    by_motion = np.argsort(-dynamic)[:32]
    by_shape = np.argsort(-base)
    chosen = np.r_[by_motion, by_shape[~np.isin(by_shape, by_motion)][:32]]
    out[: len(chosen)] = np.column_stack(
        (x, v + top, base, delta, size, contrast, center)
    )[chosen]
    rest = by_shape[~np.isin(by_shape, chosen)][:256]
    pool[: len(rest)] = np.column_stack((x, v + top, base))[rest]
    return out, pool, small


def run(match):
    sha, n, first = profile(match)
    video = Path(f"data/{match}.mp4")
    if digest(video) != sha:
        raise ValueError("Wrong clip")
    top, zone = area(match)
    root = ROOT / match
    root.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(1)
    with av.open(str(video)) as c:
        st = c.streams.video[0]
        st.codec_context.thread_count = 2
        for start in range(0, n, 250):
            stop = min(n, start + 250)
            dest = root / f"{start:05}.npz"
            if dest.exists():
                with np.load(dest) as z:
                    if (
                        all(
                            z[k].shape == (stop - start, *shape)
                            and np.isfinite(z[k]).all()
                            for k, shape in [
                                ("obs", (K, 7)),
                                ("pool", (256, 3)),
                                ("feat", (K, 52)),
                            ]
                        )
                        and str(z["video"]) == sha
                    ):
                        continue
                raise ValueError(dest)
            lo = max(0, start - 4)
            c.seek(first + lo * 3600, stream=st)
            buf = []
            past = []
            i = lo
            for f in c.decode(st):
                if f.pts < first + 3600 * i:
                    continue
                if (f.pts, str(f.time_base), f.format.name, f.width) != (
                    first + 3600 * i,
                    "1/90000",
                    "yuv420p",
                    zone.shape[1],
                ):
                    raise ValueError("Unexpected video clock")
                planes = [
                    np.frombuffer(p, dtype=np.uint8).reshape(-1, p.line_size)[
                        : p.height, : p.width
                    ]
                    for p in f.planes
                ]
                y = planes[0][top : top + len(zone)]
                if i >= start:
                    obs, pool, small = peaks(y, zone, past[0] if past else None, top)
                    buf.append((obs, pool, crops(planes, obs[:, :2], 0)))
                else:
                    small = cv2.blur(y, (3, 3))
                past = (past + [small])[-4:]
                i += 1
                if i == stop:
                    break
            if i != stop:
                raise ValueError("Truncated clip")
            obs, pool, p = map(np.stack, zip(*buf))
            feat = features(p.reshape(-1, 3456)).reshape(len(buf), K, 52)
            tmp = dest.with_suffix(".tmp.npz")
            np.savez(tmp, obs=obs, pool=pool, feat=feat, video=sha)
            tmp.replace(dest)
            print(match, stop, flush=True)


if __name__ == "__main__":
    run(sys.argv[1])
