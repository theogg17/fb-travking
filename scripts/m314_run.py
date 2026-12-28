"""Frozen comparison. No reference labels are loaded here."""

import json
import subprocess
import sys
import tarfile
import tempfile
import time
from contextlib import ExitStack
from pathlib import Path

import cv2
import numpy as np

from scripts.m313_native import extract_video
from scripts.m313_portable import Forest
from scripts.m313_predict import predict as prior
from scripts.m3138_portable import combine, export, prepare, score
from scripts.m3139 import candidates, predict, write
from scripts.m3139_extract import DEST as CACHE
from scripts.m3139_extract import extract, proposals

DATA = Path("data/m314")
OUT = Path("runs/m314")


class Broadcast:
    """Decode the 750 source JPEGs in order without unpacking paths."""

    def __init__(self, path, stack):
        self.archive = stack.enter_context(tarfile.open(path))  # noqa: SIM115 - managed by run() ExitStack
        self.name = path.stem
        self.index = 0

    def read(self):
        self.index += 1
        item = self.archive.getmember(f"{self.name}/{self.index:06d}.jpg")
        if not item.isfile() or item.size > 10000000:
            raise ValueError("bad frame")
        frame = cv2.imdecode(
            np.frombuffer(self.archive.extractfile(item).read(), np.uint8),
            cv2.IMREAD_COLOR,
        )
        if frame.shape != (1080, 1920, 3):
            raise ValueError("dimensions")
        return True, frame


def profile(drone):
    return (3840, 2160, 1778, 2360) if drone else (4096, 1080, 3792, 1354)


def source_index(i, drone):
    return round(i * 2997 / 2500) if drone else 750 + i


def run(path, audit=False, feature_path=None, offset=0):
    m = path.stem
    if offset and (path.suffix == ".tar" or m.startswith("D_") or offset < -750):
        raise ValueError("offset only for fixed panorama")
    drone = m.startswith("D_")
    w, h, width, pad = profile(drone)
    broadcast = path.suffix == ".tar"
    if broadcast:
        w, h, width, pad = 1920, 1080, 1778, 2360
    OUT.mkdir(exist_ok=True, parents=True)
    CACHE.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory() as tmp, ExitStack() as stack:
        video = Path(tmp) / (m + ".mp4")
        cv2.setNumThreads(1)
        if broadcast:
            cap = Broadcast(path, stack)
            start = 0
        else:
            cap = cv2.VideoCapture(str(path))
            stack.callback(cap.release)
            if (cap.get(3), cap.get(4)) != (w, h) or abs(
                cap.get(5) - (29.97 if drone else 25)
            ) > 0.001:
                raise ValueError("profile")
            start = source_index(0, drone) + offset
            cap.set(1, start)
        with subprocess.Popen(
            [
                "ffmpeg",
                "-loglevel",
                "error",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "bgr24",
                "-s",
                f"{width}x1000",
                "-r",
                "25",
                "-i",
                "-",
                "-vf",
                f"pad=6500:1000:{pad}:0",
                "-c:v",
                "libx264",
                "-threads",
                "3",
                "-preset",
                "ultrafast",
                "-qp",
                "0",
                "-pix_fmt",
                "yuv420p",
                str(video),
            ],
            stdin=subprocess.PIPE,
        ) as proc:
            j = start - 1
            for i in range(750):
                while j < (i if broadcast else source_index(i, drone) + offset):
                    ok, frame = cap.read()
                    if not ok:
                        raise ValueError("length")
                    j += 1
                proc.stdin.write(
                    cv2.resize(
                        frame, (width, 1000), interpolation=cv2.INTER_AREA
                    ).tobytes()
                )
            proc.stdin.close()
            if proc.wait():
                raise ValueError("encoding")
        stack.close()
        extract_video(video, Path(tmp), "input", False, time.perf_counter())
        if feature_path is not None:
            import shutil

            shutil.copyfile(Path(tmp) / "input.npz", feature_path)
            return
        with np.load(Path(tmp) / "input.npz") as z:
            f = z["features"]
            np.savez_compressed(OUT / f"peaks-{m}.npz", xy=f[:, :, :2].astype("int16"))
            if audit:
                return
            b = prior(Forest("runs/m313/forest.npz"), z["features"], z["people"])
        write(OUT / f"prior-{m}.csv", b)
        x, p = score(prepare(video, b), Path("runs/m3138/local.npz"))
        base = export(x, p, combine(x, p))
        write(OUT / f"base-{m}.csv", base)
        extract(video)
        cache = CACHE / (m + ".y")
        proposals(cache)
        cache.unlink()
        raw = cache.with_suffix(".json")
        data = json.loads(raw.read_text())
        raw.unlink()
        opts = list(candidates(data))
        for mode in ["vision", "context"]:
            write(OUT / f"{mode}-{m}.csv", predict(opts, base, mode))


if __name__ == "__main__":
    run(Path(sys.argv[1]), "--audit" in sys.argv)
