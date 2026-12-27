"""Normalize only the nonstandard input while preserving its field of view."""

import subprocess
from pathlib import Path

from scripts.check117092 import digest
from scripts.m35_extract import profile


def prepare():
    source = Path("data/132831-native.mp4")
    if (
        digest(source)
        != "8bd781e69f39161418dc0c4de1ce13bdc6c1fc94685905755a74745707b16c4c"
    ):
        raise ValueError("Unexpected native clip")
    subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-n",
            "-loglevel",
            "error",
            "-threads",
            "3",
            "-i",
            "data/132831-native.mp4",
            "-vf",
            "scale=2756:1080,pad=4096:1080:670:0:black,setsar=1",
            "-c:v",
            "libx264",
            "-threads",
            "4",
            "-preset",
            "ultrafast",
            "-crf",
            "15",
            "-pix_fmt",
            "yuv420p",
            "-video_track_timescale",
            "90000",
            "-an",
            "data/132831.mp4",
        ],
        check=True,
    )
    if digest(Path("data/132831.mp4")) != profile("132831")[0]:
        raise ValueError("Encoding differs from validation profile")


if __name__ == "__main__":
    prepare()
