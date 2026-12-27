"""Normalize only the nonstandard input while preserving its field of view."""

import subprocess


def prepare():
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


if __name__ == "__main__":
    prepare()
