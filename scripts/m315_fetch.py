"""Additional transfer windows. Fetch reference data separately after inference."""

import subprocess
import sys
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

DATA = Path("data/m315")
DRONE = [f"D_20220220_1_{i:04}_{i + 30:04}" for i in (480, 1230, 1620)]
TV = ["SNMOT-" + n for n in ("070", "097", "099")]


def get(p):
    if p.exists():
        return
    if p.suffix == ".tar":
        url = (
            "https://huggingface.co/datasets/trackbench/soccernet_tracking/resolve/main/frames/"
            + p.name
        )
    elif p.suffix == ".parquet":
        url = "https://huggingface.co/datasets/trackbench/soccernet_tracking/resolve/main/annotations/boxes.parquet"
    else:
        typ = "videos" if p.suffix == ".mp4" else "annotations"
        url = f"https://api.kaggle.com/v1/datasets/download/atomscott/soccertrack/top_view%2F{typ}%2F{p.name}"
    tmp = p.with_suffix(p.suffix + ".tmp")
    subprocess.run(
        [
            "curl",
            "--retry",
            "2",
            "-fsSL",
            "--max-time",
            "300",
            "--max-filesize",
            "450000000",
            url,
            "-o",
            str(tmp),
        ],
        check=True,
    )
    if zipfile.is_zipfile(tmp):
        with zipfile.ZipFile(tmp) as z:
            (item,) = z.infolist()
            if item.file_size > 80000000:
                raise ValueError("size")
            b = z.read(item)
        tmp.write_bytes(b)
    tmp.replace(p)


if __name__ == "__main__":
    DATA.mkdir(exist_ok=True, parents=True)
    labels = "--labels" in sys.argv
    files = [DATA / (name + (".csv" if labels else ".mp4")) for name in DRONE] + (
        [DATA / "boxes.parquet"] if labels else [DATA / (name + ".tar") for name in TV]
    )
    with ThreadPoolExecutor(3) as pool:
        list(pool.map(get, files))
