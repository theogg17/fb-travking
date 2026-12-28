"""Fetch only manifest entries, verify before installing."""

import subprocess
import tempfile
import zipfile
from pathlib import Path

from scripts.m312_score import digest


def run():
    for line in (
        Path("docs/m314-inputs.sha256").read_text()
        + Path("docs/m314-tv-inputs.sha256").read_text()
    ).splitlines():
        sha, name = line.split()
        p = Path(name)
        if p.exists():
            if digest(p) != sha:
                raise ValueError(p)
            continue
        p.parent.mkdir(parents=True, exist_ok=True)
        if p.suffix == ".tar":
            url = f"https://huggingface.co/datasets/trackbench/soccernet_tracking/resolve/main/frames/{p.name}"
        elif p.name.startswith("D_"):
            kind = "videos" if p.suffix == ".mp4" else "annotations"
            url = f"https://api.kaggle.com/v1/datasets/download/atomscott/soccertrack/top_view%2F{kind}%2F{p.name}"
        else:
            url = f"https://huggingface.co/datasets/trackbench/soccertrack_v2/resolve/main/videos/{p.name}"
        with tempfile.TemporaryDirectory(dir=p.parent) as d:
            tmp = Path(d) / "download"
            subprocess.run(
                [
                    "curl",
                    "-fsSL",
                    "--retry",
                    "2",
                    "--max-time",
                    "360",
                    "--max-filesize",
                    "400000000",
                    url,
                    "-o",
                    str(tmp),
                ],
                check=True,
            )
            if zipfile.is_zipfile(tmp):
                with zipfile.ZipFile(tmp) as z:
                    (item,) = z.infolist()
                    if item.file_size > 50000000:
                        raise ValueError("archive")
                    raw = z.read(item)
                tmp.write_bytes(raw)
            if digest(tmp) != sha:
                raise ValueError(name)
            tmp.replace(p)


if __name__ == "__main__":
    run()
