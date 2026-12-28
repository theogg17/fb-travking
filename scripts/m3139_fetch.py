"""Download only manifest entries from the public Kaggle dataset."""

import subprocess
import tempfile
import zipfile
from pathlib import Path
from urllib.parse import quote

from scripts.m312_run import ROOT, digest

DATA = ROOT / "data/test139"


def run():
    DATA.mkdir(parents=True, exist_ok=True)
    for row in (ROOT / "docs/m3139-extra.sha256").read_text().splitlines():
        expected, name = row.split()
        path = DATA / Path(name).name
        if path.exists():
            if digest(path) != expected:
                raise ValueError(f"Existing file differs: {path}")
            continue
        kind = "videos" if path.suffix == ".mp4" else "annotations"
        url = (
            "https://api.kaggle.com/v1/datasets/download/atomscott/soccertrack/"
            + quote(f"wide_view/{kind}/{path.name}", safe="")
        )
        with tempfile.TemporaryDirectory(dir=DATA) as tmp:
            file = Path(tmp) / "response"
            subprocess.run(
                [
                    "curl",
                    "-fsSL",
                    "--retry",
                    "2",
                    "--max-time",
                    "180",
                    "--max-filesize",
                    "50000000",
                    url,
                    "-o",
                    str(file),
                ],
                check=True,
            )
            if zipfile.is_zipfile(file):
                with zipfile.ZipFile(file) as z:
                    (item,) = z.infolist()
                    if item.file_size > 50000000:
                        raise ValueError("Oversized input")
                    payload = z.read(item)
                file.write_bytes(payload)
            if digest(file) != expected:
                raise ValueError(f"Expected Kaggle version 6 for {name}")
            file.replace(path)


if __name__ == "__main__":
    run()
