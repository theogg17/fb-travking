"""Build an offline spot-check tool with embedded crops and CSV export."""

import base64
import json
from pathlib import Path

import cv2

from scripts.m314_score import rows
from scripts.m316_extract import OUT


def build(dest):
    items = []
    for tag in ["test", "dev"]:
        image = cv2.imread(str(OUT / f"{tag}.jpg"))
        for i, r in enumerate(rows(OUT / f"sample-{tag}.csv")):
            y, x = (i // 6) * 140, (i % 6) * 210
            patch = image[y : y + 140, x : x + 210]
            if patch.shape != (140, 210, 3):
                raise ValueError("image")
            ok, buf = cv2.imencode(".png", patch)
            if not ok:
                raise ValueError("crop")
            items.append(
                dict(r, tag=tag, index=i, image=base64.b64encode(buf).decode("ascii"))
            )
    template = Path("scripts/m316_review.html").read_text()
    Path(dest).write_text(
        template.replace("/*DATA*/[]", json.dumps(items)), encoding="utf-8"
    )


if __name__ == "__main__":
    import sys

    build(sys.argv[1])
