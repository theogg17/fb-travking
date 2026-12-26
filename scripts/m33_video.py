"""Portable preview of the final sample, in order, from the offline viewer."""

import argparse
import base64
import json
import subprocess
from pathlib import Path

import cv2
import numpy as np


def render(viewer, output):
    data = json.loads(
        viewer.read_text().split("const data=", 1)[1].split(";\nconst $=", 1)[0]
    )
    mint = (196, 235, 108)
    gold = (70, 207, 255)
    white = (243, 241, 235)
    with subprocess.Popen(
        [
            "ffmpeg",
            "-loglevel",
            "error",
            "-n",
            "-f",
            "rawvideo",
            "-s",
            "1200x600",
            "-pix_fmt",
            "bgr24",
            "-r",
            "5",
            "-i",
            "-",
            "-c:v",
            "libx264",
            "-crf",
            "16",
            "-pix_fmt",
            "yuv420p",
            "-r",
            "25",
            "-movflags",
            "+faststart",
            str(output),
        ],
        stdin=subprocess.PIPE,
    ) as proc:
        for i, (group, frames) in enumerate(data[:10]):
            if group != "final":
                raise ValueError("Expected final windows")
            for t, r, d, points, b64 in frames:
                out = np.full((600, 1200, 3), [31, 22, 12], np.uint8)

                def label(x, y, txt, color=white, size=0.65, canvas=out):
                    cv2.putText(canvas, txt, (x, y), 0, size, color, 1, cv2.LINE_AA)

                label(
                    32,
                    42,
                    f"PELOTA   /   117092      +      MUESTRA FINAL    {i + 1:02d} / 10",
                    mint,
                )
                label(
                    832,
                    42,
                    f"{t / 25:06.2f} s   |   Cuadro {t}   |   x0.2",
                    white,
                    0.55,
                )
                im = cv2.imdecode(np.frombuffer(base64.b64decode(b64), np.uint8), 1)
                for j, x in enumerate([32, 608]):
                    label(
                        x,
                        91,
                        ["M3.1   /   Base", "M3.3   /   Conservadora"][j],
                        white,
                        0.82,
                    )
                    tile = im.copy()
                    if r:
                        cv2.rectangle(
                            tile,
                            (r[0] - 14, r[1] - 14),
                            (r[0] + 14, r[1] + 14),
                            mint,
                            2,
                        )
                    p = points[j]
                    state = "Sin propuesta"
                    if p:
                        u, v = map(int, p)
                        if 0 <= u < 560 and 0 <= v < 320:
                            cv2.circle(tile, (u, v), 9, gold, 2, cv2.LINE_AA)
                            state = "Propuesta"
                        else:
                            state = "Fuera del recorte"
                        if r:
                            state += "  /  " + (
                                "Acierto"
                                if np.linalg.norm(np.subtract(p, r)) <= d
                                else "Error"
                            )
                    if not r:
                        state += "  /  Sin evaluar"
                    out[112:432, x : x + 560] = tile
                    label(x, 468, state)
                label(32, 516, "Cuadrado: referencia aproximada", mint)
                label(608, 516, "Circulo: propuesta", gold)
                label(
                    32,
                    570,
                    "SoccerTrack v2   /   Atom Scott et al.   /   CC BY 4.0   /   Recorte, brillo, marcas y velocidad modificados",
                    white,
                    0.54,
                )
                proc.stdin.write(out.tobytes())
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError("Video export failed")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("viewer", "output"):
        p.add_argument(k, type=Path)
    render(**vars(p.parse_args()))
