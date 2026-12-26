"""Selected development windows, displayed at half speed. Marks are read from CSV."""

import argparse
import csv
import subprocess
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from scripts.check117092 import VIDEO_HASH, digest

SCENES = [
    (
        366,
        411,
        2320,
        566,
        400,
        "Pase por la banda",
        "La marca se corta cuando el sistema pierde evidencia.",
    ),
    (
        560,
        638,
        2130,
        567,
        600,
        "Disputa entre jugadores",
        "El recuadro de detalle sigue la propuesta del algoritmo.",
    ),
    (
        894,
        932,
        2770,
        598,
        900,
        "Pelota en el aire",
        "La coordenada en imagen no indica la altura sobre el piso.",
    ),
    (
        2089,
        2101,
        2620,
        600,
        2100,
        "Error de asociación",
        "En el cuadro 2100 la propuesta cae a 254 px de la referencia.",
    ),
    (
        4858,
        4922,
        2265,
        556,
        4900,
        "Conducción",
        "Incluso en una secuencia clara aparecen huecos breves.",
    ),
    (
        5260,
        5307,
        3050,
        946,
        5300,
        "Pelota en primer plano",
        "La escala cambia según la ubicación dentro de la panorámica.",
    ),
]
YELLOW = (255, 218, 66)
MINT = (78, 232, 192)
INK = (12, 23, 35)
LIGHT = (240, 246, 250)
GRAY = (169, 191, 206)


def render(video, track, labels, out):
    if digest(video) != VIDEO_HASH or out.exists():
        raise ValueError("Check video and output")
    with track.open() as f:
        rows = list(csv.DictReader(f))
    if len(rows) != 6000 or any(
        int(r["frame"]) != i or int(r["pts"]) != 3600 * i for i, r in enumerate(rows)
    ):
        raise ValueError("Wrong clock")
    xy = np.array([[float(r[k] or "nan") for k in ("x_px", "y_px")] for r in rows])
    pts = {t: (x, y) for t, x, y, d in np.loadtxt(labels, delimiter=",", skiprows=1)}
    fonts = {
        n: ImageFont.truetype("DejaVuSans" + ("-Bold" if n >= 24 else "") + ".ttf", n)
        for n in (15, 18, 21, 24, 32)
    }
    cap = cv2.VideoCapture(str(video))
    cmd = [
        "ffmpeg",
        "-loglevel",
        "error",
        "-n",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        "1280x720",
        "-r",
        "25",
        "-i",
        "-",
        "-an",
        "-c:v",
        "libx264",
        "-threads",
        "3",
        "-crf",
        "17",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(out),
    ]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as enc:
        for n, (start, stop, cx, cy, key, title, subtitle) in enumerate(SCENES, 1):
            cap.set(cv2.CAP_PROP_POS_FRAMES, start)
            for t in range(start, stop):
                ok, frame = cap.read()
                if not ok or int(cap.get(cv2.CAP_PROP_POS_FRAMES)) != t + 1:
                    raise ValueError("Seek failed")
                frame = cv2.convertScaleAbs(frame, alpha=1.38)[:, :, ::-1]
                canvas = Image.new("RGB", (1280, 720), INK)
                draw = ImageDraw.Draw(canvas)

                def label(x, y, txt, size=18, color=LIGHT, draw=draw):
                    draw.text((x, y), txt, fill=color, font=fonts[size])

                label(
                    32,
                    19,
                    f"M3    /    PELOTA      •      117092      /      {n:02} DE 06",
                    18,
                    MINT,
                )
                label(32, 48, title, 32)
                label(854, 21, f"CUADRO   {t:04}      /      {t / 25:06.2f} s", 21)
                label(854, 56, "Velocidad 0,5×   ·   Pausa en la referencia", 18, GRAY)
                x0, y0 = cx - 240, cy - 132
                canvas.paste(
                    Image.fromarray(frame[y0 : y0 + 264, x0 : x0 + 480]).resize(
                        (800, 440)
                    ),
                    (32, 106),
                )
                draw.rectangle((854, 106, 1247, 545), fill=(24, 42, 58))

                def loc(point, x0=x0, y0=y0):
                    return (
                        32 + round((point[0] - x0) * 5 / 3),
                        106 + round((point[1] - y0) * 5 / 3),
                    )

                x, y = xy[t]
                if np.isfinite(x):
                    x, y = int(x), int(y)
                    canvas.paste(
                        Image.fromarray(frame[y - 48 : y + 48, x - 48 : x + 48]).resize(
                            (384, 384)
                        ),
                        (859, 111),
                    )
                    label(873, 506, f"Detalle 4×     /     ({x}, {y}) px", 21, YELLOW)
                    xx, yy = loc((x, y))
                    if 48 < xx < 816 and 122 < yy < 530:
                        draw.ellipse(
                            (xx - 15, yy - 15, xx + 15, yy + 15),
                            outline=YELLOW,
                            width=3,
                        )
                    for dx, dy in ((0, 1), (0, -1), (1, 0), (-1, 0)):
                        draw.line(
                            (
                                1051 + dx * 32,
                                303 + dy * 32,
                                1051 + dx * 49,
                                303 + dy * 49,
                            ),
                            fill=YELLOW,
                            width=3,
                        )
                else:
                    label(936, 291, "Sin propuesta", 24, GRAY)
                    label(891, 331, "No se interpola la posición.", 21, GRAY)
                if t == key:
                    xx, yy = loc(pts[t])
                    draw.rectangle(
                        (xx - 23, yy - 23, xx + 23, yy + 23), outline=MINT, width=3
                    )
                label(32, 562, "○  Propuesta automática", 21, YELLOW)
                label(350, 562, "□  Referencia visual aproximada en la pausa", 21, MINT)
                label(32, 604, subtitle, 21)
                label(
                    32,
                    652,
                    "Selección ilustrativa de desarrollo   /   Imagen recortada, aclarada y anotada   /   SoccerTrack v2, Atom Scott et al.",
                    15,
                    GRAY,
                )
                label(
                    32,
                    678,
                    "github.com/AtomScott/SoccerTrack-v2     ·     creativecommons.org/licenses/by/4.0/",
                    15,
                    GRAY,
                )
                raw = canvas.tobytes()
                for _ in range(42 if t == key else 2):
                    enc.stdin.write(raw)
        enc.stdin.close()
        if enc.wait():
            raise RuntimeError("Encoding failed")
    cap.release()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for key in ("video", "track", "labels", "out"):
        p.add_argument(key, type=Path)
    render(**vars(p.parse_args()))
