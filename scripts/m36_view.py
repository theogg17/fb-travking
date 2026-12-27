"""Comparison viewer and slowed video with reference-centred detail."""

import base64
import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

from scripts.m35_view import CENTERS, ROIS, extra, inside, previous
from scripts.m36_report import ROOT, TEST, groups

RESERVE = [
    (2950, 400),
    (3780, 695),
    (3000, 520),
    (1600, 610),
    (2001, 265),
    (1950, 230),
    (2650, 210),
    (2500, 195),
    (2588, 194),
    (2680, 430),
    (3145, 530),
    (2520, 395),
    (2800, 265),
    (2370, 210),
    (2450, 345),
    (2350, 385),
    (2250, 270),
    (1530, 240),
    (2200, 450),
    (920, 380),
    (850, 390),
    (1160, 235),
    (900, 300),
    (1170, 220),
    (900, 300),
    (1170, 220),
    (900, 300),
    (1170, 220),
    (1320, 480),
    (2350, 610),
    (2574, 416),
    (2030, 470),
    (2170, 295),
    (2560, 390),
    (3670, 597),
    (3200, 390),
    (3000, 270),
    (3000, 260),
    (3314, 365),
]


def prepare():
    data = (
        previous(Path("runs/m34/frozen"))
        + list(extra())
        + list(extra(TEST, RESERVE, 150, "reserve", groups))
    )
    origins = {
        "reserve": np.array(RESERVE) - [280, 150],
        "holdout": np.array(ROIS) - [280, 150],
        "external": np.array(CENTERS) - [280, 150],
    }
    for k, d in zip(("reference", "check", "final"), ("m32", "m32check", "m32final")):
        origins[k] = np.loadtxt(
            Path("runs") / d / "origins.csv", delimiter=",", dtype=int
        ) + [120, 100]
    for m, g, i, frames in data:
        with np.load(ROOT / f"tracks-{m}.npz") as z:
            tracks = [z[k] for k in ["m35", "selected"]]
            source = z["source"]
        for row in frames:
            t = row[0]
            row[3] = [
                (p[t] - origins[g][i]).astype(int).tolist()
                if np.isfinite(p[t]).all()
                else None
                for p in tracks
            ]
            row[5:] = [str(source[t])]
    return data


def video(data, path):
    mint = (190, 235, 92)
    gold = (60, 200, 255)
    white = (240, 245, 245)
    red = (110, 113, 255)
    report = json.loads(Path("docs/m36-results.json").read_text())
    cmd = [
        "ffmpeg",
        "-loglevel",
        "error",
        "-n",
        "-f",
        "rawvideo",
        "-s",
        "1280x720",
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
        str(path),
    ]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
        for index in [16, 27, 38, 41, 56, 62, 63, 72, 77, 80, 84, 86, 106, 110, 114]:
            m, _, _, frames = data[index]
            stats = report[m]["methods"]
            for t, r, d, points, img, src in frames:
                canvas = np.full((720, 1280, 3), (31, 23, 15), np.uint8)

                def label(x, y, s, color=white, size=0.69, frame=canvas):
                    cv2.putText(frame, s, (x, y), 0, size, color, 1, cv2.LINE_AA)

                label(
                    48,
                    44,
                    "FB   /   M3.6      "
                    + m
                    + "    /    "
                    + ("VALIDACION" if m == TEST else "DESARROLLO"),
                    mint,
                )
                label(864, 44, f"{t / 25:06.2f} s    /    Cuadro {t}    /    x0.2")
                im = cv2.imdecode(np.frombuffer(base64.b64decode(img), np.uint8), 1)
                for j, left in enumerate([48, 672]):
                    label(
                        left,
                        99,
                        ["M3.5    Base", "M3.6    Experimental"][j],
                        white,
                        0.88,
                    )
                    tile = im.copy()
                    pt = points[j]
                    if r:
                        cv2.rectangle(
                            tile,
                            (r[0] - 15, r[1] - 15),
                            (r[0] + 15, r[1] + 15),
                            mint,
                            2,
                        )
                    hit = r and pt and np.linalg.norm(np.subtract(r, pt)) <= d
                    if pt and inside(pt):
                        cv2.circle(tile, pt, 9, gold, 2, cv2.LINE_AA)
                    canvas[120:420, left : left + 560] = tile
                    state = (
                        "Sin evaluar"
                        if not r
                        else "Sin propuesta"
                        if not pt
                        else "Acierto"
                        if hit
                        else "Error"
                    )
                    color = mint if hit else red if pt and r else white
                    label(left, 461, state, color, 0.8)
                    if j and src:
                        label(
                            left + 260,
                            461,
                            {"sequence": "Secuencia", "m35": "Base", "local": "Local"}[
                                src
                            ],
                        )
                    if r:
                        sample = cv2.getRectSubPix(im, (64, 40), tuple(map(float, r)))
                        zoom = cv2.resize(
                            sample, (256, 160), interpolation=cv2.INTER_CUBIC
                        )
                        cv2.rectangle(zoom, (109, 61), (146, 98), mint, 2)
                        if pt:
                            delta = np.subtract(pt, r)
                            cv2.circle(
                                zoom,
                                tuple((np.array([128, 80]) + 4 * delta).astype(int)),
                                13,
                                gold,
                                2,
                                cv2.LINE_AA,
                            )
                        canvas[485:645, left : left + 256] = zoom
                    label(left + 275, 516, "Detalle x4", white, 0.57)
                    label(left + 275, 551, "Cuadrado   Referencia", mint, 0.57)
                    label(left + 275, 585, "Circulo      Propuesta", gold, 0.57)
                    a = stats[["m35", "selected"][j]]
                    label(
                        left + 275,
                        629,
                        f"{a['hits']}/{a['visible']} en la muestra",
                        white,
                        0.6,
                    )
                label(
                    48,
                    690,
                    "SoccerTrack v2   /   Atom Scott et al.   /   CC BY 4.0   /   Recortes, marcas, brillo y velocidad modificados",
                    white,
                    0.54,
                )
                proc.stdin.write(canvas.tobytes())
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError("Failed export")


def viewer(data, out):
    # Keep reviewed frames at the original JPEG quality.
    for _, _, _, frames in data:
        for row in frames:
            if row[1] is None:
                im = cv2.imdecode(np.frombuffer(base64.b64decode(row[4]), np.uint8), 1)
                ok, jpg = cv2.imencode(".jpg", im, [1, 65])
                if not ok:
                    raise OSError()
                row[4] = base64.b64encode(jpg).decode()
    (out / "M36_Comparador.html").write_text(
        Path("templates/m36.html")
        .read_text()
        .replace("__DATA__", json.dumps(data, allow_nan=False))
    )


if __name__ == "__main__":
    out = Path(sys.argv[1])
    out.mkdir(exist_ok=True, parents=True)
    data = prepare()
    video(data, out / "M36_Pelota.mp4")
    viewer(data, out)
