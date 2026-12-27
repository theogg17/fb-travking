"""Offline comparison of identical frames for all three games."""

import base64
import json
import subprocess
import sys
from pathlib import Path

import av
import cv2
import numpy as np

from scripts.m34_sample import CENTERS
from scripts.m34_view import inside
from scripts.m34_view import prepare as previous
from scripts.m35_extract import ROOT, profile
from scripts.m35_report import digest, groups

ROIS = [
    (2271, 225),
    (2250, 210),
    (2220, 195),
    (2650, 210),
    (2700, 210),
    (2450, 220),
    (2341, 275),
    (2774, 404),
    (1650, 225),
    (1650, 225),
    (1395, 364),
    (2150, 200),
    (2407, 705),
    (1684, 266),
    (1519, 174),
    (1150, 350),
    (1820, 169),
    (1502, 360),
    (744, 368),
    (1518, 174),
]


def extra(
    m="132877", regions=ROIS, stride=300, group="holdout", reference_groups=groups
):
    sha, _, first = profile(m)
    path = Path(f"data/{m}.mp4")
    if digest(path) != sha:
        raise ValueError(m)
    rows = reference_groups(m)[0]
    with av.open(str(path)) as c:
        st = c.streams.video[0]
        for i, (x, y) in enumerate(regions):
            begin = 145 + stride * i
            c.seek(first + 3600 * begin, stream=st)
            frames = []
            for f in c.decode(st):
                t = begin + len(frames)
                if f.pts < first + 3600 * t:
                    continue
                if f.pts != first + 3600 * t:
                    raise ValueError(t)
                crop = f.to_ndarray(format="bgr24")[
                    y - 150 : y + 150, x - 280 : x + 280
                ]
                r = rows[i * 11 + len(frames)]
                ref = (
                    [int(r["x_px"]) - x + 280, int(r["y_px"]) - y + 150]
                    if r["state"] == "visible"
                    else None
                )
                if ref and not inside(ref):
                    raise ValueError(ref)
                ok, jpg = cv2.imencode(".jpg", crop, [1, 88])
                if not ok:
                    raise OSError()
                frames.append(
                    [
                        t,
                        ref,
                        int(r["diameter_px"] or 0),
                        [],
                        base64.b64encode(jpg).decode(),
                    ]
                )
                if len(frames) == 11:
                    break
            if len(frames) != 11:
                raise ValueError("Truncated clip")
            yield [m, group, i, frames]


def prepare():
    data = previous(Path("runs/m34/frozen")) + list(extra())
    origins = {
        "holdout": np.array(ROIS) - [280, 150],
        "external": np.array(CENTERS) - [280, 150],
    }
    for k, d in zip(("reference", "check", "final"), ("m32", "m32check", "m32final")):
        origins[k] = np.loadtxt(
            Path("runs") / d / "origins.csv", delimiter=",", dtype=int
        ) + [120, 100]
    for m, g, i, frames in data:
        with np.load(ROOT / f"tracks-{m}.npz") as z:
            tracks = [z[k] for k in ["m34", "selected", "local", "multi_local"]]
            source = z["source"]
        for row in frames:
            t = row[0]
            row[3] = [
                (p[t] - origins[g][i]).astype(int).tolist()
                if np.isfinite(p[t]).all()
                else None
                for p in tracks
            ]
            row.append(str(source[t]))
    return data


def video(data, out):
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
            str(out),
        ],
        stdin=subprocess.PIPE,
    ) as proc:
        for index in [16, 23, 27, 32, 36, 40, 41, 51, 56, 62, 63, 68, 73, 74]:
            match, group, _i, frames = data[index]
            ext = group == "holdout"
            for t, r, d, points, img, src in frames:
                canvas = np.full((600, 1200, 3), [31, 22, 12], np.uint8)

                def label(x, y, txt, color=white, size=0.68, frame=canvas):
                    cv2.putText(frame, txt, (x, y), 0, size, color, 1, cv2.LINE_AA)

                label(
                    32,
                    42,
                    "M3.5   /   "
                    + match
                    + "     "
                    + ("VALIDACION" if ext else "DESARROLLO")
                    + "     /    EJEMPLOS",
                    mint,
                )
                label(
                    835,
                    42,
                    f"{t / 25:06.2f} s    |    Cuadro {t}    |    x0.2",
                    white,
                    0.55,
                )
                im = cv2.imdecode(np.frombuffer(base64.b64decode(img), np.uint8), 1)
                for j, x in enumerate([32, 608]):
                    label(
                        x,
                        91,
                        [
                            "M3.4   /   Base",
                            "M3.5   /   Seleccionada",
                        ][j],
                        white,
                        0.8,
                    )
                    tile = im.copy()
                    if r:
                        cv2.rectangle(
                            tile,
                            (r[0] - 15, r[1] - 15),
                            (r[0] + 15, r[1] + 15),
                            mint,
                            2,
                        )
                    p = points[j]
                    state = "Sin propuesta"
                    if p:
                        if inside(p):
                            cv2.circle(tile, p, 9, gold, 2, cv2.LINE_AA)
                            state = "Propuesta" + (
                                "  /  "
                                + {
                                    "local": "Local",
                                    "stationary": "Quieta",
                                    "multi": "Multiescala",
                                    "m34": "Base",
                                }[src]
                                if j
                                else ""
                            )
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
                    canvas[112:412, x : x + 560] = tile
                    label(x, 449, state)
                label(32, 491, "Cuadrado: referencia aproximada", mint)
                label(608, 491, "Circulo: propuesta", gold)
                label(
                    32,
                    536,
                    "M3.5 en la muestra completa    /    "
                    + (
                        {
                            "117092": "287 aciertos    21 errores    180 sin propuesta",
                            "117093": "58 aciertos    0 errores    50 sin propuesta",
                            "132877": "11 aciertos    0 errores    88 sin propuesta",
                        }[match]
                    ),
                    white,
                    0.63,
                )
                label(
                    32,
                    580,
                    "SoccerTrack v2   /   Atom Scott et al.   /   CC BY 4.0   /   Recorte, brillo, marcas y velocidad modificados",
                    white,
                    0.52,
                )
                proc.stdin.write(canvas.tobytes())
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError("Video export failed")


if __name__ == "__main__":
    out = Path(sys.argv[1])
    out.mkdir(exist_ok=True, parents=True)
    data = prepare()
    video(data, out / "M35_Pelota.mp4")
    (out / "M35_Comparador.html").write_text(
        Path("templates/m35.html")
        .read_text()
        .replace("__DATA__", json.dumps(data, allow_nan=False))
    )
