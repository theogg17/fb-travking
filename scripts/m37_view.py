"""Slow-motion review of selected cases. Crops are fixed independently of the marker."""

import csv
import subprocess
import sys
import zipfile
from pathlib import Path

import av
import cv2
import numpy as np

from scripts.m37_report import MATCHES, ROOT
from scripts.m37_sky import profile

CASES = [
    (
        "117093",
        51,
        77,
        1830,
        0,
        "01   Despeje al borde superior",
        "Cuando sale de imagen, la trayectoria queda abierta.",
    ),
    (
        "132877",
        1258,
        1315,
        2320,
        0,
        "02   Por encima de la tribuna",
        "El arco se busca tambien fuera del recorte de cancha.",
    ),
    (
        "117092",
        1788,
        1862,
        2470,
        438,
        "03   Vuelo nocturno",
        "La curva compite con las luces fijas y los jugadores.",
    ),
    (
        "128057",
        1073,
        1119,
        1980,
        0,
        "04   Perdidas entre los arboles",
        "El amarillo es una estimacion, separada de la deteccion.",
    ),
    (
        "117092",
        652,
        676,
        1940,
        420,
        "05   Direccion de las carreras",
        "Comparar las dos marcas alrededor del cuadro 662.",
    ),
    (
        "128057",
        5836,
        5862,
        3000,
        174,
        "06   Cruce con un botin",
        "Sin evidencia suficiente, se permite un intervalo sin marca.",
    ),
    (
        "118577",
        1791,
        1810,
        2600,
        310,
        "07   Video reservado",
        "Ejemplo de control sobre una grabacion nueva.",
    ),
]
WHITE = (246, 244, 238)
MINT = (172, 237, 82)
GOLD = (44, 202, 255)
PINK = (163, 123, 255)


def text(im, s, x, y, size=0.6, color=WHITE):
    cv2.putText(im, s, (x, y), cv2.FONT_HERSHEY_DUPLEX, size, color, 1, cv2.LINE_AA)


def point(r, k=""):
    return np.array([float(r[k + c + "_px"] or "nan") for c in "xy"])


def render(m, a, b, x, y, title, caption):
    with (ROOT / f"M37_{m}.csv").open() as f:
        rows = list(csv.DictReader(f))
    old = np.load(ROOT / f"arms-{m}.npz")["m36"]
    yield from comparison(m, a, b, x, y, title, caption, rows, old, "M3.6", "M3.7")


def comparison(m, a, b, x, y, title, caption, rows, old, left, right):
    pos = np.array([point(r) for r in rows])
    est = np.array([point(r, "estimated_") for r in rows])
    with av.open(f"data/{m}.mp4") as c:
        st = c.streams.video[0]
        st.codec_context.thread_count = 3
        first = profile(m)[2]
        c.seek(first + 3600 * a, stream=st)
        for fr in c.decode(st):
            t = (fr.pts - first) // 3600
            if t < a:
                continue
            crop = fr.to_ndarray(format="bgr24")[y : y + 384, x : x + 624]
            if m == "117092":
                crop = cv2.convertScaleAbs(crop, alpha=1.65)
            im = np.full((720, 1280, 3), (31, 24, 13), np.uint8)
            text(im, f"FB  /  {right}     +     PELOTA EN IMAGEN", 16, 33, 0.55, MINT)
            text(
                im,
                f"{m}     /     {t / 25:.2f} s     /     cuadro {t}     /     0.32 x",
                745,
                33,
                0.55,
            )
            text(im, title, 16, 83, 0.94)
            for h, track, color, name in [
                (16, old, PINK, left),
                (648, pos, MINT, right),
            ]:
                panel = crop.copy()
                for i in range(max(a, t - 10), t):
                    l = track[i] - [x, y]
                    r = track[i + 1] - [x, y]
                    if np.linalg.norm(r - l) < 46:
                        cv2.line(
                            panel,
                            tuple(l.astype(int)),
                            tuple(r.astype(int)),
                            color,
                            1,
                            cv2.LINE_AA,
                        )
                p = track[t] - [x, y]
                label = "Sin marca"
                if h == 648 and np.isfinite(est[t, 0]):
                    p = est[t] - [x, y]
                    color = GOLD
                    label = "Estimacion"
                elif np.isfinite(p[0]):
                    label = "Candidato"
                    if h == 648:
                        label = {
                            "possible_flight": "Vuelo probable",
                            "flight_boundary": "Extremo de vuelo",
                            "possible_contact": "Posible contacto",
                            "possible_carry": "Posible conduccion",
                        }.get(rows[t]["state"], label)
                if np.isfinite(p[0]):
                    if 0 <= p[0] < 624 and 0 <= p[1] < 384:
                        cv2.circle(
                            panel,
                            tuple(p.astype(int)),
                            13,
                            (20, 20, 20),
                            4,
                            cv2.LINE_AA,
                        )
                        cv2.circle(
                            panel, tuple(p.astype(int)), 13, color, 2, cv2.LINE_AA
                        )
                    else:
                        label = "Fuera del recorte"
                im[144:528, h : h + 624] = panel
                text(im, name + "    /    " + label, h, 126, 0.66, color)
            text(im, caption, 16, 573, 0.69)
            text(
                im,
                "Anillo = propuesta visual     /     Amarillo = inferencia     /     Coordenadas en pixeles, sin altura metrica",
                16,
                618,
                0.55,
            )
            text(
                im,
                "SoccerTrack v2   -   Atom Scott et al.   -   CC BY 4.0      |      Recortes, brillo, marcas y camara lenta",
                16,
                690,
                0.49,
            )
            cv2.line(im, (16, 650), (1264, 650), (76, 68, 52), 3)
            cv2.line(im, (16, 650), (16 + int(1248 * (t - a) / (b - a)), 650), MINT, 3)
            yield im
            if t == b:
                break
            if t > b:
                raise ValueError("Timeline")


def movie(path, cases, renderer, filename="M37_Pelota.mp4"):
    path.mkdir(exist_ok=True, parents=True)
    cv2.setNumThreads(1)
    cmd = [
        "ffmpeg",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-s",
        "1280x720",
        "-r",
        "8",
        "-i",
        "-",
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
        str(path / filename),
    ]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as p:
        for case in cases:
            count = 0
            for frame in renderer(*case):
                p.stdin.write(frame.tobytes())
                count += 1
            if count != case[2] - case[1] + 1:
                raise ValueError(case)
        p.stdin.close()
        if p.wait():
            raise RuntimeError("ffmpeg")


def run(path):
    movie(path, CASES, render)
    with zipfile.ZipFile(path / "M37_Trayectorias.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for m in MATCHES:
            z.write(ROOT / f"M37_{m}.csv", f"M37_{m}.csv")
        for f in ("M37.md", "m37-results.json", "m37-validation.csv"):
            z.write("docs/" + f, f)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
