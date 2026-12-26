"""Build the offline review and a balanced preview from the same crops."""

import base64
import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

from scripts.m34_report import (
    PICK,
    digest,
    external_rows,
    external_track,
    read_track,
    reference,
)
from scripts.m34_sample import CENTERS


def prepare(root):
    report = json.loads(Path("docs/m34-results.json").read_text())
    data = []
    for match in ("117092", "117093"):
        ext = match == "117093"
        compare = "contrast_paths_27" if ext else "guard"
        paths = [
            root / match / f"{compare}.csv"
            if ext
            else Path("runs/m33freeze/guard.csv"),
            root / match / f"{PICK}.csv",
            root / match / "fusion_paths_12.csv",
        ]
        for k, path in zip([compare, PICK, "fusion_paths_12"], paths):
            if digest(path) != report[match]["methods"][k]["sha256"]:
                raise ValueError("Wrong prediction")
        tracks = [external_track(path) if ext else read_track(path) for path in paths]
        for g, folder in (
            [("external", "m34/review")]
            if ext
            else [("reference", "m32"), ("check", "m32check"), ("final", "m32final")]
        ):
            rows = external_rows() if ext else reference(Path(f"docs/m32-{g}.csv"))
            location = Path("runs") / folder
            origins = (
                np.array(CENTERS) - [360, 150]
                if ext
                else np.loadtxt(location / "origins.csv", delimiter=",", dtype=int)
            )
            for i, origin in enumerate(origins):
                seq = [r for r in rows if int(r["window"]) == i]
                frames = []
                for r in seq:
                    t = int(r["frame"])
                    im = cv2.imread(str(location / f"{t}.png"))
                    if ext:
                        crop = im[:, 80:640]
                    else:
                        crop = cv2.convertScaleAbs(im[100:400, 120:680], alpha=1.45)
                    if crop.shape != (300, 560, 3):
                        raise ValueError(t)
                    offset = origin + ([80, 0] if ext else [120, 100])
                    ref = (
                        ([int(r["x_px"]), int(r["y_px"])] - offset).tolist()
                        if r["state"] == "visible"
                        else None
                    )
                    points = [
                        (p[t] - offset).astype(int).tolist()
                        if np.isfinite(p[t]).all()
                        else None
                        for p in tracks
                    ]
                    if ref and not inside(ref):
                        raise ValueError(t)
                    ok, img = cv2.imencode(".jpg", crop, [1, 88])
                    if not ok:
                        raise OSError()
                    frames.append(
                        [
                            t,
                            ref,
                            int(r["diameter_px"] or 0),
                            points,
                            base64.b64encode(img).decode(),
                        ]
                    )
                data.append([match, g, i, frames])
    return data


def inside(p):
    return 0 <= p[0] < 560 and 0 <= p[1] < 300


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
        for index in [4, 13, 6, 27, 32, 36, 38, 40, 44, 45, 48, 51]:
            match, group, _i, frames = data[index]
            ext = group == "external"
            for t, r, d, points, img in frames:
                canvas = np.full((600, 1200, 3), [31, 22, 12], np.uint8)

                def label(x, y, txt, color=white, size=0.68, frame=canvas):
                    cv2.putText(frame, txt, (x, y), 0, size, color, 1, cv2.LINE_AA)

                label(
                    32,
                    42,
                    "M3.4   /   "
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
                            "Contraste + trayectorias"
                            if ext
                            else "M3.3   /   Conservadora",
                            "M3.4   /   Seleccionada",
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
                    canvas[112:412, x : x + 560] = tile
                    label(x, 449, state)
                label(32, 491, "Cuadrado: referencia aproximada", mint)
                label(608, 491, "Circulo: propuesta", gold)
                label(
                    32,
                    536,
                    "M3.4 en la muestra completa    /    "
                    + (
                        "24 aciertos    0 errores    84 sin propuesta"
                        if ext
                        else "259 aciertos    21 errores    208 sin propuesta"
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
    root, out = map(Path, sys.argv[1:])
    data = prepare(root)
    video(data, out / "M34_Pelota.mp4")
    (out / "M34_Comparador.html").write_text(
        Path("templates/m34.html")
        .read_text()
        .replace("__DATA__", json.dumps(data, allow_nan=False))
    )
