"""Render all scorable windows, followed by the two longer case studies."""

import sys
import zipfile
from pathlib import Path

import numpy as np

from scripts.m37_view import GOLD, MINT, PINK, comparison, movie, text
from scripts.m310_report import MATCHES, OLD, ROOT, classify, point, reference, rows

TITLES = {
    "carry": "Conduccion probable",
    "travel": "Pelota en movimiento",
    "restart": "Pelota casi quieta",
    "flight": "Trayectoria aerea",
    "duel": "Disputa entre jugadores",
}
LABELS = {
    "hit": "Acierto",
    "wrong": "Desvio",
    "empty": "Sin deteccion",
    "occluded": "Oculta probable",
    "uncertain": "Sin referencia",
}


def cases():
    for extended in (False, True):
        for m in MATCHES:
            refs = reference(m, extended)
            for w in sorted(
                {int(r["window"]) for r in refs if r["state"] == "visible"}
            ):
                group = [r for r in refs if int(r["window"]) == w]
                a, b = int(group[0]["frame"]), int(group[-1]["frame"])
                extra = 8 if not extended else 0
                yield m, a, b + extra, group, extended


def render(m, a, end, group, extended):
    b = int(group[-1]["frame"])
    pred = rows(OLD / f"M39_{m}.csv")
    gt = np.full((len(pred), 2), np.nan)
    for r in group:
        gt[int(r["frame"])] = point(r)
    x, y = np.clip(
        np.nanmedian(gt[a : b + 1], axis=0) - [312, 192], 0, [3472, 696]
    ).astype(int)
    title = ("Caso ampliado   /   " if extended else "Grilla   /   ") + TITLES[
        group[0]["situation"]
    ]
    states = [classify(r, point(pred[int(r["frame"])])) for r in group]
    caption = f"{states.count('hit')} aciertos    /    {states.count('empty')} sin deteccion    /    {states.count('wrong')} desvios"
    # When the proposal is far away, show its actual region with an explicit offset.
    other = None
    for j, state in enumerate(states):
        if state == "wrong":
            u, v = point(pred[a + j])
            if not (x <= u < x + 624 and y <= v < y + 384):
                ox, oy = np.clip(np.array([u - 312, v - 192]), 0, [3472, 696]).astype(
                    int
                )
                other = iter(
                    comparison(
                        m, a, b, ox, oy, title, caption, pred, gt, "Referencia", "M3.9"
                    )
                )
                break
    freeze = None
    for i, im in enumerate(
        comparison(m, a, b, x, y, title, caption, pred, gt, "Referencia", "M3.9")
    ):
        if other is not None:
            alternate = next(other)
            if states[i] == "wrong":
                im[144:528, 648:1272] = alternate[144:528, 648:1272]
                im[92:144, 648:] = (31, 24, 13)
                offset = np.linalg.norm(point(pred[a + i]) - gt[a + i])
                text(
                    im,
                    f"M3.9   /   Otro recorte a {offset:.0f} px",
                    648,
                    126,
                    0.66,
                    MINT,
                )
        im[92:144, :630] = (31, 24, 13)
        im[590:646, :] = (31, 24, 13)
        label = (
            "Referencia aproximada"
            if group[i]["state"] == "visible"
            else "Sin centro verificable"
        )
        text(im, label, 16, 126, 0.66, PINK)
        color = MINT if states[i] == "hit" else GOLD
        text(im, LABELS[states[i]], 930, 574, 0.7, color)
        text(
            im,
            "Rosa = referencia     /     Verde = deteccion     /     Amarillo = estimacion sin puntuar     /     1 diametro de tolerancia",
            16,
            619,
            0.52,
        )
        if states[i] == "wrong" and freeze is None:
            freeze = (im.copy(), a + i)
        yield im
    if other is not None:
        other.close()
    for _ in range(end - b):
        pause, shown = (
            (im.copy(), b) if freeze is None else (freeze[0].copy(), freeze[1])
        )
        pause[:47, 740:] = (31, 24, 13)
        text(pause, f"{m}     /     Revision     /     cuadro {shown}", 745, 33, 0.55)
        yield pause


def pack(path):
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        for m in MATCHES:
            for src in (OLD / f"M39_{m}.csv", ROOT / f"native-{m}.csv"):
                z.write(src, src.name)
        for name in (
            "night.jpg",
            "flight.json",
            "results.json",
            "grid.csv",
            "windows.csv",
            "events.csv",
            "jumps.csv",
        ):
            z.write(ROOT / name, name)
        for f in [
            Path("docs/M310.md"),
            Path("docs/M310-protocolo.md"),
            Path("docs/m310.sha256"),
            *Path("docs").glob("m310-*.csv"),
        ]:
            if f.name not in ("m310-windows.csv", "m310-jumps.csv"):
                z.write(f, str(f))


if __name__ == "__main__":
    dest = Path(sys.argv[1])
    movie(dest, list(cases()), render, "M310_Validacion.mp4")
    pack(dest / "M310_Resultados.zip")
