"""Systematically sample new observations outside the visible reference frames."""

import av
import cv2
import numpy as np

from scripts.m311_paths import profile
from scripts.m311_report import GRID, MATCHES, ROOT, reference, refs, rows, write


def run():
    cv2.setNumThreads(1)
    images = []
    records = []
    for m in MATCHES:
        label = reference(m) + reference(m, True) if m in GRID else refs(m)
        skip = {int(r["frame"]) for r in label if r["state"] == "visible"}
        pred = rows(ROOT / f"M311_{m}.csv")
        eligible = [
            i
            for i, r in enumerate(pred)
            if i not in skip and r["decision"] in ("add", "replace")
        ]
        if not eligible:
            continue
        first = profile(m)[2]
        with av.open(f"data/{m}.mp4") as c:
            st = c.streams.video[0]
            st.codec_context.thread_count = 3
            for k in range(5):
                i = eligible[(2 * k + 1) * len(eligible) // 10]
                r = pred[i]
                x, y = int(r["x_px"]), int(r["y_px"])
                c.seek(first + 3600 * max(0, i - 4), stream=st)
                panels = []
                for f in c.decode(st):
                    j = (f.pts - first) // 3600
                    if j in (i - 4, i, i + 4):
                        u, v = np.clip(
                            [x - 100, y - 55], [0, 0], [f.width - 200, f.height - 110]
                        )
                        crop = f.to_ndarray(format="bgr24")[
                            v : v + 110, u : u + 200
                        ].copy()
                        if j == i:
                            cv2.circle(crop, (x - u, y - v), 12, (0, 230, 255), 1)
                        panels.append(crop)
                    if j >= i + 4:
                        break
                if len(panels) != 3:
                    raise ValueError(i)
                idx = len(records) + 1
                cv2.putText(
                    panels[0], f"{idx}   {m} / {i}", (3, 15), 0, 0.43, (255, 255, 255)
                )
                images.append(np.hstack(panels))
                records.append(
                    {
                        "index": idx,
                        "match": m,
                        "frame": i,
                        "decision": r["decision"],
                        "x": x,
                        "y": y,
                        "eligible": len(eligible),
                    }
                )
    write(ROOT / "audit.csv", records)
    for j in range(0, len(images), 10):
        if not cv2.imwrite(
            str(ROOT / f"audit-{1 + j // 10}.jpg"), np.vstack(images[j : j + 10])
        ):
            raise OSError()


if __name__ == "__main__":
    run()
