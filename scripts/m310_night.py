"""Post hoc audit of systematic samples from nighttime withdrawals."""

import av
import cv2
import numpy as np

from scripts.m310_report import OLD, ROOT, point, rows


def run():
    cv2.setNumThreads(1)
    m = "118578"
    rs = rows(OLD / f"M39_{m}.csv")
    idx = np.array([int(r["frame"]) for r in rs if r["decision"] == "withdraw"])
    ts = idx[(np.arange(12) * len(idx) // 12 + len(idx) // 24)]
    print(ts, flush=True)
    c = av.open("data/118578.mp4")
    s = c.streams.video[0]
    s.codec_context.thread_count = 3
    out = []
    for t in map(int, ts):
        x, y = point(rs[t], "previous_").astype(int)
        x = max(110, min(3986, x))
        y = max(55, min(1025, y))
        c.seek(max(0, t - 5) * 3600, stream=s)
        frames = []
        for f in c.decode(s):
            i = f.pts // 3600
            if i in (t - 5, t, t + 5):
                p = f.to_ndarray(format="bgr24")[
                    y - 55 : y + 55, x - 110 : x + 110
                ].copy()
                cv2.putText(p, str(t), (0, 15), 0, 0.43, (0, 255, 255))
                cv2.circle(p, (110, 55), 12, (0, 0, 255), 1)
                frames.append(p)
            if i >= t + 5:
                break
        out.append(np.hstack(frames))
    if not cv2.imwrite(str(ROOT / "night.jpg"), np.vstack(out)):
        raise OSError("night.jpg")
    c.close()


if __name__ == "__main__":
    run()
