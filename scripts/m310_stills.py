"""Write three frames per grid window for blind offline review."""

from pathlib import Path

import av
import cv2

from scripts.m310_report import MATCHES, ROOT, digest, profile


def run(m):
    dest = ROOT / "review/img"
    dest.mkdir(parents=True, exist_ok=True)
    video = Path(f"data/{m}.mp4")
    sha, _, first = profile(m)
    if digest(video) != sha:
        raise ValueError(m)
    with av.open(str(video)) as c:
        st = c.streams.video[0]
        st.codec_context.thread_count = 3
        for center in range(150, 5900, 300):
            c.seek(first + 3600 * (center - 5), stream=st)
            wanted = {center - 5, center, center + 5}
            for f in c.decode(st):
                i = (f.pts - first) // 3600
                if i not in wanted:
                    if i > center + 5:
                        break
                    continue
                if f.pts != first + 3600 * i or (f.width, f.height) != (4096, 1080):
                    raise ValueError(i)
                if not cv2.imwrite(
                    str(dest / f"{m}-{i}.jpg"),
                    f.to_ndarray(format="bgr24"),
                    [cv2.IMWRITE_JPEG_QUALITY, 80],
                ):
                    raise OSError(i)
                wanted.remove(i)
                if not wanted:
                    break
            if wanted:
                raise ValueError(wanted)


if __name__ == "__main__":
    cv2.setNumThreads(1)
    for m in MATCHES:
        run(m)
