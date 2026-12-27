"""Run frozen external stages in an isolated directory. No test labels loaded."""

import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/m312"
OUT = ROOT / "runs/m312"
STAGES = [
    "m35_baseline",
    "m35_extract",
    "m35_model",
    "m36_features",
    "m36_model",
    "m36_track",
    "m37_sky",
    "m37_people",
    "m37_net",
    "m37_track",
    "export37",
    "m38_small",
    "m38_paths",
    "m38_track",
    "m39_appearance",
    "m39_review",
    "m39_export",
    "m311_paths",
    "m311_patches",
    "m311_evidence",
    "m311_residual",
    "m311_select",
    "m311_export",
]
FILES = {
    Path(p).stem: sha
    for sha, p in (
        line.split() for line in (ROOT / "docs/m312.sha256").read_text().splitlines()
    )
    if p.endswith(".mp4")
}


def digest(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def prepare(m, work):
    video = DATA / (m + ".mp4")
    if digest(video) != FILES[m]:
        raise ValueError(m)
    for d in [
        "scripts",
        "profiles",
        "data",
        "docs",
        *["runs/m" + n for n in ("34", "35", "36", "37", "38", "39", "311")],
    ]:
        (work / d).mkdir(parents=True, exist_ok=True)
    for f in ["docs/m34-anchors.json", "docs/m35-anchors.json"] + [
        f"runs/m{k}/{t}" + (".npz" if k == 36 else "")
        for t in ["118575", "118576"]
        for k in [34, 35, 36]
    ]:
        if not (work / f).exists():
            (work / f).symlink_to((ROOT / f).resolve(strict=True))
    for src in (ROOT / "scripts").glob("*.py"):
        s = src.read_text()
        if src.stem in (
            "m35_baseline",
            "m35_track",
            "m36_features",
            "m36_model",
            "m36_track",
        ):
            assert s.count('"132831"') == 1
            s = s.replace('"132831"', repr(m))
        if src.stem in ("m35_baseline", "m36_features"):
            assert s.count("range(12)") == 1
            s = s.replace("range(12)", "range((profile(m)[1]+499)//500)")
        (work / "scripts" / src.name).write_text(s)
    dest = work / "data" / (m + ".mp4")
    if not dest.exists():
        temp = dest.with_suffix(".tmp.mp4")
        subprocess.run(
            [
                "ffmpeg",
                "-loglevel",
                "error",
                "-y",
                "-threads",
                "2",
                "-i",
                str(video),
                "-an",
                "-filter_threads",
                "1",
                "-vf",
                "scale=4096:630:flags=area,pad=4096:1080:0:224,setsar=1",
                "-pix_fmt",
                "yuv420p",
                "-c:v",
                "libx264",
                "-threads",
                "2",
                "-preset",
                "ultrafast",
                "-crf",
                "0",
                "-video_track_timescale",
                "90000",
                str(temp),
            ],
            check=True,
        )
        temp.replace(dest)
    spec = json.loads((ROOT / "profiles/m35.json").read_text())
    spec[m] = [digest(dest), 750, 0]
    (work / "profiles/m35.json").write_text(json.dumps(spec))


def run(m, work, start):
    work = work.resolve()
    if work == ROOT or ROOT.is_relative_to(work):
        raise ValueError("Use a separate working directory")
    prepare(m, work)
    env = dict(
        os.environ,
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        PYTHONPATH="",
    )
    for stage in STAGES[STAGES.index(start) :]:
        print(m, stage, flush=True)
        args = (
            ["-m", "scripts." + stage, m]
            if stage != "export37"
            else ["-c", f"from scripts.m37_track import export; export({m!r},'motion')"]
        )
        subprocess.run([sys.executable, *args], cwd=work, env=env, check=True)
    OUT.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(work / f"runs/m311/M311_{m}.csv", OUT / f"M311_{m}.csv")


if __name__ == "__main__":
    m = sys.argv[1]
    if m not in FILES:
        raise ValueError(m)
    run(m, Path(sys.argv[2]) / m, sys.argv[3] if len(sys.argv) > 3 else STAGES[0])
