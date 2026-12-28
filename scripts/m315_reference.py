"""Build the test ledger only after checking predictions and label hashes."""

from pathlib import Path

from scripts.m314_broadcast import refs
from scripts.m314_score import digest, reference, rows, write
from scripts.m315_fetch import DATA, DRONE, TV
from scripts.m315_model import OUT, TEST


def check(file):
    for line in Path(file).read_text().splitlines():
        h, p = line.split()
        if digest(Path(p)) != h:
            raise ValueError(p)


def run():
    import pyarrow.parquet as pq

    check("docs/m315-frozen.sha256")
    manifest = "docs/m315-inputs.sha256"
    check(manifest)
    a = pq.read_table(
        DATA / "boxes.parquet",
        filters=[("category", "=", "ball"), ("sequence", "in", TV)],
        columns=["sequence", "frame", "x", "y", "w", "h", "state", "ignore"],
    ).to_pylist()
    data = {
        m: refs(
            [
                r
                for r in a
                if r["sequence"] == m and r["state"] == "visible" and not r["ignore"]
            ]
        )
        for m in TV
    }
    for m in DRONE:
        data[m] = reference(m, DATA, manifest)
    for m, n in [("128057", 6), ("118577", 7)]:
        b = {}
        for r in rows(f"docs/m3{n}-validation.csv"):
            i = int(r["frame"]) - 2250
            if 0 <= i < 750 and r["state"] == "visible":
                if i in b:
                    raise ValueError("duplicate")
                b[i] = (
                    *[float(r[k]) for k in ("x_px", "y_px", "diameter_px")],
                    "historical",
                )
        data[m + "-90"] = b
    for r in rows("docs/m315-review.csv"):
        b = data.setdefault(r["clip"], {})
        i = int(r["frame"])
        if i in b or abs(i % 125 - 62) > 5:
            raise ValueError(i)
        b[i] = (float(r["x"]), float(r["y"]), float(r["diameter"]), "review")
    out = []
    for m in TEST:
        d = data.get(m, {})
        print(m, len(d), list(d)[:2], list(d)[-2:])
        for i, (x, y, diam, tag) in sorted(d.items()):
            if not 0 <= i < 750:
                raise ValueError(i)
            out.append(
                {"clip": m, "frame": i, "x": x, "y": y, "diameter": diam, "sample": tag}
            )
    write(OUT / "reference.csv", out)


if __name__ == "__main__":
    run()
