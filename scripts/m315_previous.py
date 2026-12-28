"""Repeat the complete previous transfer arm without touching the M3.14 ledger."""

import sys
from pathlib import Path

from scripts import m314_run


def run(path):
    m314_run.OUT = Path("runs/m315/frozen")
    m314_run.run(path, offset=1500 if path.stem.isdigit() else 0)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
