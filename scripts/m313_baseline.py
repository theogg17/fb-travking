"""Run M3.12 adapter unchanged apart from the list of files on the temporal control."""

import sys
from pathlib import Path

from scripts import m312_run
from scripts.m313_native import EXTRA, PROJECT, ROOT


def run(m, work):
    if m not in EXTRA:
        raise ValueError(m)
    m312_run.DATA = PROJECT / "data/m313"
    m312_run.FILES = EXTRA
    m312_run.OUT = ROOT / "baseline"
    m312_run.run(m, work / m, m312_run.STAGES[0])


if __name__ == "__main__":
    run(sys.argv[1], Path(sys.argv[2]))
