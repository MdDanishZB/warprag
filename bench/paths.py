"""Where WarpRAG reads data and writes results on Kaggle, Colab or a local machine.

Kaggle (the main platform):
  * attached datasets are read-only under /kaggle/input/...
  * everything we write goes under /kaggle/working (kept as notebook output)

Override with environment variables:
  WARPRAG_DATA     directory for downloaded / cached datasets
  WARPRAG_RESULTS  directory for CSVs and plots
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
KAGGLE_INPUT = Path("/kaggle/input")
KAGGLE_WORKING = Path("/kaggle/working")


def platform() -> str:
    if os.environ.get("KAGGLE_KERNEL_RUN_TYPE") or KAGGLE_WORKING.is_dir():
        return "kaggle"
    if os.environ.get("COLAB_RELEASE_TAG") or "google.colab" in sys.modules:
        return "colab"
    return "local"


def data_dir() -> Path:
    env = os.environ.get("WARPRAG_DATA")
    if env:
        p = Path(env)
    elif platform() == "kaggle":
        p = KAGGLE_WORKING / "data"
    elif platform() == "colab":
        drive = Path("/content/drive/MyDrive")
        p = drive / "warprag" / "data" if drive.is_dir() else Path("/content/data")
    else:
        p = REPO_ROOT / "data"
    p.mkdir(parents=True, exist_ok=True)
    return p


def results_dir(sub: str | None = None) -> Path:
    env = os.environ.get("WARPRAG_RESULTS")
    p = Path(env) if env else REPO_ROOT / "results"
    if sub:
        p = p / sub
    p.mkdir(parents=True, exist_ok=True)
    return p


def input_dirs() -> list[Path]:
    """Read-only places to look for files: attached Kaggle datasets, then the data dir."""
    dirs = []
    if KAGGLE_INPUT.is_dir():
        dirs.append(KAGGLE_INPUT)
    dirs.append(data_dir())
    return dirs


def find_file(name: str) -> Path | None:
    """First file called `name` in the data dir or any attached Kaggle dataset."""
    direct = data_dir() / name
    if direct.is_file():
        return direct
    for root in input_dirs():
        for hit in root.rglob(name):
            if hit.is_file():
                return hit
    return None
