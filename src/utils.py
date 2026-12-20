"""Shared helpers: config loading, seeding, device, run provenance."""
from __future__ import annotations

import hashlib
import json
import platform
import random
import subprocess
import sys
from datetime import datetime
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml

# Project root = the folder that contains src/. Used so git commands work
# no matter which folder you launch Python from.
PROJECT_ROOT = Path(__file__).resolve().parent.parent


# ----------------------------------------------------------------------
# Part 1: config, seeding, device
# ----------------------------------------------------------------------
def load_config(path: str | Path = "config.yaml") -> dict[str, Any]:
    """Read the YAML config file and return it as a nested dict."""
    # encoding="utf-8" avoids surprises on Windows, where the default
    # encoding can differ from Linux/Colab.
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def set_seed(seed: int, deterministic: bool = True) -> None:
    """Seed every random number generator we use.

    Python, NumPy and PyTorch each keep their own RNG, so all three
    must be seeded or results will differ between runs.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)  # harmless if there is no GPU
    if deterministic:
        # Makes cuDNN pick the same algorithms every time. This can be
        # slightly slower, but it is needed for reproducible results.
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def get_device() -> torch.device:
    """Return the GPU if one is available, otherwise the CPU."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ----------------------------------------------------------------------
# Part 2: provenance (what code / config / machine produced a result)
# ----------------------------------------------------------------------
def get_env_info() -> dict[str, str]:
    """Collect Python, package, and GPU info for reproducibility logs."""
    info: dict[str, str] = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "cuda_available": str(torch.cuda.is_available()),
        "gpu_name": (
            torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
        ),
    }
    for pkg in ["torch", "torchvision", "numpy", "scipy", "pandas", "matplotlib"]:
        try:
            info[pkg] = version(pkg)
        except PackageNotFoundError:
            info[pkg] = "not installed"
    return info


def config_hash(cfg: dict[str, Any]) -> str:
    """Return a short fingerprint of the config.

    sort_keys=True makes the text identical no matter what order the
    keys were written in, so the same settings always give the same hash.
    """
    text = json.dumps(cfg, sort_keys=True)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:10]


def get_git_commit() -> str:
    """Return the short git commit hash, with '-dirty' if there are
    uncommitted changes. Returns 'unknown' if git is unavailable."""
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=PROJECT_ROOT, stderr=subprocess.DEVNULL, text=True,
        ).strip()
        status = subprocess.check_output(
            ["git", "status", "--porcelain"],
            cwd=PROJECT_ROOT, stderr=subprocess.DEVNULL, text=True,
        ).strip()
        return commit + ("-dirty" if status else "")
    except (FileNotFoundError, subprocess.CalledProcessError):
        return "unknown"


def append_experiment_log(
    title: str,
    cfg: dict[str, Any],
    seed: int,
    result: str,
    notes: str = "",
    command: str | None = None,
    path: str | Path = "logs/experiment_log.md",
) -> None:
    """Append one run entry to the experiment log (Markdown)."""
    if command is None:
        command = " ".join(["python"] + sys.argv)
    stamp = datetime.now().strftime("%Y-%m-%d %H:%M")
    entry = (
        f"\n## {stamp} | {title}\n"
        f"- Command: `{command}`\n"
        f"- Config hash: `{config_hash(cfg)}`\n"
        f"- Git commit: `{get_git_commit()}`\n"
        f"- Seed: {seed}\n"
        f"- Key result: {result}\n"
        f"- Notes: {notes or '-'}\n"
    )
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # "a" = append, so earlier entries are never overwritten.
    with open(path, "a", encoding="utf-8") as f:
        f.write(entry)