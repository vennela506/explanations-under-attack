"""Shared helpers: config loading, seeding, device selection."""
from __future__ import annotations

import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml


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