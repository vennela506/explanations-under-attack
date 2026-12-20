"""CIFAR-10 data: transforms, train/val split, (later) eval subset."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from torch.utils.data import Subset
from torchvision import datasets, transforms

CLASS_NAMES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck",
]

# NOTE: no Normalize here on purpose. Normalization lives inside the model
# (see models.py) so attacks and epsilons operate in [0, 1] pixel space.
TRAIN_TRANSFORM = transforms.Compose([
    transforms.RandomCrop(32, padding=4),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),          # uint8 [0,255] -> float [0,1]
])
EVAL_TRANSFORM = transforms.ToTensor()


def _results_dir(cfg: dict[str, Any]) -> Path:
    path = Path(cfg["paths"]["results_dir"])
    path.mkdir(parents=True, exist_ok=True)
    return path


def get_val_indices(cfg: dict[str, Any], n_train_total: int = 50_000) -> list[int]:
    """Return the indices of the held-out validation images.

    Chosen once with a fixed seed, saved to results/val_indices.json,
    and reloaded from that file on every later call so the split never changes.
    """
    path = _results_dir(cfg) / "val_indices.json"
    if path.exists():
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)["val_indices"]

    n_val = cfg["data"]["val_subset_size"]
    rng = np.random.RandomState(cfg["seed"])      # local RNG: doesn't touch global state
    val_idx = sorted(rng.permutation(n_train_total)[:n_val].tolist())
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"seed": cfg["seed"], "val_indices": val_idx}, f)
    return val_idx


def get_train_val_sets(cfg: dict[str, Any]) -> tuple[Subset, Subset]:
    """Return (train_set, val_set): 49,000 augmented + 1,000 plain images."""
    root = cfg["paths"]["data_dir"]
    train_aug = datasets.CIFAR10(root, train=True, download=True, transform=TRAIN_TRANSFORM)
    train_plain = datasets.CIFAR10(root, train=True, download=True, transform=EVAL_TRANSFORM)

    val_idx = get_val_indices(cfg, n_train_total=len(train_aug))
    val_set_idx = set(val_idx)
    train_idx = [i for i in range(len(train_aug)) if i not in val_set_idx]

    return Subset(train_aug, train_idx), Subset(train_plain, val_idx)