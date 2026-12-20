"""CIFAR-10 data: transforms, train/val split, (later) eval subset."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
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
def get_test_set(cfg: dict[str, Any]) -> datasets.CIFAR10:
    """The full 10,000-image CIFAR-10 test set (no augmentation)."""
    return datasets.CIFAR10(
        cfg["paths"]["data_dir"], train=False, download=True, transform=EVAL_TRANSFORM
    )


def get_eval_indices(cfg: dict[str, Any]) -> list[int]:
    """Return indices of the stratified eval subset (100 test images per class).

    Chosen once with a fixed seed, saved to results/eval_indices.json, and
    reloaded from that file afterwards so every model sees the same images.
    """
    path = _results_dir(cfg) / "eval_indices.json"
    if path.exists():
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)["eval_indices"]

    n_classes = len(CLASS_NAMES)
    per_class = cfg["data"]["eval_subset_size"] // n_classes   # 1000 // 10 = 100
    targets = np.array(get_test_set(cfg).targets)              # labels of all 10,000 test images
    rng = np.random.RandomState(cfg["seed"])                   # local RNG, fixed seed

    chosen: list[int] = []
    for c in range(n_classes):
        class_idx = np.where(targets == c)[0]                  # all test images of class c
        # replace=False: never pick the same image twice
        chosen.extend(rng.choice(class_idx, size=per_class, replace=False).tolist())

    chosen.sort()
    with open(path, "w", encoding="utf-8") as f:
        json.dump(
            {"seed": cfg["seed"], "per_class": per_class, "eval_indices": chosen}, f
        )
    return chosen


def get_eval_set(cfg: dict[str, Any]) -> Subset:
    """The 1,000-image stratified eval subset as a dataset."""
    return Subset(get_test_set(cfg), get_eval_indices(cfg))
def get_loaders(cfg: dict[str, Any], seed: int | None = None) -> dict[str, DataLoader]:
    """Build the train / val / test / eval DataLoaders.

    `seed` controls the train shuffling order (defaults to cfg['seed']).
    """
    bs = cfg["data"]["batch_size"]
    nw = cfg["data"]["num_workers"]
    common = dict(
        batch_size=bs,
        num_workers=nw,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=nw > 0,   # keep workers alive between epochs (faster)
    )

    train_set, val_set = get_train_val_sets(cfg)

    # Dedicated generator: the shuffle order depends only on this seed,
    # not on whatever else happened to use the global RNG before.
    g = torch.Generator()
    g.manual_seed(cfg["seed"] if seed is None else seed)

    return {
        "train": DataLoader(train_set, shuffle=True, drop_last=True, generator=g, **common),
        "val": DataLoader(val_set, shuffle=False, **common),
        "test": DataLoader(get_test_set(cfg), shuffle=False, **common),
        "eval": DataLoader(get_eval_set(cfg), shuffle=False, **common),
    }