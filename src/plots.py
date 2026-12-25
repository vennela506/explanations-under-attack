"""Plotting helpers. Every figure is saved as PNG (200 dpi) and PDF."""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

from src.data import CLASS_NAMES, get_eval_set, get_test_set, get_train_val_sets
from src.utils import load_config


def save_figure(fig: plt.Figure, name: str, cfg: dict[str, Any]) -> None:
    """Save a figure to results/figures/{name}.png and .pdf, then close it."""
    out = Path(cfg["paths"]["results_dir"]) / "figures"
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / f"{name}.png", dpi=200, bbox_inches="tight")
    fig.savefig(out / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"saved {out / name}.png (+ .pdf)")


def _subset_labels(subset) -> np.ndarray:
    """Labels of a torch Subset, read without loading any images."""
    return np.array(subset.dataset.targets)[subset.indices]


# ----------------------------------------------------------------------
# E0: data sanity
# ----------------------------------------------------------------------
def plot_sample_grid(cfg: dict[str, Any], n: int = 16) -> None:
    """4x4 grid of random eval-subset images with their class names."""
    eval_set = get_eval_set(cfg)
    rng = np.random.RandomState(cfg["seed"])          # fixed -> same grid every time
    picks = rng.choice(len(eval_set), size=n, replace=False)

    fig, axes = plt.subplots(4, 4, figsize=(6, 6.6))
    for ax, i in zip(axes.flat, picks):
        x, y = eval_set[int(i)]
        # PyTorch stores images as (C, H, W); matplotlib wants (H, W, C).
        ax.imshow(x.permute(1, 2, 0).numpy())
        ax.set_title(CLASS_NAMES[y], fontsize=9)
        ax.axis("off")
    fig.suptitle("E0: random samples from the eval subset", fontsize=11)
    fig.tight_layout()
    save_figure(fig, "E0_sample_grid", cfg)


def plot_class_balance(cfg: dict[str, Any]) -> None:
    """Bar charts of images per class for train, val, test and eval."""
    train_set, val_set = get_train_val_sets(cfg)
    test_set = get_test_set(cfg)
    eval_set = get_eval_set(cfg)
    splits = {
        "train (49k)": _subset_labels(train_set),
        "val (1k)": _subset_labels(val_set),
        "test (10k)": np.array(test_set.targets),
        "eval subset (1k)": _subset_labels(eval_set),
    }

    fig, axes = plt.subplots(1, 4, figsize=(14, 3.2))
    for ax, (name, labels) in zip(axes, splits.items()):
        counts = np.bincount(labels, minlength=len(CLASS_NAMES))
        ax.bar(range(len(CLASS_NAMES)), counts, color="tab:blue")
        ax.set_title(name, fontsize=10)
        ax.set_xticks(range(len(CLASS_NAMES)))
        ax.set_xticklabels(CLASS_NAMES, rotation=90, fontsize=7)
        ax.set_ylabel("images")
        ax.set_ylim(0, counts.max() * 1.15)   # leave room so bars don't touch the top
    fig.suptitle("E0: class balance per split", fontsize=11)
    fig.tight_layout()
    save_figure(fig, "E0_class_balance", cfg)


def print_pixel_stats(cfg: dict[str, Any]) -> None:
    """Print pixel range and per-channel mean of the raw test images."""
    # .data is the raw uint8 array (10000, 32, 32, 3). Dividing by 255
    # gives exactly what ToTensor() would produce, but much faster.
    pixels = get_test_set(cfg).data.astype(np.float32) / 255.0
    print(f"test pixels: min={pixels.min():.3f} max={pixels.max():.3f}")
    print("per-channel mean (R,G,B):", pixels.mean(axis=(0, 1, 2)).round(4).tolist())
    print("per-channel std  (R,G,B):", pixels.std(axis=(0, 1, 2)).round(4).tolist())


def run_e0(cfg: dict[str, Any]) -> None:
    """Experiment E0: all data sanity outputs."""
    plot_sample_grid(cfg)
    plot_class_balance(cfg)
    print_pixel_stats(cfg)


def main() -> None:
    parser = argparse.ArgumentParser(description="Make figures.")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--figure", choices=["e0"], required=True)
    args = parser.parse_args()
    cfg = load_config(args.config)
    if args.figure == "e0":
        run_e0(cfg)


if __name__ == "__main__":
    main()