"""Phase 1 acceptance tests for src/data.py."""
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from src.data import (
    CLASS_NAMES,
    get_eval_indices,
    get_eval_set,
    get_loaders,
    get_test_set,
    get_train_val_sets,
    get_val_indices,
)
from src.utils import load_config


@pytest.fixture(scope="module")
def cfg(tmp_path_factory):
    """Config whose results/ folder is a temporary directory.

    Tests therefore never overwrite your real results/*.json files.
    num_workers=0 avoids multiprocessing problems on Windows.
    """
    c = load_config("config.yaml")
    c["paths"]["results_dir"] = str(tmp_path_factory.mktemp("results"))
    c["data"]["num_workers"] = 0
    return c


def test_split_sizes(cfg):
    train_set, val_set = get_train_val_sets(cfg)
    assert len(train_set) == 49_000
    assert len(val_set) == 1_000
    assert len(get_test_set(cfg)) == 10_000


def test_train_val_disjoint_and_complete(cfg):
    train_set, val_set = get_train_val_sets(cfg)
    tr, va = set(train_set.indices), set(val_set.indices)
    assert tr.isdisjoint(va)            # no leakage from val into train
    assert len(tr | va) == 50_000       # together they cover every train image


def test_eval_subset_is_stratified(cfg):
    eval_set = get_eval_set(cfg)
    assert len(eval_set) == 1_000
    labels = np.array(eval_set.dataset.targets)[eval_set.indices]
    counts = np.bincount(labels, minlength=len(CLASS_NAMES))
    assert (counts == 100).all(), f"per-class counts: {counts}"


def test_eval_indices_unique_and_in_test_range(cfg):
    idx = get_eval_indices(cfg)
    assert len(set(idx)) == len(idx) == 1_000
    assert min(idx) >= 0 and max(idx) < 10_000


def test_indices_saved_and_reloaded_identically(cfg):
    ev1, va1 = get_eval_indices(cfg), get_val_indices(cfg)
    results = Path(cfg["paths"]["results_dir"])
    assert (results / "eval_indices.json").exists()
    assert (results / "val_indices.json").exists()
    # second call must read the files back and return the same lists
    assert get_eval_indices(cfg) == ev1
    assert get_val_indices(cfg) == va1
    # and what is on disk must equal what was returned
    with open(results / "eval_indices.json", encoding="utf-8") as f:
        assert json.load(f)["eval_indices"] == ev1


def test_fresh_indices_match_committed_files(cfg):
    """Same seed in a fresh folder must reproduce the files saved in results/."""
    for name, getter in [("eval_indices.json", get_eval_indices),
                         ("val_indices.json", get_val_indices)]:
        committed = Path("results") / name
        if not committed.exists():
            pytest.skip(f"{name} not found in results/")
        key = name.replace(".json", "")
        with open(committed, encoding="utf-8") as f:
            assert json.load(f)[key] == getter(cfg)


def test_pixels_in_unit_range(cfg):
    loaders = get_loaders(cfg)
    for split in ["train", "val", "test", "eval"]:
        x, y = next(iter(loaders[split]))
        assert x.dtype == torch.float32
        assert x.shape[1:] == (3, 32, 32)
        assert 0.0 <= float(x.min()) and float(x.max()) <= 1.0, split
        assert int(y.min()) >= 0 and int(y.max()) <= 9


def test_train_shuffle_is_seeded(cfg):
    a = next(iter(get_loaders(cfg)["train"]))[1]
    b = next(iter(get_loaders(cfg)["train"]))[1]
    assert torch.equal(a, b)