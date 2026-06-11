"""Shared utilities: config loading, logging, reproducible seeding.

Every module reads the same ``config/config.yaml`` so that paths, seeds and
the explicit consulting assumptions (SLA buffer, cost model) live in exactly
one place and the whole pipeline is reproducible.
"""
from __future__ import annotations

import logging
import os
import random
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import yaml

# Project root = two levels up from this file (src/utils.py -> repo root).
ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / "config" / "config.yaml"


@lru_cache(maxsize=1)
def load_config(path: str | os.PathLike | None = None) -> dict[str, Any]:
    """Load and cache the YAML config. Relative paths are resolved to ROOT."""
    cfg_path = Path(path) if path else DEFAULT_CONFIG
    with open(cfg_path) as fh:
        cfg = yaml.safe_load(fh)
    # Resolve every path entry to an absolute path anchored at the repo root.
    cfg["paths"] = {k: str((ROOT / v)) for k, v in cfg["paths"].items()}
    return cfg


def get_logger(name: str) -> logging.Logger:
    """Return a configured logger (idempotent across imports)."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(
            logging.Formatter("%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
                              datefmt="%H:%M:%S")
        )
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
        logger.propagate = False
    return logger


def set_seed(seed: int) -> None:
    """Seed all RNGs we rely on for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
