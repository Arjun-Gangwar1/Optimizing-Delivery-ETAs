"""Feature selection with a hard leakage guard.

The single most dangerous mistake in this project is feeding a target-derived
column (actual_time, factor, ...) into the model — it would make OSRM-beating
"accuracy" trivial and meaningless. Every model in Phase 3 must route its
feature list through :func:`assert_no_leakage` before fitting.
"""
from __future__ import annotations

from src.utils import load_config


def leaky_columns() -> set[str]:
    """Columns the config forbids as model features (target-derived)."""
    return set(load_config()["leaky_columns"])


def assert_no_leakage(feature_cols: list[str]) -> None:
    """Raise ValueError if any requested feature is a target-derived column."""
    bad = sorted(set(feature_cols) & leaky_columns())
    if bad:
        raise ValueError(
            f"Target leakage: {bad} are derived from actual delivery time and "
            f"must not be used as features. See config 'leaky_columns'."
        )


# Allowed model inputs: OSRM estimates + structural/temporal features only.
# (Graph features — node2vec embeddings — are appended at train time.)
BASE_FEATURES = [
    "osrm_time", "osrm_distance", "actual_distance_to_destination",
    "n_scans", "route_type", "start_hour",
]
