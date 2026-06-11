"""Unit + integration tests for Phases 2-5.

Unit tests are fast and self-contained. The integration tests read the
artifacts produced by a full `make all`; they SKIP (not fail) when those
artifacts are absent, so the default suite stays fast.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from src.graph.audit import _minmax
from src.models.features import BASE_FEATURES, assert_no_leakage
from src.reporting.generate_memo import cr, short
from src.utils import load_config

cfg = load_config()
PDIR = Path(cfg["paths"]["processed_dir"])


def test_minmax_normalises_to_unit_range():
    out = _minmax(pd.Series([10.0, 20.0, 30.0]))
    assert out.min() == 0.0 and out.max() == 1.0
    # constant series must not divide by zero
    assert (_minmax(pd.Series([5.0, 5.0])) == 0.0).all()


def test_base_features_are_leakage_free():
    assert_no_leakage(BASE_FEATURES)  # must not raise


def test_memo_helpers():
    assert short("Gurgaon_Bilaspur_HB (Haryana)") == "Gurgaon_Bilaspur_HB"
    assert cr(2.61e7) == "Rs 2.61 cr"


# ---- integration (require `make all` artifacts) ----------------------------
needs_artifacts = pytest.mark.skipif(
    not (PDIR / "model_metrics.json").exists(),
    reason="model artifacts not built (run `make all`)")


@needs_artifacts
def test_graph_model_beats_baseline():
    m = json.load(open(PDIR / "model_metrics.json"))
    # graph must improve BOTH headline metrics, and the CI must exclude zero.
    assert m["graph"]["within_15"] > m["baseline"]["within_15"]
    assert m["graph"]["mae"] < m["baseline"]["mae"]
    assert m["bootstrap"]["within15_gain_ci"][0] > 0


@needs_artifacts
def test_impact_reduces_late_deliveries():
    imp = json.load(open(PDIR / "impact.json"))
    assert imp["scenario"]["late_after"] < imp["late_before"]
    assert 0 < imp["scenario"]["late_reduction_pct"] < 100


def test_geocode_known_city():
    from src.viz.geo_map import geocode
    lat, lon = geocode("Gurgaon", "Haryana")
    assert 28 < lat < 29 and 76 < lon < 78       # NCR
    # unknown city falls back to state centroid
    assert geocode("Nowhere", "Karnataka") is not None


@needs_artifacts
def test_graphsage_and_shap_present():
    mm = json.load(open(PDIR / "model_metrics.json"))
    assert "graphsage" in mm and mm["graphsage"]["mae"] > 0
    sh = json.load(open(PDIR / "shap_importance.json"))
    # graph-structure features must carry real, non-trivial signal
    assert sh["graph_features_pct"] > 10
