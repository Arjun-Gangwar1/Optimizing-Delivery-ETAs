"""Unit tests for Phase 1: aggregation invariants + the leakage guard.

These run on a tiny synthetic frame, so they are fast and independent of the
54 MB raw CSV. The leakage guard is the most important test in the repo: it is
the thing that stops us from accidentally feeding the target into the model.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.pipeline.build_dataset import build_od_legs, build_trips, parse_facility
from src.utils import load_config


def _synthetic_raw() -> pd.DataFrame:
    """Two trips, one with two scans on a single leg, one with two legs."""
    base = dict(data="training", route_schedule_uuid="r1",
                segment_osrm_distance=5.0, actual_distance_to_destination=5.0)
    rows = [
        # trip A: one leg (S->M), two cumulative scans -> last=actual 20/osrm 10
        dict(trip_uuid="A", source_center="S", destination_center="M",
             source_name="Surat_X_DC (Gujarat)", destination_name="Mumbai_Y_H (Maharashtra)",
             route_type="Carting", cutoff_factor=1, actual_time=8, osrm_time=5,
             osrm_distance=4, start_scan_to_end_scan=8, factor=1.6,
             segment_actual_time=8, segment_osrm_time=5, segment_factor=1.6,
             od_start_time="2018-09-20 03:00:00", od_end_time="2018-09-20 04:00:00",
             trip_creation_time="2018-09-20 02:00:00", **base),
        dict(trip_uuid="A", source_center="S", destination_center="M",
             source_name="Surat_X_DC (Gujarat)", destination_name="Mumbai_Y_H (Maharashtra)",
             route_type="Carting", cutoff_factor=2, actual_time=20, osrm_time=10,
             osrm_distance=9, start_scan_to_end_scan=20, factor=2.0,
             segment_actual_time=12, segment_osrm_time=5, segment_factor=2.4,
             od_start_time="2018-09-20 03:00:00", od_end_time="2018-09-20 04:00:00",
             trip_creation_time="2018-09-20 02:00:00", **base),
        # trip B: two legs (S->M, M->D)
        dict(trip_uuid="B", source_center="S", destination_center="M",
             source_name="Surat_X_DC (Gujarat)", destination_name="Mumbai_Y_H (Maharashtra)",
             route_type="FTL", cutoff_factor=1, actual_time=30, osrm_time=20,
             osrm_distance=18, start_scan_to_end_scan=30, factor=1.5,
             segment_actual_time=30, segment_osrm_time=20, segment_factor=1.5,
             od_start_time="2018-09-21 14:00:00", od_end_time="2018-09-21 16:00:00",
             trip_creation_time="2018-09-21 13:00:00", **base),
        dict(trip_uuid="B", source_center="M", destination_center="D",
             source_name="Mumbai_Y_H (Maharashtra)", destination_name="Delhi_Z_HB (Delhi)",
             route_type="FTL", cutoff_factor=1, actual_time=50, osrm_time=40,
             osrm_distance=35, start_scan_to_end_scan=50, factor=1.25,
             segment_actual_time=50, segment_osrm_time=40, segment_factor=1.25,
             od_start_time="2018-09-21 18:00:00", od_end_time="2018-09-21 22:00:00",
             trip_creation_time="2018-09-21 13:00:00", **base),
    ]
    df = pd.DataFrame(rows)
    for c in ["trip_creation_time", "od_start_time", "od_end_time"]:
        df[c] = pd.to_datetime(df[c])
    return df


def test_parse_facility():
    assert parse_facility("Anand_VUNagar_DC (Gujarat)") == ("Anand", "Gujarat", "DC")
    assert parse_facility("Delhi_Z_HB (Delhi)") == ("Delhi", "Delhi", "HB")
    assert parse_facility("") == ("Unknown", "Unknown", "Unknown")


def test_cumulative_takes_last_and_segment_sums():
    legs = build_od_legs(_synthetic_raw())
    leg_a = legs[(legs.trip_uuid == "A")].iloc[0]
    # cumulative -> last scan value (20 / 10), not the sum of scans
    assert leg_a["actual_time"] == 20
    assert leg_a["osrm_time"] == 10
    # segment -> sum of per-scan deltas (8 + 12 = 20)
    assert leg_a["segment_actual_time"] == 20
    # factor recomputed from leg totals
    assert leg_a["factor"] == pytest.approx(2.0)
    assert leg_a["n_scans"] == 2


def test_trip_rollup_sums_legs_and_orders_hops():
    legs = build_od_legs(_synthetic_raw())
    trips = build_trips(legs).set_index("trip_uuid")
    # trip B spans two legs: actual 30+50=80, osrm 20+40=60
    assert trips.loc["B", "actual_time"] == 80
    assert trips.loc["B", "osrm_time"] == 60
    assert trips.loc["B", "n_legs"] == 2
    # hop ordering by od_start_time: origin S, final D
    assert trips.loc["B", "origin_center"] == "S"
    assert trips.loc["B", "final_center"] == "D"


def test_leakage_guard_columns_defined():
    """The config MUST blocklist target-derived columns from being features."""
    cfg = load_config()
    leaky = set(cfg["leaky_columns"])
    for must_block in ["actual_time", "factor", "segment_actual_time",
                       "start_scan_to_end_scan"]:
        assert must_block in leaky, f"{must_block} must be in leaky_columns"


def test_no_leaky_feature_helper():
    """assert_no_leakage rejects any feature list touching the target."""
    from src.models.features import assert_no_leakage
    assert_no_leakage(["osrm_time", "osrm_distance", "route_type"])  # ok
    with pytest.raises(ValueError):
        assert_no_leakage(["osrm_time", "actual_time"])  # leak -> raise
