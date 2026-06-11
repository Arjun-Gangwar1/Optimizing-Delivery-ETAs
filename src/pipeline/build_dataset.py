"""Phase 1a — clean raw segment rows and reconstruct trips / OD legs.

The raw file is at *segment-scan* granularity (144,867 rows, 14,817 trips).
Within each ``(trip_uuid, source_center, destination_center)`` group:

* cumulative columns (actual_time, osrm_time, osrm_distance, distance, factor,
  start_scan_to_end_scan) ACCUMULATE across the scans -> take the LAST value;
* ``segment_*`` columns are per-scan deltas -> SUM them.

We emit two tidy tables:

* ``od_legs.parquet`` — one row per (trip, corridor) leg. This is the unit that
  maps 1:1 onto graph EDGES and is the primary modelling unit.
* ``trips.parquet``   — one row per trip (legs rolled up), for the trip-level
  "% within 15%" business metric.

Run:  python -m src.pipeline.build_dataset
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

from src.utils import get_logger, load_config

log = get_logger("pipeline.build_dataset")

# Cumulative-within-leg columns: value at the last scan is the leg total.
CUMULATIVE = [
    "actual_time", "osrm_time", "osrm_distance",
    "actual_distance_to_destination", "start_scan_to_end_scan",
]
# Per-scan delta columns: sum across scans to get the leg total.
SEGMENT = ["segment_actual_time", "segment_osrm_time", "segment_osrm_distance"]

# State is captured in parentheses, e.g. "Anand_VUNagar_DC (Gujarat)".
_STATE_RE = re.compile(r"\(([^)]+)\)\s*$")
# Facility type is the suffix token before the state: DC / H / HB / PC / ...
_TYPE_RE = re.compile(r"_([A-Za-z]+?)\s*\(")


def parse_facility(name: str) -> tuple[str, str, str]:
    """Return (city, state, facility_type) parsed from a facility name string.

    'Anand_VUNagar_DC (Gujarat)' -> ('Anand', 'Gujarat', 'DC')
    Falls back gracefully when the pattern does not match.
    """
    if not isinstance(name, str) or not name:
        return ("Unknown", "Unknown", "Unknown")
    state_m = _STATE_RE.search(name)
    state = state_m.group(1).strip() if state_m else "Unknown"
    body = _STATE_RE.sub("", name).strip()
    parts = body.split("_")
    city = parts[0].strip() if parts else "Unknown"
    ftype = parts[-1].strip() if len(parts) > 1 else "Unknown"
    return (city or "Unknown", state, ftype or "Unknown")


def load_raw(path: str) -> pd.DataFrame:
    """Load the raw CSV, drop exact duplicate scans, parse timestamps."""
    df = pd.read_csv(path)
    before = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    log.info("Loaded %d rows (%d after dropping %d exact dup scans)",
             before, len(df), before - len(df))
    for col in ["trip_creation_time", "od_start_time", "od_end_time"]:
        df[col] = pd.to_datetime(df[col], errors="coerce")
    # osrm_time arrives as a mix of int/float strings; coerce numerics.
    for col in CUMULATIVE + SEGMENT + ["factor", "segment_factor"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def build_od_legs(df: pd.DataFrame) -> pd.DataFrame:
    """Collapse segment scans into one row per (trip, corridor) leg."""
    keys = ["trip_uuid", "source_center", "destination_center"]
    agg = {
        # trip/leg-constant attributes
        "data": "first", "route_type": "first", "route_schedule_uuid": "first",
        "trip_creation_time": "first", "source_name": "first",
        "destination_name": "first", "od_start_time": "first",
        "od_end_time": "last",
        **{c: "last" for c in CUMULATIVE},      # cumulative -> last scan
        **{c: "sum" for c in SEGMENT},          # per-scan -> sum
    }
    legs = df.sort_values("cutoff_factor").groupby(keys, as_index=False).agg(agg)
    legs["n_scans"] = (
        df.groupby(keys).size().reset_index(name="n_scans")["n_scans"].values
    )
    # Recompute factor from leg totals (never trust a carried-over ratio).
    legs["factor"] = legs["actual_time"] / legs["osrm_time"].replace(0, np.nan)
    legs["seg_factor"] = (
        legs["segment_actual_time"] / legs["segment_osrm_time"].replace(0, np.nan)
    )
    # Facility metadata for both endpoints.
    for role in ["source", "destination"]:
        meta = legs[f"{role}_name"].apply(parse_facility)
        legs[f"{role}_city"] = meta.apply(lambda t: t[0])
        legs[f"{role}_state"] = meta.apply(lambda t: t[1])
        legs[f"{role}_type"] = meta.apply(lambda t: t[2])
    legs["start_hour"] = legs["od_start_time"].dt.hour
    log.info("Built %d OD legs from %d trips", len(legs), legs["trip_uuid"].nunique())
    return legs


def build_trips(legs: pd.DataFrame) -> pd.DataFrame:
    """Roll OD legs up to one row per trip (ordered hops)."""
    legs = legs.sort_values(["trip_uuid", "od_start_time"])
    g = legs.groupby("trip_uuid", as_index=False)
    trips = g.agg(
        route_type=("route_type", "first"),
        trip_creation_time=("trip_creation_time", "first"),
        data=("data", "first"),
        n_legs=("source_center", "size"),
        origin_center=("source_center", "first"),
        final_center=("destination_center", "last"),
        origin_name=("source_name", "first"),
        final_name=("destination_name", "last"),
        actual_time=("actual_time", "sum"),
        osrm_time=("osrm_time", "sum"),
        osrm_distance=("osrm_distance", "sum"),
        actual_distance=("actual_distance_to_destination", "sum"),
        start_hour=("start_hour", "first"),
    )
    trips["factor"] = trips["actual_time"] / trips["osrm_time"].replace(0, np.nan)
    log.info("Built %d trips", len(trips))
    return trips


def main() -> None:
    cfg = load_config()
    df = load_raw(cfg["paths"]["raw"])
    legs = build_od_legs(df)
    trips = build_trips(legs)
    legs.to_parquet(cfg["paths"]["od_legs"], index=False)
    trips.to_parquet(cfg["paths"]["trips"], index=False)
    log.info("Wrote %s and %s", cfg["paths"]["od_legs"], cfg["paths"]["trips"])
    # Quick sanity surface for the operator.
    log.info("OD-leg factor: median=%.2f  mean=%.2f  >1.2 share=%.1f%%",
             legs["factor"].median(), legs["factor"].mean(),
             (legs["factor"] > 1.2).mean() * 100)


if __name__ == "__main__":
    main()
