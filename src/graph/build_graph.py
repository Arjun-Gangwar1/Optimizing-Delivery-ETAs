"""Phase 1b — build the directed corridor graph from OD legs.

Nodes  = facilities (every source/destination center), enriched with
         city/state/type and traffic stats.
Edges  = directed corridors (source -> destination). Edge weight is the
         **median actual/OSRM delay ratio** for that corridor (right-skewed,
         so median not mean), with volume and SLA-breach attributes.

We emit:
* ``edges.parquet``  — STRATIFIED by route_type x time-of-day (the brief's
  requirement); one row per (corridor, route_type, tod_bucket).
* ``nodes.parquet``  — facility table.
* ``network.graphml``— a corridor-level DiGraph (one edge per corridor) used
  for centrality / bottleneck analysis in Phase 2.

Run:  python -m src.graph.build_graph   (after build_dataset)
"""
from __future__ import annotations

import networkx as nx
import numpy as np
import pandas as pd

from src.utils import get_logger, load_config

log = get_logger("graph.build_graph")


def tod_bucket(hour: float, buckets: dict[str, list[int]]) -> str:
    """Map an hour (0-23) to a configured time-of-day bucket label."""
    if pd.isna(hour):
        return "unknown"
    for label, (lo, hi) in buckets.items():
        if lo <= hour < hi:
            return label
    return "unknown"


def build_stratified_edges(legs: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """One row per (corridor, route_type, tod_bucket) with delay statistics."""
    buckets = cfg["time_of_day_buckets"]
    thr = cfg["audit"]["chronic_factor_threshold"]
    legs = legs.copy()
    legs["tod_bucket"] = legs["start_hour"].apply(lambda h: tod_bucket(h, buckets))

    keys = ["source_center", "destination_center", "route_type", "tod_bucket"]
    edges = legs.groupby(keys).agg(
        n_trips=("factor", "size"),
        median_factor=("factor", "median"),
        mean_factor=("factor", "mean"),
        median_actual=("actual_time", "median"),
        median_osrm=("osrm_time", "median"),
        median_distance=("osrm_distance", "median"),
        breach_rate=("factor", lambda s: float((s > thr).mean())),
    ).reset_index()
    # Carry endpoint metadata for convenience.
    meta = legs.groupby(["source_center", "destination_center"]).agg(
        source_name=("source_name", "first"),
        destination_name=("destination_name", "first"),
        source_state=("source_state", "first"),
        destination_state=("destination_state", "first"),
    ).reset_index()
    edges = edges.merge(meta, on=["source_center", "destination_center"], how="left")
    log.info("Built %d stratified corridor rows (%d unique corridors)",
             len(edges), edges.groupby(['source_center','destination_center']).ngroups)
    return edges


def build_nodes(legs: pd.DataFrame) -> pd.DataFrame:
    """Facility table: identity, metadata and in/out traffic volume."""
    out = legs.groupby("source_center").agg(
        out_trips=("factor", "size"), out_median_factor=("factor", "median"),
        name=("source_name", "first"), state=("source_state", "first"),
        city=("source_city", "first"), ftype=("source_type", "first"),
    )
    inc = legs.groupby("destination_center").agg(
        in_trips=("factor", "size"), in_median_factor=("factor", "median"),
        name=("destination_name", "first"), state=("destination_state", "first"),
        city=("destination_city", "first"), ftype=("destination_type", "first"),
    )
    nodes = out.join(inc, how="outer", lsuffix="_o", rsuffix="_i")
    # Coalesce metadata that may come from either side.
    for col in ["name", "state", "city", "ftype"]:
        nodes[col] = nodes[f"{col}_o"].fillna(nodes[f"{col}_i"])
        nodes = nodes.drop(columns=[f"{col}_o", f"{col}_i"])
    for col in ["out_trips", "in_trips", "out_median_factor", "in_median_factor"]:
        nodes[col] = nodes[col].fillna(0)
    nodes["total_trips"] = nodes["out_trips"] + nodes["in_trips"]
    nodes = nodes.reset_index().rename(columns={"index": "facility_id"})
    log.info("Built %d facility nodes", len(nodes))
    return nodes


def build_graph(legs: pd.DataFrame, cfg: dict) -> nx.DiGraph:
    """Corridor-level DiGraph (one edge per corridor) for centrality work."""
    thr = cfg["audit"]["chronic_factor_threshold"]
    corr = legs.groupby(["source_center", "destination_center"]).agg(
        n_trips=("factor", "size"),
        median_factor=("factor", "median"),
        median_actual=("actual_time", "median"),
        median_osrm=("osrm_time", "median"),
        breach_rate=("factor", lambda s: float((s > thr).mean())),
    ).reset_index()

    G = nx.DiGraph()
    nodes = build_nodes(legs)
    for r in nodes.itertuples(index=False):
        G.add_node(r.facility_id, name=str(r.name), state=str(r.state),
                   city=str(r.city), ftype=str(r.ftype),
                   total_trips=int(r.total_trips))
    for r in corr.itertuples(index=False):
        G.add_edge(r.source_center, r.destination_center,
                   n_trips=int(r.n_trips),
                   median_factor=float(r.median_factor),
                   median_actual=float(r.median_actual),
                   median_osrm=float(r.median_osrm),
                   breach_rate=float(r.breach_rate),
                   # travel-time weight for shortest-path / weighted betweenness
                   weight=float(r.median_actual))
    log.info("Graph: %d nodes, %d corridor edges", G.number_of_nodes(),
             G.number_of_edges())
    return G


def main() -> None:
    cfg = load_config()
    legs = pd.read_parquet(cfg["paths"]["od_legs"])
    edges = build_stratified_edges(legs, cfg)
    nodes = build_nodes(legs)
    G = build_graph(legs, cfg)

    edges.to_parquet(cfg["paths"]["edges"], index=False)
    nodes.to_parquet(cfg["paths"]["nodes"], index=False)
    nx.write_graphml(G, cfg["paths"]["graph"])
    log.info("Wrote nodes, stratified edges and graphml to data/processed/")


if __name__ == "__main__":
    main()
