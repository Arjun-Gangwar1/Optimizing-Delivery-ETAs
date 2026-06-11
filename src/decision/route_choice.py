"""Phase 4 — FTL vs Carting decision framework.

Empirical finding that drives the design
-----------------------------------------
Within *every* distance band, FTL runs at a lower actual/OSRM delay factor than
Carting (e.g. short legs: 1.95 vs 2.35), i.e. FTL is consistently more
time-efficient — most so on short corridors. But FTL costs more to dispatch and
only pays off when its fixed truck cost amortises over enough volume.

So the framework weighs three levers the brief asks for — distance, time-of-day,
and the source hub's graph position — plus corridor VOLUME (consolidation):

    expected_cost(route) = transport_cost(route, corridor_volume)
                         + value_per_min * expected_time(route, profile)
                         + P(breach | route, profile) * breach_penalty

* expected_time uses the EMPIRICAL median delay factor for the (route, distance
  band, time-of-day) cell -> time = osrm_time * factor. Transparent, not a
  black box.
* FTL transport cost per shipment falls as corridor volume rises (a fuller
  truck); Carting cost is a flat per-kg charge.

We recommend the lower-cost option per leg and summarise into a decision matrix
over distance x source-hub-position, plus a heatmap.

Run:  python -m src.decision.route_choice   (after audit)
"""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.utils import get_logger, load_config, set_seed

log = get_logger("decision.route_choice")


def add_profiles(legs: pd.DataFrame, hubs: pd.DataFrame) -> pd.DataFrame:
    """Attach distance band, time-of-day, source graph position, corridor volume."""
    legs = legs.copy()
    legs["dist_band"] = pd.qcut(legs["osrm_distance"], 4,
                                labels=["short", "mid", "long", "trunk"], duplicates="drop")
    legs["tod_bucket"] = pd.cut(legs["start_hour"], [-1, 6, 12, 18, 24],
                                labels=["night", "morning", "afternoon", "evening"])
    btw = hubs.set_index("facility_id")["betweenness"]
    legs["src_betweenness"] = legs["source_center"].map(btw).fillna(0)
    legs["src_position"] = pd.qcut(legs["src_betweenness"].rank(method="first"), 3,
                                   labels=["peripheral", "mid", "central"])
    vol = legs.groupby(["source_center", "destination_center"]).size()
    legs["corridor_volume"] = legs.set_index(
        ["source_center", "destination_center"]).index.map(vol).astype(float)
    return legs


def empirical_factor_table(legs: pd.DataFrame):
    """Median delay factor and breach rate per (route, dist_band, tod) cell."""
    buffer_breach = legs["actual_time"] > legs["sla_promised"]
    tmp = legs.assign(_breach=buffer_breach)
    cell = tmp.groupby(["route_type", "dist_band", "tod_bucket"], observed=True).agg(
        factor=("factor", "median"), breach=("_breach", "mean")).reset_index()
    # Fallbacks for sparse cells.
    by_route = tmp.groupby("route_type", observed=True).agg(
        factor=("factor", "median"), breach=("_breach", "mean"))
    return cell, by_route


def lookup(cell, by_route, route, dist_band, tod, col):
    m = cell[(cell.route_type == route) & (cell.dist_band == dist_band)
             & (cell.tod_bucket == tod)]
    if len(m):
        return float(m.iloc[0][col])
    return float(by_route.loc[route, col])


def main() -> None:
    cfg = load_config()
    set_seed(cfg["seed"])
    cm = cfg["cost_model"]
    buffer = cfg["sla"]["buffer"]

    legs = pd.read_parquet(cfg["paths"]["od_legs"])
    legs = legs[(legs.osrm_time > 0) & (legs.actual_time > 0)].copy()
    legs["sla_promised"] = legs["osrm_time"] * buffer
    hubs = pd.read_parquet(f"{cfg['paths']['processed_dir']}/hub_metrics.parquet")
    legs = add_profiles(legs, hubs)

    cell, by_route = empirical_factor_table(legs)

    # ---- Expected time & breach prob under each route type ----------------
    for route in ["FTL", "Carting"]:
        f = legs.apply(lambda r: lookup(cell, by_route, route, r.dist_band,
                                        r.tod_bucket, "factor"), axis=1)
        b = legs.apply(lambda r: lookup(cell, by_route, route, r.dist_band,
                                        r.tod_bucket, "breach"), axis=1)
        legs[f"t_{route}"] = legs["osrm_time"] * f
        legs[f"breach_{route}"] = b

    # ---- Per-shipment cost model -----------------------------------------
    carting_cost = cm["carting_cost_per_kg"] * cm["shipment_kg"]      # flat
    load_factor = np.minimum(1.0, legs["corridor_volume"] / cm["volume_for_full_truck"])
    ftl_per_shipment = cm["ftl_dispatch_cost"] / (
        cm["truck_capacity_shipments"] * np.maximum(load_factor, 1 / cm["truck_capacity_shipments"]))

    legs["cost_FTL"] = (ftl_per_shipment
                        + cm["value_per_min"] * legs["t_FTL"]
                        + legs["breach_FTL"] * cm["breach_penalty"])
    legs["cost_Carting"] = (carting_cost
                            + cm["value_per_min"] * legs["t_Carting"]
                            + legs["breach_Carting"] * cm["breach_penalty"])
    legs["recommend"] = np.where(legs["cost_FTL"] <= legs["cost_Carting"], "FTL", "Carting")
    legs["time_saved_ftl"] = legs["t_Carting"] - legs["t_FTL"]
    legs["cost_delta_ftl"] = legs["cost_FTL"] - legs["cost_Carting"]   # -ve = FTL cheaper

    # ---- Outputs ----------------------------------------------------------
    matrix = legs.groupby(["dist_band", "src_position"], observed=True).agg(
        n_legs=("recommend", "size"),
        pct_ftl=("recommend", lambda s: float((s == "FTL").mean() * 100)),
        avg_time_saved_ftl=("time_saved_ftl", "mean"),
        avg_corridor_volume=("corridor_volume", "mean"),
    ).reset_index()
    matrix.to_parquet(f"{cfg['paths']['processed_dir']}/decision_matrix.parquet", index=False)

    cols = ["trip_uuid", "source_center", "destination_center", "route_type",
            "dist_band", "tod_bucket", "src_position", "corridor_volume",
            "t_FTL", "t_Carting", "time_saved_ftl", "cost_FTL", "cost_Carting",
            "cost_delta_ftl", "recommend"]
    legs[cols].to_parquet(f"{cfg['paths']['processed_dir']}/route_recommendations.parquet",
                          index=False)

    # Heatmap: % recommended FTL by distance band x source hub position.
    pivot = legs.pivot_table(index="dist_band", columns="src_position",
                             values="recommend", observed=True,
                             aggfunc=lambda s: (s == "FTL").mean() * 100)
    fig, ax = plt.subplots(figsize=(7.5, 5))
    im = ax.imshow(pivot.values, cmap="RdYlGn", vmin=0, vmax=100, aspect="auto")
    ax.set_xticks(range(len(pivot.columns))); ax.set_xticklabels(pivot.columns)
    ax.set_yticks(range(len(pivot.index))); ax.set_yticklabels(pivot.index)
    ax.set_xlabel("Source hub graph position (betweenness tertile)")
    ax.set_ylabel("Corridor distance band")
    for i in range(pivot.shape[0]):
        for j in range(pivot.shape[1]):
            ax.text(j, i, f"{pivot.values[i, j]:.0f}%", ha="center", va="center",
                    fontweight="bold")
    fig.colorbar(im, ax=ax, label="% legs where FTL is lower total cost")
    ax.set_title("FTL vs Carting decision framework", fontweight="bold")
    fig.tight_layout()
    fig.savefig(f"{cfg['paths']['figures_dir']}/route_decision_matrix.png", bbox_inches="tight")
    plt.close(fig)

    share = (legs["recommend"] == "FTL").mean() * 100
    flip = (legs["recommend"] != legs["route_type"]).mean() * 100
    agree = ((legs["recommend"] == legs["route_type"])).mean() * 100
    log.info("Recommend FTL on %.1f%% of legs (current usage FTL=%.1f%%)",
             share, (legs.route_type == "FTL").mean() * 100)
    log.info("Framework agrees with current choice on %.1f%%, suggests a switch on %.1f%%",
             agree, flip)
    log.info("Decision matrix (distance x source position):")
    for r in matrix.itertuples():
        log.info("  %-6s | %-10s | n=%-5d FTL=%.0f%% timeSaved=%.1fmin vol=%.0f",
                 r.dist_band, r.src_position, r.n_legs, r.pct_ftl,
                 r.avg_time_saved_ftl, r.avg_corridor_volume)


if __name__ == "__main__":
    main()
