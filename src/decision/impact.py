"""Phase 5a — quantify the business impact of upgrading the top bottleneck hubs.

We run a counterfactual SIMULATION at trip (delivery) level:

1. A delivery is LATE when its total actual_time exceeds its SLA promise
   (sum of leg osrm_time x buffer).
2. "Upgrading" hub H removes ``recovery_pct`` of the *above-OSRM* delay on every
   leg dispatched FROM H (a faster, better-staffed facility closes part of the
   gap between actual and the OSRM ideal).
3. We re-sum each trip's time under the upgrade and recount late deliveries.

Outputs the headline numbers the strategy memo needs:
* current late-delivery rate and revenue-at-risk;
* per-hub revenue-at-risk (ranking);
* % reduction in late deliveries and revenue recovered if the top-K hubs are
  upgraded, plus a payback view against the assumed upgrade capex.

Run:  python -m src.decision.impact   (after audit)
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from src.utils import get_logger, load_config

log = get_logger("decision.impact")


def simulate_upgrade(legs: pd.DataFrame, upgrade_hubs: set[str],
                     recovery_pct: float, buffer: float) -> pd.DataFrame:
    """Return per-trip late flag before and after upgrading `upgrade_hubs`."""
    legs = legs.copy()
    above_osrm = (legs["actual_time"] - legs["osrm_time"]).clip(lower=0)
    # A hub upgrade cuts facility dwell, which delays BOTH arriving and
    # departing shipments -> any leg touching an upgraded hub benefits.
    touches_upgraded = (legs["source_center"].isin(upgrade_hubs)
                        | legs["destination_center"].isin(upgrade_hubs))
    legs["actual_after"] = legs["actual_time"] - np.where(
        touches_upgraded, recovery_pct * above_osrm, 0.0)

    trip = legs.groupby("trip_uuid").agg(
        actual_before=("actual_time", "sum"),
        actual_after=("actual_after", "sum"),
        promise=("osrm_time", lambda s: s.sum() * buffer),
    )
    trip["late_before"] = trip["actual_before"] > trip["promise"]
    trip["late_after"] = trip["actual_after"] > trip["promise"]
    return trip


def main() -> None:
    cfg = load_config()
    buffer = cfg["sla"]["buffer"]
    imp = cfg["impact"]
    penalty = cfg["cost_model"]["breach_penalty"]
    annual = 365.0 / imp["window_days"]

    legs = pd.read_parquet(cfg["paths"]["od_legs"])
    legs = legs[(legs.osrm_time > 0) & (legs.actual_time > 0)].copy()
    hubs = pd.read_parquet(f"{cfg['paths']['processed_dir']}/hub_metrics.parquet")

    # Baseline (no upgrade).
    base = simulate_upgrade(legs, set(), 0.0, buffer)
    n_trips = len(base)
    late_before = int(base["late_before"].sum())
    rev_at_risk_window = late_before * penalty
    log.info("Baseline: %d/%d trips late (%.1f%%); revenue-at-risk ~Rs %.2f cr/yr",
             late_before, n_trips, 100 * late_before / n_trips,
             rev_at_risk_window * annual / 1e7)

    # Per-hub revenue-at-risk (dispatch-attributed breached legs).
    legs["leg_late"] = legs["actual_time"] > legs["osrm_time"] * buffer
    hub_risk = legs.groupby("source_center")["leg_late"].sum().rename("breached_legs")
    hubs = hubs.merge(hub_risk, left_on="facility_id", right_index=True, how="left")
    hubs["breached_legs"] = hubs["breached_legs"].fillna(0)
    hubs["revenue_at_risk_annual"] = hubs["breached_legs"] * penalty * annual

    top = hubs.nlargest(imp["top_k_hubs"], "bottleneck_score")
    top_ids = set(top["facility_id"])

    # Upgrade scenario: top-K hubs.
    sim = simulate_upgrade(legs, top_ids, imp["recovery_pct"], buffer)
    late_after = int(sim["late_after"].sum())
    reduction_pct = 100 * (late_before - late_after) / late_before
    deliveries_saved = late_before - late_after
    revenue_recovered_annual = deliveries_saved * penalty * annual
    capex = imp["upgrade_capex_per_hub_inr"] * imp["top_k_hubs"]
    payback_years = capex / revenue_recovered_annual if revenue_recovered_annual else float("inf")

    results = {
        "n_trips": n_trips,
        "late_before": late_before,
        "late_rate_before_pct": 100 * late_before / n_trips,
        "revenue_at_risk_annual_inr": rev_at_risk_window * annual,
        "scenario": {
            "top_k": imp["top_k_hubs"],
            "recovery_pct": imp["recovery_pct"],
            "upgraded_hubs": list(top["name"]),
            "late_after": late_after,
            "late_rate_after_pct": 100 * late_after / n_trips,
            "late_reduction_pct": reduction_pct,
            "deliveries_saved_window": int(deliveries_saved),
            "revenue_recovered_annual_inr": revenue_recovered_annual,
            "capex_inr": capex,
            "payback_years": payback_years,
        },
        "assumptions": {
            "sla_buffer": buffer, "breach_penalty_inr": penalty,
            "annualisation_factor": annual, "window_days": imp["window_days"],
        },
    }
    with open(f"{cfg['paths']['processed_dir']}/impact.json", "w") as fh:
        json.dump(results, fh, indent=2)
    cols = ["rank", "facility_id", "name", "state", "betweenness",
            "breach_contribution_pct", "total_trips", "breached_legs",
            "revenue_at_risk_annual", "bottleneck_score"]
    hubs.sort_values("bottleneck_score", ascending=False)[cols].head(10).to_parquet(
        f"{cfg['paths']['processed_dir']}/top_hubs.parquet", index=False)

    log.info("Upgrade top-%d hubs (%.0f%% delay recovery): late deliveries %d -> %d "
             "(-%.1f%%); revenue recovered ~Rs %.2f cr/yr; payback %.2f yr",
             imp["top_k_hubs"], 100 * imp["recovery_pct"], late_before, late_after,
             reduction_pct, revenue_recovered_annual / 1e7, payback_years)


if __name__ == "__main__":
    main()
