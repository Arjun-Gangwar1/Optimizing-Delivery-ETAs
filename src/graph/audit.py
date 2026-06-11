"""Phase 2 — bottleneck & corridor audit.

Answers the brief's question: which hubs are chokepoints, and which corridors
are chronically delayed?  We compute graph-structural metrics and combine them
with an operations metric (SLA-breach contribution) into a single ranked
bottleneck table the strategy memo draws from.

Metrics per facility (node):
* betweenness centrality (weighted by median travel time) — chokepoint-ness:
  how often a hub sits on the fastest path between other facilities;
* in / out degree (distinct corridors) and trip volume;
* clustering coefficient — how meshed a hub's neighbourhood is (low = a hub
  whose failure has no local detour);
* PageRank — flow-weighted importance.

Operations metric:
* SLA breach = actual_time > osrm_time * buffer  (buffer from config, 1.30).
* A hub's breach contribution = breached OUTBOUND legs dispatched from it,
  as a share of all network breaches (clean attribution that sums to 100%).

Composite bottleneck score = mean of min-max-normalised
[betweenness, breach_contribution, trip_volume]: structurally central AND
operationally painful AND high-volume.

Run:  python -m src.graph.audit   (after build_graph)
"""
from __future__ import annotations

import networkx as nx
import numpy as np
import pandas as pd

from src.utils import get_logger, load_config

log = get_logger("graph.audit")


def _minmax(s: pd.Series) -> pd.Series:
    rng = s.max() - s.min()
    return (s - s.min()) / rng if rng > 0 else s * 0.0


def node_metrics(G: nx.DiGraph) -> pd.DataFrame:
    """Compute structural centrality metrics for every facility."""
    log.info("Computing betweenness (weighted by travel time)...")
    btw = nx.betweenness_centrality(G, weight="weight", normalized=True)
    log.info("Computing closeness...")
    clo = nx.closeness_centrality(G, distance="weight")
    log.info("Computing PageRank...")
    pr = nx.pagerank(G, weight="n_trips")
    log.info("Computing eigenvector centrality...")
    try:                       # can fail to converge on directed/disconnected graphs
        eig = nx.eigenvector_centrality_numpy(G, weight="n_trips")
    except Exception as e:
        log.warning("eigenvector centrality failed (%s); defaulting to 0", e)
        eig = {n: 0.0 for n in G.nodes()}
    log.info("Computing clustering coefficient...")
    clust = nx.clustering(G.to_undirected())

    rows = []
    for n in G.nodes():
        d = G.nodes[n]
        rows.append(dict(
            facility_id=n, name=d.get("name"), state=d.get("state"),
            city=d.get("city"), ftype=d.get("ftype"),
            in_degree=G.in_degree(n), out_degree=G.out_degree(n),
            in_trips=sum(G[u][n]["n_trips"] for u in G.predecessors(n)),
            out_trips=sum(G[n][v]["n_trips"] for v in G.successors(n)),
            betweenness=btw[n], closeness=clo.get(n, 0.0),
            eigenvector=eig.get(n, 0.0), pagerank=pr[n],
            clustering=clust.get(n, 0.0),
        ))
    df = pd.DataFrame(rows)
    df["total_trips"] = df["in_trips"] + df["out_trips"]
    return df


def breach_contribution(legs: pd.DataFrame, buffer: float) -> pd.DataFrame:
    """Per-hub SLA-breach stats. Breaches attributed to the dispatching hub."""
    legs = legs.copy()
    legs["sla_promised"] = legs["osrm_time"] * buffer
    legs["sla_breach"] = legs["actual_time"] > legs["sla_promised"]
    total_breaches = int(legs["sla_breach"].sum())

    out = legs.groupby("source_center").agg(
        out_legs=("sla_breach", "size"),
        out_breaches=("sla_breach", "sum"),
    )
    inc = legs.groupby("destination_center").agg(
        in_legs=("sla_breach", "size"),
        in_breaches=("sla_breach", "sum"),
    )
    df = out.join(inc, how="outer").fillna(0)
    df["breach_contribution"] = df["out_breaches"]          # dispatch attribution
    df["breach_contribution_pct"] = 100 * df["out_breaches"] / max(total_breaches, 1)
    df["out_breach_rate"] = df["out_breaches"] / df["out_legs"].replace(0, np.nan)
    df = df.reset_index().rename(columns={"index": "facility_id"})
    log.info("Network SLA breaches (buffer=%.2f): %d of %d legs (%.1f%%)",
             buffer, total_breaches, len(legs), 100 * total_breaches / len(legs))
    return df, total_breaches


def rank_corridors(edges_strat: pd.DataFrame, legs: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Rank corridors by SLA-breach impact (volume-weighted excess severity).

    Because 94.7% of legs already exceed OSRM by >20%, a flat threshold is
    useless for ranking. We instead score each corridor by breached-leg COUNT
    (volume x breach-rate) and report median severity for context.
    """
    buffer = cfg["sla"]["buffer"]
    min_trips = cfg["audit"]["min_trips_per_corridor"]
    legs = legs.copy()
    legs["sla_breach"] = legs["actual_time"] > legs["osrm_time"] * buffer
    corr = legs.groupby(["source_center", "destination_center"]).agg(
        n_trips=("sla_breach", "size"),
        breached_legs=("sla_breach", "sum"),
        median_factor=("factor", "median"),
        median_excess_min=("actual_time", "median"),  # placeholder, fixed below
    ).reset_index()
    # Median absolute excess minutes over the SLA promise.
    legs["excess_min"] = (legs["actual_time"] - legs["osrm_time"] * buffer).clip(lower=0)
    exc = legs.groupby(["source_center", "destination_center"])["excess_min"].median()
    corr = corr.drop(columns=["median_excess_min"]).merge(
        exc.rename("median_excess_min"), on=["source_center", "destination_center"])
    corr["breach_rate"] = corr["breached_legs"] / corr["n_trips"]
    # SLA-breach impact score = breached legs (the count that hits SLAs).
    corr["sla_impact"] = corr["breached_legs"]
    corr = corr[corr["n_trips"] >= min_trips].sort_values("sla_impact", ascending=False)
    # attach names
    names = legs.groupby(["source_center", "destination_center"]).agg(
        source_name=("source_name", "first"),
        destination_name=("destination_name", "first")).reset_index()
    corr = corr.merge(names, on=["source_center", "destination_center"])
    log.info("Ranked %d corridors (>= %d trips)", len(corr), min_trips)
    return corr


def main() -> None:
    cfg = load_config()
    G = nx.read_graphml(cfg["paths"]["graph"])
    legs = pd.read_parquet(cfg["paths"]["od_legs"])
    buffer = cfg["sla"]["buffer"]

    nm = node_metrics(G)
    bc, total_breaches = breach_contribution(legs, buffer)
    hubs = nm.merge(bc[["facility_id", "out_breaches", "in_breaches",
                        "breach_contribution", "breach_contribution_pct",
                        "out_breach_rate"]],
                    on="facility_id", how="left").fillna(0)

    # Composite bottleneck score.
    hubs["score_betweenness"] = _minmax(hubs["betweenness"])
    hubs["score_breach"] = _minmax(hubs["breach_contribution"])
    hubs["score_volume"] = _minmax(hubs["total_trips"])
    hubs["bottleneck_score"] = hubs[["score_betweenness", "score_breach",
                                     "score_volume"]].mean(axis=1)
    hubs = hubs.sort_values("bottleneck_score", ascending=False).reset_index(drop=True)
    hubs["rank"] = hubs.index + 1

    corr = rank_corridors(pd.read_parquet(cfg["paths"]["edges"]), legs, cfg)

    hubs.to_parquet(f"{cfg['paths']['processed_dir']}/hub_metrics.parquet", index=False)
    corr.to_parquet(f"{cfg['paths']['processed_dir']}/corridor_ranking.parquet", index=False)
    log.info("Wrote hub_metrics.parquet and corridor_ranking.parquet")

    log.info("\n===== TOP 5 BOTTLENECK HUBS =====")
    for r in hubs.head(5).itertuples():
        log.info("#%d %-38s btw=%.3f breach_contrib=%.1f%% trips=%d",
                 r.rank, str(r.name)[:38], r.betweenness,
                 r.breach_contribution_pct, int(r.total_trips))


if __name__ == "__main__":
    main()
