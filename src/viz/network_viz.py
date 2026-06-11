"""Phase 2 — network & bottleneck visualizations for the memo.

Produces (into reports/figures/):
* bottleneck_map.png        — top-hub subgraph, node size=betweenness,
                              colour=SLA-breach contribution, top hubs labelled;
* network_overview.png      — full giant component (hairball) with the top
                              bottlenecks highlighted, to convey scale;
* top_bottleneck_hubs.png   — ranked bar chart of the worst hubs;
* top_chronic_corridors.png — ranked bar chart of the worst corridors;
* network_interactive.html  — pyvis interactive top-hub network.

Run:  python -m src.viz.network_viz   (after audit)
"""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd

from src.utils import get_logger, load_config

log = get_logger("viz.network")
plt.rcParams.update({"figure.dpi": 130, "font.size": 9})


def short(name: str) -> str:
    """'Gurgaon_Bilaspur_HB (Haryana)' -> 'Gurgaon_Bilaspur'."""
    return str(name).split(" (")[0]


def bottleneck_map(G, hubs, fig_dir, top_n=40):
    """Spring layout of the top-volume hubs; visually encodes the bottlenecks."""
    top_ids = hubs.nlargest(top_n, "total_trips")["facility_id"].tolist()
    H = G.subgraph(top_ids).copy()
    hmap = hubs.set_index("facility_id")
    pos = nx.spring_layout(H, seed=42, k=0.9)

    sizes = [80 + 4000 * hmap.loc[n, "betweenness"] for n in H.nodes()]
    colors = [hmap.loc[n, "breach_contribution_pct"] for n in H.nodes()]
    fig, ax = plt.subplots(figsize=(13, 9))
    nx.draw_networkx_edges(H, pos, alpha=0.12, arrows=False, ax=ax)
    nodes = nx.draw_networkx_nodes(H, pos, node_size=sizes, node_color=colors,
                                   cmap="YlOrRd", edgecolors="grey",
                                   linewidths=0.4, ax=ax)
    # Label the 12 biggest bottlenecks.
    lbl = hubs.nlargest(12, "bottleneck_score").set_index("facility_id")
    labels = {n: short(hmap.loc[n, "name"]) for n in H.nodes() if n in lbl.index}
    nx.draw_networkx_labels(H, pos, labels, font_size=8, font_weight="bold", ax=ax)
    cbar = fig.colorbar(nodes, ax=ax, shrink=0.7)
    cbar.set_label("Share of network SLA breaches (%)")
    ax.set_title("Delhivery network — top hubs\n(node size = betweenness centrality, "
                 "colour = SLA-breach contribution)", fontweight="bold")
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(f"{fig_dir}/bottleneck_map.png", bbox_inches="tight")
    plt.close(fig)


def network_overview(G, hubs, fig_dir):
    """Full giant component to convey scale; top-10 bottlenecks highlighted."""
    giant_nodes = max(nx.weakly_connected_components(G), key=len)
    H = G.subgraph(giant_nodes).copy()
    pos = nx.spring_layout(H, seed=42, k=0.25, iterations=40)
    top10 = set(hubs.nlargest(10, "bottleneck_score")["facility_id"])
    hmap = hubs.set_index("facility_id")

    fig, ax = plt.subplots(figsize=(12, 12))
    nx.draw_networkx_edges(H, pos, alpha=0.04, arrows=False, ax=ax)
    base = [n for n in H.nodes() if n not in top10]
    nx.draw_networkx_nodes(H, pos, nodelist=base, node_size=4,
                           node_color="#9ecae1", alpha=0.6, ax=ax)
    nx.draw_networkx_nodes(H, pos, nodelist=list(top10),
                           node_size=[120 + 2000 * hmap.loc[n, "betweenness"] for n in top10],
                           node_color="#d7301f", edgecolors="black", linewidths=0.6, ax=ax)
    nx.draw_networkx_labels(H, pos, {n: short(hmap.loc[n, "name"]) for n in top10},
                            font_size=8, font_weight="bold", ax=ax)
    ax.set_title(f"Delhivery logistics network — {H.number_of_nodes()} facilities, "
                 f"{H.number_of_edges()} corridors\n(red = top-10 bottleneck hubs)",
                 fontweight="bold")
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(f"{fig_dir}/network_overview.png", bbox_inches="tight")
    plt.close(fig)


def bar_top_hubs(hubs, fig_dir, n=15):
    d = hubs.nlargest(n, "bottleneck_score").iloc[::-1]
    fig, ax = plt.subplots(figsize=(10, 7))
    bars = ax.barh(d["name"].map(short), d["breach_contribution_pct"],
                   color=plt.cm.YlOrRd(0.3 + 0.6 * d["bottleneck_score"]))
    ax.set_xlabel("Share of all network SLA breaches (%)")
    ax.set_title(f"Top {n} bottleneck hubs (ranked by composite score)", fontweight="bold")
    for b, t in zip(bars, d["total_trips"]):
        ax.text(b.get_width() + 0.05, b.get_y() + b.get_height() / 2,
                f"{int(t)} trips", va="center", fontsize=7, color="#555")
    fig.tight_layout()
    fig.savefig(f"{fig_dir}/top_bottleneck_hubs.png", bbox_inches="tight")
    plt.close(fig)


def bar_top_corridors(corr, fig_dir, n=15):
    d = corr.nlargest(n, "sla_impact").iloc[::-1]
    label = (d["source_name"].map(short) + "  →  " + d["destination_name"].map(short))
    fig, ax = plt.subplots(figsize=(11, 7))
    ax.barh(label, d["breached_legs"], color="#3182bd")
    ax.set_xlabel("SLA-breached trips on this corridor")
    ax.set_title(f"Top {n} chronically delayed corridors", fontweight="bold")
    for i, (_, row) in enumerate(d.iterrows()):
        ax.text(row["breached_legs"] + 0.5, i,
                f"med factor {row['median_factor']:.1f}×", va="center",
                fontsize=7, color="#555")
    fig.tight_layout()
    fig.savefig(f"{fig_dir}/top_chronic_corridors.png", bbox_inches="tight")
    plt.close(fig)


def interactive_html(G, hubs, fig_dir, top_n=60):
    try:
        from pyvis.network import Network
    except Exception as e:  # pragma: no cover
        log.warning("pyvis unavailable (%s); skipping interactive html", e)
        return
    top_ids = hubs.nlargest(top_n, "total_trips")["facility_id"].tolist()
    H = G.subgraph(top_ids)
    hmap = hubs.set_index("facility_id")
    net = Network(height="750px", width="100%", directed=True, bgcolor="#ffffff")
    for n in H.nodes():
        r = hmap.loc[n]
        net.add_node(n, label=short(r["name"]),
                     value=float(r["total_trips"]),
                     title=(f"{r['name']}<br>betweenness {r['betweenness']:.3f}"
                            f"<br>SLA-breach share {r['breach_contribution_pct']:.1f}%"),
                     color="#d7301f" if r["bottleneck_score"] > 0.3 else "#3182bd")
    for u, v, d in H.edges(data=True):
        net.add_edge(u, v, value=float(d["n_trips"]),
                     title=f"{d['n_trips']} trips, {d['median_factor']:.1f}× OSRM")
    net.save_graph(f"{fig_dir}/network_interactive.html")


def main() -> None:
    cfg = load_config()
    fig_dir = cfg["paths"]["figures_dir"]
    G = nx.read_graphml(cfg["paths"]["graph"])
    hubs = pd.read_parquet(f"{cfg['paths']['processed_dir']}/hub_metrics.parquet")
    corr = pd.read_parquet(f"{cfg['paths']['processed_dir']}/corridor_ranking.parquet")

    log.info("Rendering bottleneck map..."); bottleneck_map(G, hubs, fig_dir)
    log.info("Rendering network overview..."); network_overview(G, hubs, fig_dir)
    log.info("Rendering hub bar chart..."); bar_top_hubs(hubs, fig_dir)
    log.info("Rendering corridor bar chart..."); bar_top_corridors(corr, fig_dir)
    log.info("Rendering interactive html..."); interactive_html(G, hubs, fig_dir)
    log.info("Saved figures to %s", fig_dir)


if __name__ == "__main__":
    main()
