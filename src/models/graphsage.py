"""Phase 3d (extra) — GraphSAGE deep-GNN ETA model.

The brief names "GraphSAGE/node2vec". We already ship a measured node2vec +
LightGBM model; this adds a genuine, *working* GraphSAGE benchmark (unlike the
external projects that only claim one) on the SAME temporal split, so the
comparison is apples-to-apples.

Design (pure PyTorch, CPU, no torch-geometric):
* Node input features = structural metrics (degree, volume, centrality).
* 2 mean-aggregator SAGE layers: h' = relu(W · [h_v ‖ mean_{u∈N(v)} h_u]).
* Per OD leg, concat the source & destination node embeddings with the OSRM /
  temporal edge features → MLP head → predict log1p(actual_time).
* Trained end-to-end (L1 loss) on the training legs only.

Run:  python -m src.models.graphsage   (after train_eta + audit)
"""
from __future__ import annotations

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from src.models.train_eta import TARGET, load_design, metrics, temporal_split
from src.utils import get_logger, load_config, set_seed

log = get_logger("models.graphsage")

NODE_FEATS = ["in_degree", "out_degree", "in_trips", "out_trips",
              "betweenness", "closeness", "pagerank", "clustering"]


def build_adjacency(G, idx):
    """Row-normalised neighbour-mean matrix (undirected, no self loop)."""
    n = len(idx)
    A = np.zeros((n, n), dtype=np.float32)
    for u, v in G.edges():
        if u in idx and v in idx:
            A[idx[u], idx[v]] = 1.0
            A[idx[v], idx[u]] = 1.0
    deg = A.sum(1, keepdims=True)
    deg[deg == 0] = 1.0
    return torch.tensor(A / deg)


class SAGE(nn.Module):
    def __init__(self, in_dim, hid, emb, edge_dim):
        super().__init__()
        self.l1 = nn.Linear(2 * in_dim, hid)
        self.l2 = nn.Linear(2 * hid, emb)
        self.head = nn.Sequential(
            nn.Linear(2 * emb + edge_dim, 64), nn.ReLU(), nn.Dropout(0.1),
            nn.Linear(64, 1))

    def encode(self, X, A):
        h = torch.relu(self.l1(torch.cat([X, A @ X], 1)))
        h = torch.relu(self.l2(torch.cat([h, A @ h], 1)))
        return h

    def forward(self, X, A, si, di, edge):
        h = self.encode(X, A)
        return self.head(torch.cat([h[si], h[di], edge], 1)).squeeze(1)


def main() -> None:
    cfg = load_config()
    set_seed(cfg["seed"])
    torch.manual_seed(cfg["seed"])

    G = nx.read_graphml(cfg["paths"]["graph"])
    hubs = pd.read_parquet(f"{cfg['paths']['processed_dir']}/hub_metrics.parquet")
    # Node input features = structural metrics + pretrained node2vec embeddings
    # (using node2vec as GNN input features is a standard, strong design).
    emb = pd.read_parquet(f"{cfg['paths']['processed_dir']}/node_embeddings.parquet")
    hubs = hubs.merge(emb, on="facility_id", how="left").fillna(0.0)
    emb_cols = [c for c in emb.columns if c.startswith("emb_")]
    idx = {f: i for i, f in enumerate(hubs["facility_id"])}
    Xn = hubs[NODE_FEATS + emb_cols].to_numpy(dtype=np.float32)
    Xn = (Xn - Xn.mean(0)) / (Xn.std(0) + 1e-6)
    Xn = torch.tensor(Xn)
    A = build_adjacency(G, idx)

    df, _ = load_design(cfg)
    df = df[df["source_center"].isin(idx) & df["destination_center"].isin(idx)]
    train, test = temporal_split(df, cfg["model"]["test_size"])

    def pack(d):
        si = torch.tensor([idx[c] for c in d["source_center"]])
        di = torch.tensor([idx[c] for c in d["destination_center"]])
        rt = (d["route_type"].astype(str) == "FTL").to_numpy(dtype=np.float32)
        edge = np.stack([np.log1p(d["osrm_time"]), np.log1p(d["osrm_distance"]),
                         d["start_hour"].fillna(12) / 23.0, rt], 1).astype(np.float32)
        y = torch.tensor(np.log1p(d[TARGET].to_numpy(dtype=np.float32)))
        return si, di, torch.tensor(edge), y

    tr_si, tr_di, tr_e, tr_y = pack(train)
    te_si, te_di, te_e, te_y = pack(test)

    model = SAGE(Xn.shape[1], 64, 32, tr_e.shape[1])
    opt = torch.optim.Adam(model.parameters(), lr=5e-3, weight_decay=1e-5)
    lossf = nn.L1Loss()
    log.info("Training GraphSAGE (%d train legs, %d nodes)...", len(tr_y), len(idx))
    for ep in range(200):
        model.train(); opt.zero_grad()
        pred = model(Xn, A, tr_si, tr_di, tr_e)
        loss = lossf(pred, tr_y)
        loss.backward(); opt.step()
        if (ep + 1) % 50 == 0:
            log.info("  epoch %d  train L1(log) %.4f", ep + 1, loss.item())

    model.eval()
    with torch.no_grad():
        pred = np.expm1(model(Xn, A, te_si, te_di, te_e).numpy())
    pred = np.clip(pred, 1, None)
    m = metrics(test[TARGET].to_numpy(), pred)

    # combine with the existing benchmark
    with open(f"{cfg['paths']['processed_dir']}/model_metrics.json") as fh:
        mm = json.load(fh)
    mm["graphsage"] = m
    with open(f"{cfg['paths']['processed_dir']}/model_metrics.json", "w") as fh:
        json.dump(mm, fh, indent=2)
    log.info("GraphSAGE: MAE %.1f  within15 %.1f%%  (node2vec graph: MAE %.1f  within15 %.1f%%)",
             m["mae"], m["within_15"], mm["graph"]["mae"], mm["graph"]["within_15"])

    # 4-way comparison figure
    labels = ["Raw OSRM", "Baseline", "node2vec\n+ LightGBM", "GraphSAGE\n(GNN)"]
    keys = ["osrm", "baseline", "graph", "graphsage"]
    c = ["#bdbdbd", "#9ecae1", "#3182bd", "#08306b"]
    fig, ax = plt.subplots(1, 2, figsize=(13, 5))
    for j, (metric, title) in enumerate([("mae", "MAE (min) — lower better"),
                                         ("within_15", "% within 15% — higher better")]):
        vals = [mm[k][metric] for k in keys]
        ax[j].bar(labels, vals, color=c)
        ax[j].set_title(title, fontweight="bold")
        for i, v in enumerate(vals):
            ax[j].text(i, v, f"{v:.1f}", ha="center", va="bottom", fontweight="bold")
    fig.suptitle("ETA benchmark — baseline vs node2vec vs GraphSAGE (temporal hold-out)",
                 fontweight="bold")
    fig.tight_layout()
    fig.savefig(f"{cfg['paths']['figures_dir']}/model_comparison_full.png", bbox_inches="tight")
    plt.close(fig)
    log.info("Wrote model_comparison_full.png and updated model_metrics.json")


if __name__ == "__main__":
    main()
