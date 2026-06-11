"""Phase 3c (extra) — SHAP explainability for the graph ETA model.

Judges want to know *why* the model predicts, not just that it is accurate.
We run SHAP (TreeExplainer) on the graph-enhanced LightGBM and produce:

* shap_summary.png            — beeswarm of the most influential features;
* shap_grouped_importance.png — mean |SHAP| grouped into OSRM features vs the
  source/destination graph embeddings, which directly quantifies *how much of
  the prediction the graph structure drives* (the measured graph advantage,
  explained at the feature level);
* shap_importance.json        — the grouped contribution shares.

Run:  python -m src.models.explain   (after train_eta)
"""
from __future__ import annotations

import json

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import shap

from src.models.train_eta import load_design, temporal_split
from src.utils import get_logger, load_config, set_seed

log = get_logger("models.explain")


def group_of(feat: str) -> str:
    if feat.startswith("s_emb_"):
        return "Source hub embedding (graph)"
    if feat.startswith("d_emb_"):
        return "Destination hub embedding (graph)"
    return {"osrm_time": "OSRM time", "osrm_distance": "OSRM distance",
            "route_type": "Route type", "start_hour": "Dispatch hour"}.get(feat, feat)


def main() -> None:
    cfg = load_config()
    set_seed(cfg["seed"])
    bundle = joblib.load(f"{cfg['paths']['processed_dir']}/eta_graph_model.pkl")
    model, feats = bundle["model"], bundle["features"]

    df, _ = load_design(cfg)
    _, test = temporal_split(df, cfg["model"]["test_size"])
    X = test[feats].sample(min(2000, len(test)), random_state=cfg["seed"])

    log.info("Computing SHAP values on %d test rows...", len(X))
    explainer = shap.TreeExplainer(model)
    sv = explainer.shap_values(X)

    # --- grouped importance (the headline interpretability number) ---
    mean_abs = np.abs(sv).mean(axis=0)
    imp = {}
    for f, v in zip(feats, mean_abs):
        imp[group_of(f)] = imp.get(group_of(f), 0.0) + float(v)
    total = sum(imp.values())
    shares = {k: 100 * v / total for k, v in sorted(imp.items(), key=lambda x: -x[1])}
    graph_share = shares.get("Source hub embedding (graph)", 0) + \
        shares.get("Destination hub embedding (graph)", 0)
    with open(f"{cfg['paths']['processed_dir']}/shap_importance.json", "w") as fh:
        json.dump({"grouped_pct": shares, "graph_features_pct": graph_share}, fh, indent=2)
    log.info("Graph embeddings drive %.0f%% of model output (SHAP); OSRM time %.0f%%",
             graph_share, shares.get("OSRM time", 0))

    # grouped bar
    fig, ax = plt.subplots(figsize=(8, 4.5))
    g = list(shares.items())[::-1]
    ax.barh([k for k, _ in g], [v for _, v in g],
            color=["#08519c" if "graph" in k.lower() else "#bdbdbd" for k, _ in g])
    ax.set_xlabel("Share of model output (mean |SHAP|, %)")
    ax.set_title("What drives the ETA prediction?\n(blue = graph-structure features)",
                 fontweight="bold")
    for i, (_, v) in enumerate(g):
        ax.text(v + 0.3, i, f"{v:.0f}%", va="center", fontsize=8)
    fig.tight_layout()
    fig.savefig(f"{cfg['paths']['figures_dir']}/shap_grouped_importance.png", bbox_inches="tight")
    plt.close(fig)

    # beeswarm of top individual features
    plt.figure()
    shap.summary_plot(sv, X, max_display=15, show=False)
    plt.title("SHAP — top individual features", fontweight="bold")
    plt.tight_layout()
    plt.savefig(f"{cfg['paths']['figures_dir']}/shap_summary.png", bbox_inches="tight")
    plt.close()
    log.info("Wrote shap_summary.png, shap_grouped_importance.png, shap_importance.json")


if __name__ == "__main__":
    main()
