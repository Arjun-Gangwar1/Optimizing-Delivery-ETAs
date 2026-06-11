"""Phase 3b — benchmark baseline vs graph-enhanced ETA models.

Experiment
----------
* Unit: OD leg. Target: actual_time (minutes), modelled in log1p space.
* Split: TEMPORAL (train on the earliest 80% of trips by creation time, test on
  the latest 20%) — mimics deployment and prevents a trip's information leaking
  forward in time.
* Models (both LightGBM, identical params):
    - BASELINE  : OSRM + structural/temporal features only.
    - GRAPH     : baseline features + source & destination node2vec embeddings.
* Reference: raw OSRM (predict osrm_time) — shows the gap we are closing.

Metrics: MAE, RMSE, and the business metric "% of trips within 15% of actual".
The graph advantage is MEASURED: we bootstrap the test set (1,000 resamples)
to put a 95% CI on the baseline→graph improvement.

Every feature list is routed through assert_no_leakage before fitting.

Run:  python -m src.models.train_eta   (after node2vec_embed)
"""
from __future__ import annotations

import json

import joblib
import lightgbm as lgb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.models.features import assert_no_leakage
from src.utils import get_logger, load_config, set_seed

log = get_logger("models.train_eta")

NUMERIC = ["osrm_time", "osrm_distance", "start_hour"]
CATEGORICAL = ["route_type"]
TARGET = "actual_time"


def load_design(cfg: dict) -> pd.DataFrame:
    legs = pd.read_parquet(cfg["paths"]["od_legs"]).copy()
    legs = legs[(legs["osrm_time"] > 0) & (legs["actual_time"] > 0)]
    legs["route_type"] = legs["route_type"].astype("category")
    emb = pd.read_parquet(f"{cfg['paths']['processed_dir']}/node_embeddings.parquet")
    edim = [c for c in emb.columns if c.startswith("emb_")]
    # source-side and destination-side embeddings
    src = emb.add_prefix("s_").rename(columns={"s_facility_id": "source_center"})
    dst = emb.add_prefix("d_").rename(columns={"d_facility_id": "destination_center"})
    legs = legs.merge(src, on="source_center", how="left")
    legs = legs.merge(dst, on="destination_center", how="left")
    emb_cols = [f"s_{c}" for c in edim] + [f"d_{c}" for c in edim]
    legs[emb_cols] = legs[emb_cols].fillna(0.0)
    return legs, emb_cols


def temporal_split(df: pd.DataFrame, test_size: float):
    cut = df["trip_creation_time"].quantile(1 - test_size)
    train = df[df["trip_creation_time"] <= cut]
    test = df[df["trip_creation_time"] > cut]
    log.info("Temporal split at %s -> train=%d test=%d", cut, len(train), len(test))
    return train, test


def fit_lgbm(train, test, features, seed):
    assert_no_leakage(features)            # hard guard before every fit
    params = dict(objective="regression_l1", n_estimators=600, learning_rate=0.05,
                  num_leaves=64, subsample=0.8, colsample_bytree=0.8,
                  min_child_samples=40, random_state=seed, n_jobs=-1, verbose=-1)
    model = lgb.LGBMRegressor(**params)
    cats = [c for c in CATEGORICAL if c in features]
    model.fit(train[features], np.log1p(train[TARGET]),
              categorical_feature=cats if cats else "auto")
    pred = np.expm1(model.predict(test[features]))
    return model, np.clip(pred, 1, None)


def metrics(y_true, y_pred):
    err = y_pred - y_true
    return dict(
        mae=float(np.mean(np.abs(err))),
        rmse=float(np.sqrt(np.mean(err ** 2))),
        within_15=float(np.mean(np.abs(err) / y_true <= 0.15) * 100),
    )


def bootstrap_delta(y, base, graph, n=1000, seed=42):
    """95% CI on graph-vs-baseline improvement (MAE drop, within-15 gain)."""
    rng = np.random.default_rng(seed)
    idx = np.arange(len(y))
    d_mae, d_w15 = [], []
    for _ in range(n):
        s = rng.choice(idx, len(idx), replace=True)
        yt = y[s]
        mb, mg = metrics(yt, base[s]), metrics(yt, graph[s])
        d_mae.append(mb["mae"] - mg["mae"])        # positive = graph better
        d_w15.append(mg["within_15"] - mb["within_15"])
    ci = lambda a: (float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5)))
    return dict(mae_drop_ci=ci(d_mae), within15_gain_ci=ci(d_w15),
                mae_drop_mean=float(np.mean(d_mae)),
                within15_gain_mean=float(np.mean(d_w15)))


def plot_comparison(results, fig_dir):
    labels = ["Raw OSRM", "Baseline\n(LightGBM)", "Graph-enhanced\n(+ node2vec)"]
    maes = [results["osrm"]["mae"], results["baseline"]["mae"], results["graph"]["mae"]]
    w15 = [results["osrm"]["within_15"], results["baseline"]["within_15"],
           results["graph"]["within_15"]]
    fig, ax = plt.subplots(1, 2, figsize=(12, 5))
    c = ["#bdbdbd", "#6baed6", "#08519c"]
    ax[0].bar(labels, maes, color=c)
    ax[0].set_title("MAE (minutes) — lower is better", fontweight="bold")
    for i, v in enumerate(maes):
        ax[0].text(i, v, f"{v:.1f}", ha="center", va="bottom", fontweight="bold")
    ax[1].bar(labels, w15, color=c)
    ax[1].set_title("% of trips within 15% of actual — higher is better", fontweight="bold")
    for i, v in enumerate(w15):
        ax[1].text(i, v, f"{v:.1f}%", ha="center", va="bottom", fontweight="bold")
    fig.suptitle("ETA model benchmark (temporal hold-out)", fontweight="bold")
    fig.tight_layout()
    fig.savefig(f"{fig_dir}/model_comparison.png", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    cfg = load_config()
    set_seed(cfg["seed"])
    df, emb_cols = load_design(cfg)
    train, test = temporal_split(df, cfg["model"]["test_size"])

    base_feats = NUMERIC + CATEGORICAL
    graph_feats = base_feats + emb_cols

    _, pred_base = fit_lgbm(train, test, base_feats, cfg["seed"])
    gmodel, pred_graph = fit_lgbm(train, test, graph_feats, cfg["seed"])
    y = test[TARGET].to_numpy()

    results = {
        "osrm": metrics(y, test["osrm_time"].to_numpy()),
        "baseline": metrics(y, pred_base),
        "graph": metrics(y, pred_graph),
        "n_test": int(len(test)),
        "bootstrap": bootstrap_delta(y, pred_base, pred_graph, seed=cfg["seed"]),
    }
    out = f"{cfg['paths']['processed_dir']}/model_metrics.json"
    with open(out, "w") as fh:
        json.dump(results, fh, indent=2)
    plot_comparison(results, cfg["paths"]["figures_dir"])

    # Persist the graph model + feature list so the dashboard can predict live.
    joblib.dump({"model": gmodel, "features": graph_feats,
                 "emb_cols": emb_cols},
                f"{cfg['paths']['processed_dir']}/eta_graph_model.pkl")

    b, g, bs = results["baseline"], results["graph"], results["bootstrap"]
    log.info("\n================ ETA BENCHMARK ================")
    log.info("Raw OSRM     : MAE %.1f  within15 %.1f%%", results["osrm"]["mae"], results["osrm"]["within_15"])
    log.info("Baseline GBM : MAE %.1f  within15 %.1f%%", b["mae"], b["within_15"])
    log.info("Graph GBM    : MAE %.1f  within15 %.1f%%", g["mae"], g["within_15"])
    log.info("Graph advantage: MAE -%.2f min (95%% CI %.2f..%.2f), "
             "within15 +%.2f pts (95%% CI %.2f..%.2f)",
             bs["mae_drop_mean"], *bs["mae_drop_ci"],
             bs["within15_gain_mean"], *bs["within15_gain_ci"])
    log.info("Wrote %s and model_comparison.png", out)


if __name__ == "__main__":
    main()
