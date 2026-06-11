"""Phase 6 — Streamlit network intelligence dashboard.

Four tabs over the precomputed artifacts:
  1. Network overview  — KPIs + bottleneck map.
  2. Bottleneck hubs    — ranked table, filterable by state.
  3. ETA predictor      — live prediction from the saved graph model.
  4. Route & corridors  — FTL/Carting matrix + corridor delay-risk explorer.

Run:  .venv/bin/streamlit run dashboard/app.py
"""
from __future__ import annotations

import json
import sys
from difflib import get_close_matches
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.utils import load_config  # noqa: E402

st.set_page_config(page_title="Delhivery Network Intelligence", layout="wide")
cfg = load_config()
P = cfg["paths"]


@st.cache_data
def load():
    pdir = P["processed_dir"]
    return {
        "hubs": pd.read_parquet(f"{pdir}/hub_metrics.parquet"),
        "corr": pd.read_parquet(f"{pdir}/corridor_ranking.parquet"),
        "rec": pd.read_parquet(f"{pdir}/route_recommendations.parquet"),
        "emb": pd.read_parquet(f"{pdir}/node_embeddings.parquet"),
        "impact": json.load(open(f"{pdir}/impact.json")),
        "metrics": json.load(open(f"{pdir}/model_metrics.json")),
    }


@st.cache_resource
def load_model():
    return joblib.load(f"{P['processed_dir']}/eta_graph_model.pkl")


d = load()
st.title("🚚 Delhivery — Graph-Based Network Intelligence")

t1, t2, t3, t4 = st.tabs(["Network overview", "Bottleneck hubs",
                          "ETA predictor", "Routing & corridors"])

# ---- Tab 1: overview --------------------------------------------------------
with t1:
    imp, mm = d["impact"], d["metrics"]
    c = st.columns(4)
    c[0].metric("Late-delivery rate", f"{imp['late_rate_before_pct']:.0f}%")
    c[1].metric("Revenue at risk / yr", f"₹{imp['revenue_at_risk_annual_inr']/1e7:.1f} cr")
    c[2].metric("Graph ETA within 15%", f"{mm['graph']['within_15']:.0f}%",
                f"+{mm['graph']['within_15']-mm['baseline']['within_15']:.0f} pts vs baseline")
    c[3].metric("Graph ETA MAE", f"{mm['graph']['mae']:.0f} min",
                f"-{mm['osrm']['mae']-mm['graph']['mae']:.0f} vs OSRM", delta_color="inverse")
    st.subheader("Live network map")
    geo = Path(P["figures_dir"]) / "geo_network_map.html"
    if geo.exists():
        components.html(geo.read_text(), height=520)
    st.caption("Circles = hubs (size = betweenness, red = bottleneck) · red arcs = chronically delayed corridors.")

    col = st.columns(2)
    with col[0]:
        st.subheader("Model benchmark")
        for f in ["model_comparison_full.png", "model_comparison.png"]:
            p = Path(P["figures_dir"]) / f
            if p.exists():
                st.image(str(p), use_column_width=True); break
    with col[1]:
        st.subheader("What drives the prediction (SHAP)")
        p = Path(P["figures_dir"]) / "shap_grouped_importance.png"
        if p.exists():
            st.image(str(p), use_column_width=True)
        try:
            sh = json.load(open(f"{P['processed_dir']}/shap_importance.json"))
            st.caption(f"Graph-structure features drive **{sh['graph_features_pct']:.0f}%** "
                       "of the model's output.")
        except FileNotFoundError:
            pass

# ---- Tab 2: hubs ------------------------------------------------------------
with t2:
    hubs = d["hubs"]
    states = ["All"] + sorted(hubs["state"].dropna().unique().tolist())
    sel = st.selectbox("Filter by state", states)
    view = hubs if sel == "All" else hubs[hubs["state"] == sel]
    cols = ["rank", "name", "state", "betweenness", "breach_contribution_pct",
            "total_trips", "bottleneck_score"]
    st.dataframe(view.sort_values("bottleneck_score", ascending=False)[cols].head(25),
                 use_container_width=True, hide_index=True)
    st.bar_chart(view.nlargest(12, "bottleneck_score").set_index("name")["bottleneck_score"])

# ---- Tab 3: ETA predictor ---------------------------------------------------
with t3:
    st.subheader("Predict delivery time for a corridor")
    bundle = load_model()
    model, feats, emb_cols = bundle["model"], bundle["features"], bundle["emb_cols"]
    emb = d["emb"].set_index("facility_id")
    hubs_n = d["hubs"].set_index("facility_id")
    # Friendly name -> facility_id, for fuzzy search (à la real ops tools).
    name_map = {f"{hubs_n.loc[i, 'name']}": i for i in emb.index if i in hubs_n.index}
    names = sorted(name_map)

    st.caption("Type a city/hub name to fuzzy-search facilities (e.g. 'mumbai', 'gurgaon').")
    q = st.text_input("Search facilities", "")
    if q:
        hits = [n for n in names if q.lower() in n.lower()][:8] or \
            get_close_matches(q, names, n=8, cutoff=0.3)
        st.write("Matches:", ", ".join(h.split(" (")[0] for h in hits) or "none")
        pool = hits or names
    else:
        pool = names
    a, b = st.columns(2)
    src = name_map[a.selectbox("Source facility", pool, index=0)]
    dst = name_map[b.selectbox("Destination facility", pool, index=min(1, len(pool) - 1))]
    osrm_time = a.number_input("OSRM time (min)", 1.0, 5000.0, 60.0)
    osrm_dist = b.number_input("OSRM distance (km)", 0.1, 5000.0, 50.0)
    hour = a.slider("Dispatch hour", 0, 23, 9)
    rtype = b.selectbox("Route type", ["FTL", "Carting"])

    if st.button("Predict ETA", type="primary"):
        import numpy as np
        row = {"osrm_time": osrm_time, "osrm_distance": osrm_dist,
               "start_hour": hour, "route_type": rtype}
        edim = [c for c in emb.columns]
        for i, c in enumerate(edim):
            row[f"s_{c}"] = emb.loc[src, c] if src in emb.index else 0.0
            row[f"d_{c}"] = emb.loc[dst, c] if dst in emb.index else 0.0
        X = pd.DataFrame([row])
        X["route_type"] = X["route_type"].astype("category")
        X = X[feats]
        pred = float(np.expm1(model.predict(X))[0])
        col = st.columns(3)
        col[0].metric("OSRM says", f"{osrm_time:.0f} min")
        col[1].metric("Graph model ETA", f"{pred:.0f} min")
        col[2].metric("Hidden delay vs OSRM", f"{pred-osrm_time:+.0f} min",
                      f"{pred/osrm_time:.1f}× OSRM")

# ---- Tab 4: routing & corridors --------------------------------------------
with t4:
    st.subheader("FTL vs Carting decision matrix")
    img = Path(P["figures_dir"]) / "route_decision_matrix.png"
    if img.exists():
        st.image(str(img), width=600)
    st.subheader("Corridor delay-risk explorer")
    corr = d["corr"].copy()
    mn = int(st.slider("Min trips on corridor", 5, 100, 20))
    view = corr[corr["n_trips"] >= mn].nlargest(30, "sla_impact")
    view = view.assign(corridor=view["source_name"].str.split(" \\(").str[0] + " → "
                       + view["destination_name"].str.split(" \\(").str[0])
    st.dataframe(view[["corridor", "n_trips", "median_factor", "breached_legs",
                       "median_excess_min"]],
                 use_container_width=True, hide_index=True)
