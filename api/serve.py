"""Production ETA prediction REST API (FastAPI).

Serves the trained graph ETA model as a stateless HTTP service — the
industry-ready face of the project. Artifacts are loaded once at startup.

Endpoints:
* GET  /health              — liveness + whether the model is loaded
* GET  /facilities/search   — fuzzy facility lookup (?q=mumbai)
* GET  /hubs/top            — top bottleneck hubs (?k=5)
* POST /predict             — ETA for one corridor (returns hidden delay vs OSRM)

Run:  .venv/bin/uvicorn api.serve:app --reload
Docs: http://localhost:8000/docs
"""
from __future__ import annotations

from difflib import get_close_matches
from functools import lru_cache

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field

from src.utils import load_config

app = FastAPI(title="Delhivery ETA Prediction API", version="1.0",
              description="Graph-enhanced delivery-time predictions and network bottleneck lookup.")


@lru_cache(maxsize=1)
def artifacts():
    cfg = load_config()
    p = cfg["paths"]["processed_dir"]
    bundle = joblib.load(f"{p}/eta_graph_model.pkl")
    emb = pd.read_parquet(f"{p}/node_embeddings.parquet").set_index("facility_id")
    hubs = pd.read_parquet(f"{p}/hub_metrics.parquet").set_index("facility_id")
    name_to_id = {str(hubs.loc[i, "name"]).lower(): i for i in emb.index if i in hubs.index}
    return bundle, emb, hubs, name_to_id


class PredictRequest(BaseModel):
    source_center: str = Field(..., examples=["IND000000ACB"])
    destination_center: str = Field(..., examples=["IND562132AAA"])
    osrm_time: float = Field(..., gt=0, description="OSRM driving-time estimate (min)")
    osrm_distance: float = Field(..., gt=0, description="OSRM distance (km)")
    route_type: str = Field("FTL", pattern="^(FTL|Carting)$")
    start_hour: int = Field(9, ge=0, le=23)


class PredictResponse(BaseModel):
    predicted_eta_min: float
    osrm_time_min: float
    hidden_delay_min: float
    factor_vs_osrm: float
    route_type: str


@app.get("/health")
def health():
    try:
        bundle, emb, *_ = artifacts()
        return {"status": "ok", "model_loaded": True,
                "n_features": len(bundle["features"]), "n_facilities": len(emb)}
    except Exception as e:  # pragma: no cover
        return {"status": "degraded", "model_loaded": False, "error": str(e)}


@app.get("/facilities/search")
def search(q: str = Query(..., min_length=2), limit: int = 8):
    _, _, hubs, name_to_id = artifacts()
    names = list(name_to_id)
    hits = [n for n in names if q.lower() in n][:limit] or \
        get_close_matches(q.lower(), names, n=limit, cutoff=0.3)
    return [{"facility_id": name_to_id[n], "name": str(hubs.loc[name_to_id[n], "name"])}
            for n in hits]


@app.get("/hubs/top")
def top_hubs(k: int = Query(5, ge=1, le=50)):
    _, _, hubs, _ = artifacts()
    cols = ["name", "state", "betweenness", "breach_contribution_pct",
            "total_trips", "bottleneck_score"]
    top = hubs.sort_values("bottleneck_score", ascending=False)[cols].head(k)
    return top.reset_index().to_dict(orient="records")


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    bundle, emb, _, _ = artifacts()
    model, feats, emb_cols = bundle["model"], bundle["features"], bundle["emb_cols"]
    edim = list(emb.columns)
    row = {"osrm_time": req.osrm_time, "osrm_distance": req.osrm_distance,
           "start_hour": req.start_hour, "route_type": req.route_type}
    if req.source_center not in emb.index or req.destination_center not in emb.index:
        raise HTTPException(404, "Unknown facility id (try /facilities/search)")
    for c in edim:
        row[f"s_{c}"] = emb.loc[req.source_center, c]
        row[f"d_{c}"] = emb.loc[req.destination_center, c]
    X = pd.DataFrame([row])
    X["route_type"] = X["route_type"].astype("category")
    pred = float(np.expm1(model.predict(X[feats]))[0])
    pred = max(pred, 1.0)
    return PredictResponse(
        predicted_eta_min=round(pred, 1), osrm_time_min=req.osrm_time,
        hidden_delay_min=round(pred - req.osrm_time, 1),
        factor_vs_osrm=round(pred / req.osrm_time, 2), route_type=req.route_type)
