"""Integration tests for the FastAPI prediction service.

Skip when model artifacts are absent so the default suite stays fast.
"""
from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from src.utils import load_config

PDIR = Path(load_config()["paths"]["processed_dir"])
needs = pytest.mark.skipif(not (PDIR / "eta_graph_model.pkl").exists(),
                           reason="model artifacts not built (run `make all`)")


@pytest.fixture(scope="module")
def client():
    from api.serve import app
    return TestClient(app)


@needs
def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["model_loaded"] is True


@needs
def test_top_hubs(client):
    r = client.get("/hubs/top?k=5")
    assert r.status_code == 200 and len(r.json()) == 5
    assert "name" in r.json()[0]


@needs
def test_search_and_predict(client):
    hits = client.get("/facilities/search?q=gurgaon").json()
    assert hits, "fuzzy search should find Gurgaon"
    src = hits[0]["facility_id"]
    dst = client.get("/hubs/top?k=2").json()[1]["facility_id"]
    r = client.post("/predict", json={
        "source_center": src, "destination_center": dst,
        "osrm_time": 60, "osrm_distance": 50, "route_type": "FTL", "start_hour": 9})
    assert r.status_code == 200
    body = r.json()
    assert body["predicted_eta_min"] > 0
    assert body["factor_vs_osrm"] == pytest.approx(body["predicted_eta_min"] / 60, rel=1e-2)


@needs
def test_predict_unknown_facility_404(client):
    r = client.post("/predict", json={
        "source_center": "NOPE", "destination_center": "NOPE2",
        "osrm_time": 60, "osrm_distance": 50, "route_type": "FTL", "start_hour": 9})
    assert r.status_code == 404
