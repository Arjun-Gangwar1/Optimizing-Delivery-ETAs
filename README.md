# Optimizing Delivery ETAs with Graph-Based Network Intelligence

A graph-based intelligence system for Delhivery's logistics network: model the
network as a directed graph of facilities (nodes) and corridors (edges), produce
ETA predictions that beat the OSRM baseline, surface bottleneck hubs, and turn
the findings into an operations strategy memo.

> Dataset: 144,867 segment-scan rows → **14,817 trips**, **26,368 OD legs**,
> **1,657 facilities**, **2,783 corridors**, over Sep 12 – Oct 3 2018.
> OSRM underestimates delivery time badly: the median actual/OSRM ratio is
> **~2.0** and **94.7%** of legs exceed OSRM by >20%. The gap is the whole point.

## Quickstart (reproducible)

```bash
make setup       # create .venv and install pinned deps
make all         # run the ENTIRE pipeline end to end + tests
make dashboard   # launch the Streamlit network dashboard
```

Or run a phase at a time: `make phase1 phase2 phase3 phase45 extras`.
The final consulting deliverable lands at [reports/strategy_memo.pdf](reports/strategy_memo.pdf)
(markdown source: [reports/strategy_memo.md](reports/strategy_memo.md)). A narrated
[EDA notebook](notebooks/01_eda.ipynb) and an interactive geographic map
(`reports/figures/geo_network_map.html`) are also included.

All paths, seeds and **stated assumptions** (SLA buffer, cost model) live in
[config/config.yaml](config/config.yaml) — the single source of truth.

## Repository layout

```
config/config.yaml      # paths, seed, thresholds, SLA + cost assumptions
data/raw/               # delivery_data.csv (input; git-ignored)
data/interim/           # trips.parquet, od_legs.parquet
data/processed/         # nodes.parquet, edges.parquet, network.graphml
src/pipeline/           # Phase 1a: clean + reconstruct trips/OD legs
src/graph/              # Phase 1b: build directed corridor graph
src/models/             # Phase 3: features (leakage guard), baseline, node2vec
src/decision/           # Phase 4: FTL vs Carting framework
src/viz/                # network + delay-corridor visualizations
tests/                  # pytest: aggregation invariants + leakage guard + API
reports/strategy_memo.* # Phase 5: the consulting deliverable
reports/model_card.md   # responsible-AI model documentation
reports/competitive_analysis.md  # teardown vs 3 external projects
dashboard/app.py        # Phase 6: Streamlit live risk dashboard
api/serve.py            # FastAPI prediction service (REST)
Dockerfile              # lean container image for the API
.github/workflows/ci.yml# CI: test suite on every push
```

## Key design decisions

| Decision | Choice | Why |
|---|---|---|
| Aggregation | cumulative cols → **last** scan; `segment_*` → **sum** | matches the dataset's per-scan accumulation semantics |
| Modelling unit | **OD leg** (= one corridor) | maps 1:1 to graph edges; trip-level rollup kept for the "% of trips" metric |
| Edge weight | **median** actual/OSRM factor, stratified by route_type × time-of-day | factor is heavily right-skewed (p99 ≈ 7); median is robust |
| SLA definition | promised = `osrm_time × 1.30`; breach if actual > promised | no SLA column exists — transparent, defensible to ops |
| Cost model | stated FTL/Carting cost assumptions in config | no cost column exists; planning assumptions, tunable |
| **Leakage guard** | `actual_time`, `factor`, `segment_*`, etc. **banned as features** | these are target-derived; using them is cheating. Enforced in tests |

## Results (headline)

| ETA method | MAE (min) | Within 15% of actual |
|---|---|---|
| Raw OSRM | 105.6 | 4.5% |
| LightGBM baseline (no graph) | 40.9 | 44.3% |
| GraphSAGE GNN | 45.3 | 45.3% |
| **node2vec + LightGBM (production)** | **31.5** | **56.6%** |

**Graph advantage:** −9.4 min MAE (95% CI 8.2–10.7) and +12.3 pts within-15%
(95% CI 10.8–13.7) — both CIs exclude zero, so the advantage is *measured*, not
claimed. **SHAP** shows graph-structure features drive **~35%** of model output.
We benchmark a real **GraphSAGE GNN** too; it captures graph signal but doesn't
beat the tuned GBM (gradient boosting dominates tabular logistics data at this
scale) — an honest, measured comparison. Upgrading the top-3 bottleneck hubs is
simulated to cut late deliveries **~13%** and recover **~₹2.6 cr/yr** (payback ~5.8 yr).

> **Benchmarked against the field.** [reports/competitive_analysis.md](reports/competitive_analysis.md)
> tears down three other teams' submissions and documents the gaps we closed
> (SHAP, GraphSAGE, full centrality suite, fuzzy facility search, live map) while
> keeping what none of them have: reproducibility, a leakage guard, and measured
> (not claimed) results.

## Build roadmap — all phases complete

- [x] **Phase 1 — Pipeline & graph construction**: trips/OD legs, 1,657-node
      directed corridor graph with route_type × time-of-day stratified weights.
- [x] **Phase 2 — Bottleneck & corridor audit**: betweenness, in/out-degree,
      clustering, PageRank; composite SLA-breach-contribution ranking;
      network + bar visualizations (`reports/figures/`).
- [x] **Phase 3 — Graph-enhanced ETA model**: node2vec + LightGBM vs. baseline,
      MAE and % within 15%, graph advantage with bootstrap CIs.
- [x] **Phase 4 — FTL vs Carting framework**: empirical-delay + volume-aware
      cost model; decision matrix over distance × time-of-day × hub centrality.
- [x] **Phase 5 — Strategy memo**: auto-generated from real artifacts with the
      top-5 hubs, corridor interventions and quantified revenue impact.
- [x] **Phase 6 — Streamlit dashboard**: KPIs, bottleneck map, live ETA
      predictor, FTL/Carting matrix, corridor delay-risk explorer.
- [x] **Extras** — offline PDF memo (reportlab), interactive + static geographic
      maps (folium, 95% of facilities geocoded), and an executed EDA notebook.

### Module map
| Phase | Entry point | Output |
|---|---|---|
| 1 | `src.pipeline.build_dataset`, `src.graph.build_graph` | trips/legs/nodes/edges/graphml |
| 2 | `src.graph.audit`, `src.viz.network_viz` | hub_metrics, corridor_ranking, figures |
| 3 | `src.models.node2vec_embed`, `src.models.train_eta`, `src.models.graphsage`, `src.models.explain` | embeddings, model_metrics, model.pkl, GraphSAGE, SHAP |
| 4 | `src.decision.route_choice` | route_recommendations, decision_matrix |
| 5 | `src.decision.impact`, `src.reporting.generate_memo` | impact.json, strategy_memo.md |
| 6 | `dashboard/app.py` | Streamlit app |
| Extras | `src.viz.geo_map`, `src.reporting.export_pdf`, `notebooks/01_eda.ipynb` | geo maps, PDF memo, EDA |

## Productionization (industry-ready)

```bash
make serve      # FastAPI prediction service -> http://localhost:8000/docs
make docker     # build the lean API container (no torch/jupyter)
make dashboard  # Streamlit ops dashboard
```

- **REST API** ([api/serve.py](api/serve.py)): `POST /predict` (returns the hidden
  delay vs OSRM), `GET /hubs/top`, `GET /facilities/search`, `GET /health` — tested
  with FastAPI `TestClient`.
- **Docker** ([Dockerfile](Dockerfile)): lean `requirements-api.txt` image serving
  the model; healthcheck included.
- **CI** ([.github/workflows/ci.yml](.github/workflows/ci.yml)): runs the test suite
  (incl. the leakage guard) on every push.
- **[Model card](reports/model_card.md)** documents intended use, the leakage
  controls, metrics, and limitations.

## Honest limitations

* 22-day window → no real seasonality modelling.
* No lat/long → geographic maps require parsing city/state (+ optional geocoding).
* SLA / revenue figures rest on the stated config assumptions; the memo reports
  ranges and sensitivity, not false precision.
