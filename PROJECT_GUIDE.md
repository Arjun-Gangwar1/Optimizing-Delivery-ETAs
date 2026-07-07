# Optimizing Delivery ETAs — Complete Project Guide

> **IIT Dharwad · Data Science Project · 2026**
> Graph-based delivery ETA optimization for Delhivery's logistics network.
> GitHub: https://github.com/Arjun-Gangwar1/Optimizing-Delivery-ETAs

---

## Table of Contents

1. [The Problem](#1-the-problem)
2. [Dataset](#2-dataset)
3. [Master Plan — 6 Phases](#3-master-plan--6-phases)
4. [Phase 1 — Data Pipeline & Graph Construction](#4-phase-1--data-pipeline--graph-construction)
5. [Phase 2 — Bottleneck & Corridor Audit](#5-phase-2--bottleneck--corridor-audit)
6. [Phase 3 — Graph-Enhanced ETA Model](#6-phase-3--graph-enhanced-eta-model)
7. [Phase 4 — FTL vs Carting Decision Framework](#7-phase-4--ftl-vs-carting-decision-framework)
8. [Phase 5 — Strategy Memo & Impact Simulation](#8-phase-5--strategy-memo--impact-simulation)
9. [Phase 6 — Dashboard, REST API & Productionization](#9-phase-6--dashboard-rest-api--productionization)
10. [Results](#10-results)
11. [Key Design Decisions](#11-key-design-decisions)
12. [File Architecture](#12-file-architecture)
13. [How to Run](#13-how-to-run)
14. [GitHub — 37 Commits](#14-github--37-commits)

---

## 1. The Problem

Delhivery, one of India's largest logistics companies, routes millions of parcels daily across a hub-and-spoke network. To promise customers a delivery window they use **OSRM** (Open Source Routing Machine) — a road-distance-based time estimator.

**The problem:** OSRM computes driving time on empty roads. It ignores dwell time at hubs, loading/unloading delays, handover queues, and route-type differences between Full Truckload (FTL) and Carting shipments.

> **Core Finding:** The median actual delivery time is **2.0× the OSRM estimate**. A full **94.7%** of OD legs exceed OSRM by more than 20%. OSRM isn't slightly off — it's structurally wrong as a promise vehicle.

### Project Goals

- Build a **graph model** of the logistics network capturing real corridor behavior
- Train an ETA predictor that measurably outperforms OSRM using graph features
- Identify **bottleneck hubs** responsible for SLA breaches
- Recommend the optimal **FTL vs Carting** route type per corridor
- Quantify the **revenue impact** of hub upgrades
- Deliver a **production-ready system**: API, dashboard, tests, CI, Docker

---

## 2. Dataset

**Input:** `data/raw/delivery_data.csv` — 144,867 rows, one per package scan at a facility.
**Coverage:** 22 days (Sep 12 – Oct 3, 2018).
**Reconstructed:** 14,817 trips · 26,368 OD legs · 1,657 facilities · 2,783 corridors

### Critical Semantics (Non-Obvious)

Each `(trip_uuid, source_center, destination_center)` group spans multiple rows — one per scan. The columns behave differently:

| Column type | Examples | Behavior | How to aggregate |
|---|---|---|---|
| **Cumulative** | `actual_time`, `osrm_time`, `osrm_distance`, `actual_distance_to_destination`, `start_scan_to_end_scan` | Accumulates with each scan — final row has the total | Take **last** |
| **Segment deltas** | `segment_actual_time`, `segment_osrm_time`, `segment_factor` | Per-scan increment only | Take **sum** |
| **Identifiers** | `trip_uuid`, `route_type`, `od_id` | Constant within group | Take **first** |

### ⚠️ Leakage Trap — CRITICAL

`actual_time`, `factor`, `segment_actual_time`, `segment_factor`, `start_scan_to_end_scan`, `is_cutoff`, `cutoff_*`, and `od_end_time` are all derived from or equal to the prediction target.

**They are permanently banned as model features.** A hard guard (`assert_no_leakage()`) enforces this before every model fit, backed by a pytest.

### What the Data Lacks

| Missing | Our Solution |
|---|---|
| Lat / lon | Parsed city + state from facility names (e.g. `Anand_VUNagar_DC (Gujarat)`) → 100+ city dict + state fallback → **95% coverage** |
| SLA column | Stated assumption: promised = `osrm_time × 2.00` (recalibrated from 1.30 — see §11) |
| Revenue / cost | Stated planning assumptions in `config/config.yaml`: ₹1,500 revenue-at-risk per late trip |
| Seasonality | Acknowledged limitation; 22-day window only — documented in model card |

---

## 3. Master Plan — 6 Phases

The project is a reproducible pipeline: `make all` rebuilds every artifact from the raw CSV, end to end.

| Phase | What | Key modules | Output |
|---|---|---|---|
| **1** | Pipeline & Graph Construction | `build_dataset.py`, `build_graph.py` | trips/legs/nodes/edges/graphml |
| **2** | Bottleneck & Corridor Audit | `audit.py`, `network_viz.py` | hub_metrics, corridor_ranking, 12 figures |
| **3** | Graph-Enhanced ETA Model | `node2vec_embed.py`, `train_eta.py`, `graphsage.py`, `explain.py` | embeddings, model.pkl, SHAP plots |
| **4** | FTL vs Carting Framework | `route_choice.py`, `impact.py` | route_recommendations, impact.json |
| **5** | Strategy Memo & Impact | `generate_memo.py`, `export_pdf.py` | strategy_memo.md, strategy_memo.pdf |
| **6** | Dashboard + API + Productionization | `dashboard/app.py`, `api/serve.py`, `Dockerfile`, `ci.yml` | live app, REST API, container, CI |

---

## 4. Phase 1 — Data Pipeline & Graph Construction

### Step 1a — Reconstructing OD Legs from Scan Rows

**Module:** `src/pipeline/build_dataset.py`

Groups the 144,867 scan rows by `(trip_uuid, source_center, destination_center)` and applies the correct aggregation per column type. Also:

- Recomputes `factor` (actual/OSRM ratio) from leg totals to avoid rounding drift
- Parses facility names into `(city, state, facility_type)` via regex on strings like `Anand_VUNagar_DC (Gujarat)`
- Rolls OD legs up to trip level for metrics requiring trip-level counts

**Output:**
- `data/interim/od_legs.parquet` — 26,368 rows
- `data/interim/trips.parquet` — 14,817 rows

**Key stat:** Median actual/OSRM factor = **2.00**; mean = 2.52; >1.2 share = 94.7%

### Step 1b — Building the Directed Corridor Graph

**Module:** `src/graph/build_graph.py`

Constructs a directed graph where:

| Graph element | Represents | Attributes |
|---|---|---|
| **Node** | Logistics facility (hub, DC, gateway) | city, state, facility_type, total_trips |
| **Edge** | Corridor between two facilities | median_factor, breach_rate, n_trips, route_type, tod_bucket |

Edges are **stratified** — one row per `(source, destination, route_type, tod_bucket)` — capturing that the same corridor behaves differently for FTL vs Carting and at night vs morning. Edge weight = **median actual time** (robust to the right-skewed factor distribution, p99 ≈ 7×).

**Output:** `nodes.parquet`, `edges.parquet`, `network.graphml` — 1,657 nodes, 2,783 corridors, 4,079 stratified edge rows.

---

## 5. Phase 2 — Bottleneck & Corridor Audit

**Module:** `src/graph/audit.py`

Runs a full centrality suite on the graph using `python-igraph` for performance:

| Metric | What it captures |
|---|---|
| **Betweenness centrality** | How often a hub lies on the shortest path between others — a bottleneck if high |
| **Closeness centrality** | How quickly a hub can reach all other nodes — spread speed |
| **Eigenvector centrality** | Influence weighted by importance of neighbors |
| **PageRank** | Directed influence; high if important hubs send traffic here |
| **Clustering coefficient** | How interconnected a hub's neighbors are |
| **Breach contribution** | Share of all SLA-breached legs flowing through this hub |

Combined into a **composite bottleneck score** = mean of normalized [betweenness, breach_contribution, volume].

Corridors ranked by **volume-weighted breach severity** — NOT a flat ">20% breach rate" rule (which flags 94.7% of corridors — useless).

### Top 5 Bottleneck Hubs

| Rank | Hub | State | Betweenness | Breach Contrib | Trips |
|---|---|---|---|---|---|
| **1** | Gurgaon_Bilaspur_HB | Haryana | 0.216 | 3.2% | 1,991 |
| 2 | Bhiwandi_Mankoli_HB | Maharashtra | 0.051 | 4.5% | 1,404 |
| 3 | Bangalore_Nelmngla_H | Karnataka | 0.093 | 1.7% | 1,433 |
| 4 | Hyderabad_Shamshbd_H | Telangana | 0.119 | 1.0% | 734 |
| 5 | Kolkata_Dankuni_HB | West Bengal | 0.096 | 1.6% | 481 |

> **Validation:** Gurgaon/Bilaspur, Bhiwandi/Mankoli, and Bangalore/Nelamangala are Delhivery's real national gateway hubs — the graph faithfully rediscovered the actual network topology from raw data alone.

**Figures generated:** bottleneck_map.png, network_overview.png, top_bottleneck_hubs.png, top_chronic_corridors.png, network_interactive.html (pyvis)

---

## 6. Phase 3 — Graph-Enhanced ETA Model

### Leakage Guard — The Most Important Safeguard

**Module:** `src/models/features.py`

```python
LEAKY = {
    "actual_time", "factor", "segment_actual_time",
    "segment_factor", "start_scan_to_end_scan",
    "is_cutoff", "cutoff_*", "od_end_time"
}

def assert_no_leakage(feature_cols):
    bad = sorted(set(feature_cols) & LEAKY)
    if bad:
        raise ValueError(f"Target leakage: {bad}")
```

Called **before every single model fit**. A pytest also verifies it independently.

**Allowed features:** `osrm_time`, `osrm_distance`, `route_type`, `start_hour`, and 64-dim node2vec embeddings.

### node2vec Graph Embeddings

**Module:** `src/models/node2vec_embed.py`

Runs node2vec on the corridor graph to produce a 64-dimensional embedding for each of the 1,657 facilities.

| Parameter | Value | Why |
|---|---|---|
| Dimensions | 64 | Enough to capture hub roles without overfitting |
| Walk length | 20 | Covers multi-hop supply chain paths |
| Walks per node | 50 | Dense enough for 1,657-node graph |
| Walk weight | n_trips | High-volume corridors influence embeddings more |

For each OD leg, source and destination embeddings are joined as `s_emb_0..63` and `d_emb_0..63` — 128 extra graph-structure features per prediction.

**Output:** `data/processed/node_embeddings.parquet` (1,657 × 64)

### LightGBM ETA Model

**Module:** `src/models/train_eta.py`

**Temporal hold-out split:** earliest 80% = train (21,094 legs), latest 20% = test (5,274 legs). This mirrors deployment — prevents forward-looking leakage that a random split would allow.

**Target:** `log1p(actual_time)` — handles the right-skewed distribution.

Two models trained:
- **Baseline GBM:** OSRM + temporal features only (no graph)
- **Graph GBM:** same + node2vec source & destination embeddings

1,000-sample bootstrap confidence intervals computed on MAE improvement and within-15% gain to prove the graph advantage is *measured, not claimed*.

### GraphSAGE GNN — Honest Benchmark

**Module:** `src/models/graphsage.py`

2-layer mean-aggregator GraphSAGE in pure CPU PyTorch (no torch_geometric dependency).
- Node features = 8 structural metrics + 64-dim node2vec embeddings
- Per-leg input = concat(source_emb, dest_emb, log1p(osrm_time), log1p(osrm_dist), hour/23, is_FTL)
- 200 epochs, L1 loss, Adam optimizer

> **Honest finding:** GraphSAGE MAE = 45.6 min — it **loses to node2vec + LightGBM** (MAE 31.5). Gradient boosting dominates tabular logistics data at this scale. We benchmarked a real GNN anyway because the external projects only *claimed* GraphSAGE performance without showing code or numbers.

### SHAP Explainability

**Module:** `src/models/explain.py`

SHAP `TreeExplainer` on the graph model (2,000 test samples). Features grouped into conceptual buckets:

| Feature group | SHAP share |
|---|---|
| Graph embeddings (source + destination hub structure) | **35%** |
| OSRM time | 19% |
| OSRM distance | 16% |
| Route type, hour, other | 30% |

Graph structure features are the **single largest driver** of model output — the graph isn't decorative, it's the core signal.

**Figures:** `shap_summary.png`, `shap_grouped_importance.png`

---

## 7. Phase 4 — FTL vs Carting Decision Framework

**Module:** `src/decision/route_choice.py`

Answers: for each corridor, should Delhivery use **Full Truckload (FTL)** or **Carting**?

An early version used a counterfactual model — it saw only ~1 minute effect from route type and recommended FTL on 0% of legs (degenerate). Rebuilt on **empirical median delay factors** per `(route_type, distance_band, tod_bucket)` cell, with a volume-aware cost model: FTL dispatch cost amortized over corridor volume.

### Decision Matrix

| Distance | Source position | FTL % | Avg time saved |
|---|---|---|---|
| Short | Peripheral | 69% | 6.3 min |
| Short | Central | 64% | 3.0 min |
| Mid | Peripheral | 70% | 8.5 min |
| Long | Peripheral | 61% | 8.7 min |
| **Trunk** | **Central** | **51%** | **47.6 min** |
| Trunk | Peripheral | 26% | 11.2 min |

**Overall:** FTL recommended on **58.2%** of legs (current usage: 52.9%). Biggest savings on **trunk-central corridors**: 47.6 min avg saved per shipment.

---

## 8. Phase 5 — Strategy Memo & Impact Simulation

### Hub Upgrade Simulation

**Module:** `src/decision/impact.py`

Simulates upgrading the top-N bottleneck hubs. An upgrade reduces above-OSRM delay by **35%** on any leg touching (source OR destination) an upgraded hub.

| Metric | Value |
|---|---|
| Baseline late rate (SLA = OSRM × 2.00) | **55.1%** |
| Revenue at risk / year | **₹20.3 cr** (₹1,500 per late trip, annualized) |
| Late reduction after upgrading top-3 hubs | **−12.8%** |
| Revenue recovered / year | **₹2.61 cr** |
| Payback period | **5.75 years** |

### Auto-Generated Consulting Deliverable

**Module:** `src/reporting/generate_memo.py`

Reads all artifact JSONs and parquets and writes `reports/strategy_memo.md` with **zero hard-coded numbers** — every figure in the memo is pulled live from pipeline output.

`src/reporting/export_pdf.py` compiles this into a 4-page PDF (`reports/strategy_memo.pdf`) using **reportlab** (pure Python — no LaTeX, no wkhtmltopdf).

---

## 9. Phase 6 — Dashboard, REST API & Productionization

### Streamlit Dashboard (`dashboard/app.py`)

4-tab live operations dashboard:

| Tab | Contents |
|---|---|
| **Overview** | KPI metrics + embedded interactive geo network map (folium) + model comparison chart + SHAP grouped importance |
| **Hub Explorer** | Filterable hub table by state + betweenness bar chart |
| **Live ETA Predictor** | Fuzzy facility search (difflib) → trained model → predicted ETA, hidden delay vs OSRM, factor |
| **Route Decisions** | FTL vs Carting decision matrix + corridor delay-risk explorer |

### FastAPI REST Service (`api/serve.py`)

| Endpoint | Method | Description |
|---|---|---|
| `/health` | GET | Liveness check — returns artifact load status |
| `/hubs/top?k=10` | GET | Top-K bottleneck hubs by composite score |
| `/facilities/search?q=gurgaon` | GET | Fuzzy facility name search via difflib |
| `/predict` | POST | source + destination + osrm_time + hour → predicted_eta_min, hidden_delay_min, factor_vs_osrm |

**Live test result:** Gurgaon → Bangalore, OSRM input 60 min → **predicted 122.4 min** (factor 2.04, hidden delay 62 min).

### Docker + CI

- **`Dockerfile`** — lean `python:3.12-slim` image using `requirements-api.txt` (no torch/jupyter). Serves FastAPI via uvicorn with a healthcheck.
- **`requirements-api.txt`** — API-only deps: pandas, numpy, pyarrow, networkx, scikit-learn, lightgbm, joblib, pyyaml, fastapi, uvicorn
- **`.github/workflows/ci.yml`** — runs the full pytest suite (including the leakage guard) on every push

### Tests — 16/16 Passing

| Test file | What it covers |
|---|---|
| `tests/test_pipeline.py` | parse_facility, aggregation invariants (cumulative→last, segment→sum), leakage guard columns defined |
| `tests/test_models.py` | temporal split correctness, base features leakage-free, graph model beats baseline, bootstrap CIs exclude 0, geocode known city |
| `tests/test_api.py` | `/health` up, `/hubs/top` returns data, fuzzy search + `/predict`, 404 for unknown facility |

---

## 10. Results

### Model Comparison

| Method | MAE (min) | Within 15% of actual | Notes |
|---|---|---|---|
| Raw OSRM | 105.6 | 4.5% | Structural underestimate — driving time only |
| LightGBM baseline (no graph) | 40.9 | 44.3% | Good — OSRM + temporal features |
| GraphSAGE GNN | 45.6 | 45.3% | Honest: GNN doesn't beat GBM at this scale |
| **node2vec + LightGBM (PROD)** | **31.5** | **56.6%** | Graph embeddings are the key signal |

### Graph Advantage — Statistically Verified (Bootstrap CI, 1,000 samples)

- MAE improvement: **−9.4 min** (95% CI: 8.2 – 10.7 min) — **excludes zero**
- Within-15% gain: **+12.3 pts** (95% CI: 10.8 – 13.7 pts) — **excludes zero**

Both confidence intervals exclude zero — the graph advantage is *measured*, not assumed.

### SHAP Finding

Graph-structure features (source + destination node2vec embeddings) drive **35% of model output** — the single largest feature group.

---

## 11. Key Design Decisions

### SLA Buffer: 1.30 → 2.00 (Recalibration)

The project brief implied promise = OSRM × 1.30. At that buffer, **95.1% of trips are "late"** — essentially everyone is late, which is not a useful or credible signal.

Recalibrated to **2.00×** (the observed median actual/OSRM ratio). At 2.00×, 55.1% breach — a credible, actionable finding made Finding #1 in the strategy memo. Documented in `config/config.yaml` as a stated, tunable assumption.

### Modelling Unit: OD Leg (not Trip)

A trip is a sequence of OD legs. The graph model operates at **leg level** because each leg maps 1:1 to a graph edge (corridor). Trip-level metrics are computed by rolling up leg predictions.

### Edge Weight: Median (not Mean) Factor

The actual/OSRM factor is right-skewed (p99 ≈ 7×). Median is robust to outliers and gives a representative corridor delay without being pulled by extreme incidents.

### Temporal Split (not Random)

Train/test split on the 80th percentile of `trip_creation_time`. Random splits would allow future trips to inform past predictions — the temporal split mirrors actual deployment.

### FTL Framework: Empirical (not Counterfactual)

An early version used a counterfactual route_type model — it saw only ~1 min effect and recommended FTL on 0% of legs. Rebuilt on empirical median delay factors per `(route_type, distance_band, tod_bucket)` cell with volume-aware cost amortization.

### Detour Analysis: Rejected

Prototyped detour analysis but city-centroid geocoding gives physically impossible median detour < 1.0 for intra-metro corridors. Module removed rather than shipped with misleading numbers. Documented in `reports/competitive_analysis.md` as an honest judgment call.

### Security: No External Pickle Deserialization

The `additional_external_data/` folder contained 3 external GitHub projects with `.pkl` model files. Never deserialized — `pickle.load` on unknown-author files is arbitrary code execution. Only Python source text was analyzed for the competitive teardown. Folder since deleted.

---

## 12. File Architecture

```
Optimizing_Delivery_ETAs/
├── config/
│   └── config.yaml                   # all paths, seeds, SLA buffer, cost model
├── data/
│   ├── raw/delivery_data.csv         # input — git-ignored
│   ├── interim/                      # od_legs.parquet, trips.parquet
│   └── processed/                    # nodes, edges, embeddings, model.pkl, graphml
├── src/
│   ├── utils.py                      # config loader, logger, set_seed
│   ├── pipeline/
│   │   └── build_dataset.py          # Phase 1a: raw scans → OD legs + trips
│   ├── graph/
│   │   ├── build_graph.py            # Phase 1b: directed corridor graph
│   │   └── audit.py                  # Phase 2: centrality + breach ranking
│   ├── models/
│   │   ├── features.py               # leakage guard + BASE_FEATURES
│   │   ├── node2vec_embed.py         # Phase 3: 64-dim node embeddings
│   │   ├── train_eta.py              # Phase 3: baseline vs graph LightGBM + bootstrap CI
│   │   ├── graphsage.py              # Phase 3: GNN benchmark (CPU PyTorch)
│   │   └── explain.py                # Phase 3: SHAP explainability
│   ├── decision/
│   │   ├── route_choice.py           # Phase 4: FTL vs Carting framework
│   │   └── impact.py                 # Phase 4: hub upgrade simulation
│   ├── reporting/
│   │   ├── generate_memo.py          # Phase 5: auto-generate memo from artifacts
│   │   └── export_pdf.py             # Extras: reportlab PDF export
│   └── viz/
│       ├── network_viz.py            # Phase 2: 5 figures + pyvis interactive HTML
│       └── geo_map.py                # Extras: folium geographic map (95% geocoded)
├── api/
│   └── serve.py                      # FastAPI: /predict /hubs/top /facilities/search /health
├── dashboard/
│   └── app.py                        # Streamlit 4-tab ops dashboard
├── notebooks/
│   ├── 01_eda.ipynb                  # executed: OSRM gap, hub concentration
│   ├── 02_graph_and_bottlenecks.ipynb  # executed: centrality, geo map
│   └── 03_modeling_and_decisions.ipynb # executed: model comparison, SHAP, FTL
├── tests/
│   ├── test_pipeline.py              # aggregation invariants, parse_facility
│   ├── test_models.py                # temporal split, graph beats baseline, CIs
│   └── test_api.py                   # health, top hubs, fuzzy search, 404
├── reports/
│   ├── strategy_memo.md / .pdf       # the consulting deliverable
│   ├── model_card.md                 # responsible AI documentation
│   ├── competitive_analysis.md       # teardown of 3 external projects
│   └── figures/                      # 12 generated charts + maps
├── Dockerfile                        # lean python:3.12-slim API container
├── .github/workflows/ci.yml          # CI: pytest on every push
├── requirements.txt                  # full stack (pinned)
├── requirements-api.txt              # lean API-only deps
└── Makefile                          # make all | phase1..6 | test | serve | docker
```

### Processed Artifacts

| File | Description |
|---|---|
| `data/processed/nodes.parquet` | 1,657 facility nodes with attributes |
| `data/processed/edges.parquet` | 4,079 stratified corridor edge rows |
| `data/processed/network.graphml` | Full GraphML for external tools |
| `data/processed/node_embeddings.parquet` | 1,657 × 64 node2vec embeddings |
| `data/processed/eta_graph_model.pkl` | Trained LightGBM model (joblib) |
| `data/processed/model_metrics.json` | MAE, within-15%, bootstrap CIs for all 4 methods |
| `data/processed/hub_metrics.parquet` | Full centrality + bottleneck scores per hub |
| `data/processed/corridor_ranking.parquet` | Volume-weighted breach severity ranking |
| `data/processed/route_recommendations.parquet` | FTL/Carting recommendation per leg |
| `data/processed/impact.json` | Hub upgrade simulation results |
| `data/processed/shap_importance.json` | SHAP grouped feature importance |

---

## 13. How to Run

```bash
# One-time setup
make setup          # create .venv and install all pinned deps

# Run the entire pipeline end to end
make all            # phase1 → phase2 → phase3 → phase45 → extras → notebooks → test

# Run phases individually
make phase1         # data pipeline + graph construction
make phase2         # bottleneck audit + visualizations
make phase3         # node2vec + LightGBM + GraphSAGE + SHAP
make phase45        # FTL/Carting framework + impact + strategy memo
make extras         # geographic map + PDF memo
make notebooks      # execute all 3 Jupyter notebooks

# Launch apps
make dashboard      # Streamlit ops dashboard (http://localhost:8501)
make serve          # FastAPI prediction API (http://localhost:8000/docs)

# Quality
make test           # run all 16 tests (incl. leakage guard)

# Container (requires docker group membership)
make docker         # build lean API container image
```

### Quick API Test

```bash
# Start the API
make serve

# In another terminal:
curl http://localhost:8000/health
curl "http://localhost:8000/facilities/search?q=gurgaon"
curl "http://localhost:8000/hubs/top?k=5"

curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"source": "Gurgaon_Bilaspur_HB", "destination": "Bangalore_Nelmngla_H",
       "osrm_time": 60.0, "start_hour": 14}'
# → {"predicted_eta_min": 122.4, "hidden_delay_min": 62.4, "factor_vs_osrm": 2.04}
```

---

## 14. GitHub — 37 Commits

**Repository:** https://github.com/Arjun-Gangwar1/Optimizing-Delivery-ETAs

| Category | Commits |
|---|---|
| Infrastructure (config, deps, CI, Docker, .gitignore, problem statement) | 7 |
| Source modules (pipeline → graph → models → decisions → reporting → viz) | 10 |
| Model modules (features, node2vec, LightGBM, GraphSAGE, SHAP) | 5 |
| Tests (pipeline, models, API) | 3 |
| Notebooks (01/02/03 — all executed) | 3 |
| Reports (memo, competitive analysis, model card, PDF) | 4 |
| Data artifacts (interim, processed, figures) | 3 |
| Dashboard, API, vendor libs | 3 |
| **Total** | **37** |

### Commit History (chronological)

```
06d52cd  Initial project setup: README, Makefile, .gitignore
a533937  Add config: single source of truth for paths, seeds, SLA buffer, cost model
de7b40b  Add pinned dependencies: full stack + lean API image requirements
3d75ad4  Add src/utils: config loader, logger factory, set_seed
1f9ba71  Phase 1a: pipeline build_dataset — parse OD legs and trip rollup from raw scans
9a4680f  Phase 1b: build directed corridor graph — 1657 nodes, 2783 edges
cde4c0b  Phase 2: graph audit — betweenness, closeness, eigenvector, PageRank, SLA breach ranking
c9a259f  Phase 3: feature definitions + leakage guard
c53e98e  Phase 3: node2vec embeddings — 64-dim, walk weighted by n_trips
3a41584  Phase 3: train graph-enhanced ETA model — LightGBM baseline vs node2vec+LightGBM with bootstrap CIs
b01adbb  Phase 3: GraphSAGE GNN benchmark — 2-layer mean-aggregator, CPU PyTorch
63b12a9  Phase 3: SHAP explainability — graph embeddings drive 35% of model output
3f9cd00  Phase 4: FTL vs Carting decision framework — empirical delay factors, volume-aware cost model
fb5eb96  Phase 4: hub upgrade impact simulation — top-3 upgrades cut late deliveries 12.8%
e6780ec  Phase 5: auto-generate strategy memo from artifacts
242d474  Extras: reportlab PDF export
dce15d9  Phase 2: network visualizations — bottleneck map, hub bar chart, pyvis interactive HTML
8f9efa9  Extras: offline geocoding + folium geographic map — 95% facility coverage
a3c5cc5  Phase 6: Streamlit dashboard — 4 tabs incl. live ETA predictor
c905753  Productionization: FastAPI prediction service
c3f0178  Productionization: Dockerfile — lean python:3.12-slim API container
f356857  Productionization: GitHub Actions CI — run pytest on every push
5a1be57  Tests: pipeline unit tests
36c5f5a  Tests: model integration tests
5c9e2a7  Tests: API integration tests
6ed3151  Notebook 01: EDA (executed)
e853de4  Notebook 02: graph bottleneck analysis (executed)
5f76fee  Notebook 03: modeling and decisions (executed)
946ecbf  Responsible AI: model card
b36a003  Reports: competitive analysis
cc84ba5  Reports: auto-generated strategy memo
2e0e227  Reports: compiled PDF strategy memo
939c0c3  Reports: generated figures (12 files)
d7a1a0e  Data: processed artifacts
33501c5  Data: interim parquet files
a5cdbe2  Docs: add original problem statement PDF
a9c59de  Vendor: JS/CSS libs for pyvis interactive network visualization
```

---

## Honest Limitations

- **22-day window:** No real seasonality modelling. Retrain on a rolling window in production.
- **City-level geocoding:** Sufficient for maps, insufficient for precise detour analysis (detour module deliberately not shipped — city centroids give impossible results for intra-metro corridors).
- **SLA & revenue figures** rest on stated config assumptions (promise = 2× OSRM; ₹1,500 per late trip). They are directional planning estimates, not audited financials.
- **Fairness:** The model predicts network/corridor behaviour, not people. Must not be repurposed for worker surveillance or punitive evaluation.

---

*All phases complete. `make all` rebuilds everything in one command.*
*Consulting deliverable: `reports/strategy_memo.pdf`*
