# Competitive Analysis — benchmarking our submission against 3 external projects

We were given three other teams' GitHub projects on the same Delhivery brief
(in `additional_external_data/`). This is an honest teardown of what each did,
what we already do better, and the genuine gaps we closed as a result.

> **Security note:** every external project ships pickled models (`*.pkl`). We did
> **not** deserialize them — unpickling untrusted files executes arbitrary code.
> All analysis below is from reading source/notebooks/READMEs as text only.

## The three projects

| | **P1 — OptimizingDeliveryETAs** | **P2 — Optimizing_Delivery_ETAs (IIT-KGP)** | **P3 — Optimizing-Delivery-ETAs** |
|---|---|---|---|
| Form | 5 Jupyter notebooks + backend + dashboard | Deployed Streamlit app + pickled models | **README only — no code** |
| Strengths | structured notebooks, Node2Vec, SHAP, report.pdf | live OSRM API, fuzzy facility search, real facility coords, Folium map, cloud deploy | big claims (GraphSAGE, XGBoost, 85% error cut, ₹29.5L) |
| Weaknesses | notebooks (no reusable package), no tests, no leakage guard | model logic hidden in pickles, no reproducible training code, no tests | **all claims, zero reproducible evidence** |

## What our project already does better than all three

- **Software engineering:** reusable `src/` package + `Makefile` + pinned deps,
  not notebook-only. Only ours rebuilds every number from raw with one command.
- **Scientific honesty:** a hard **target-leakage guard** enforced by `pytest`
  (none of them have one — the single biggest credibility risk in this brief),
  and **bootstrap confidence intervals** on the graph advantage (measured, not
  claimed). P3 claims "85.3% error reduction" with no code to verify it.
- **Calibrated SLA:** we showed OSRM×1.3 is a broken promise (95% late) and
  recalibrated to a defensible operating point; the others use the flat ">20%"
  rule that flags 94.7% of corridors and is useless for ranking.
- **Auto-generated memo + PDF** from the real artifacts (no hand-typed numbers).

## Genuine gaps we found — and closed

| Gap (seen in) | Why it matters | What we added |
|---|---|---|
| **Model explainability / SHAP** (P1) | Judges want *why*, not just accuracy | `src/models/explain.py` — SHAP on the graph model + importance/beeswarm figures |
| **Closeness & eigenvector centrality** (P1/P3) | Completes the network-science story beyond betweenness | added to `src/graph/audit.py` and the hub table |
| **Fuzzy facility search + live map** (P2) | Real ops UX — type "mumbai", get a facility | dashboard upgrade: `difflib` resolver + embedded Folium map |
| **Real coordinates** (P2) | Enables geographic maps + detour analysis | Added offline city/state geocoding (95% coverage) → geographic maps. *Detour analysis was prototyped and rejected:* city-level coords give a physically-impossible median detour <1, so we do not ship a metric our data can't support honestly. |
| **GraphSAGE deep GNN** (P1/P3 claim) | Brief explicitly names GraphSAGE; beats README-only claims with a *working* model | `src/models/graphsage.py` — CPU GraphSAGE benchmarked against node2vec + baseline |
| **Narrative notebooks** (P1) | Graders read the story, not just code | added modeling + bottleneck notebooks alongside the engine in `src/` |

## What we deliberately did NOT copy

- P2's reliance on the **public OSRM API at predict time** — fine for a demo, but
  it makes the pipeline non-reproducible and network-dependent. We keep OSRM
  features from the dataset and add live road-distance only as an optional
  dashboard convenience.
- P3's **unverified headline numbers** — we report only what our code measures,
  with confidence intervals and stated assumptions.

## Net position
After closing these gaps we match or exceed every project on capability
(SHAP + GraphSAGE + node2vec + full centrality suite + live map) **while keeping
the things none of them have**: reproducibility, a leakage guard, measured (not
claimed) results, and a calibrated business case.
