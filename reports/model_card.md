# Model Card — Graph-Enhanced Delivery ETA Predictor

A concise, responsible-AI summary of the production ETA model. Format follows
the spirit of Google's Model Cards.

## Model details
- **Model:** LightGBM gradient-boosted regressor on OSRM + temporal + **node2vec
  graph-embedding** features. Target modelled in `log1p(actual_time)` space.
- **Also benchmarked:** a LightGBM baseline (no graph features) and a GraphSAGE
  GNN. node2vec + LightGBM is the production choice; GraphSAGE is retained for
  comparison and did not outperform it at this data scale.
- **Version / data window:** trained on Delhivery trips 12 Sep – 3 Oct 2018.
- **Owner:** Data Science team. Training code: `src/models/train_eta.py`.

## Intended use
- **Use it for:** estimating delivery time per OD corridor for customer promises
  and capacity planning; quantifying the hidden delay OSRM misses.
- **Do NOT use it for:** individual-courier performance evaluation, real-time
  routing decisions outside the observed network, or any use on corridors /
  facilities not present in training without revalidation.

## Inputs / features (leakage-controlled)
Allowed: `osrm_time`, `osrm_distance`, `route_type`, `start_hour`, and 64-dim
source & destination node2vec embeddings.
**Banned as features (target-derived):** `actual_time`, `factor`,
`segment_actual_time`, `start_scan_to_end_scan`, `is_cutoff`, `cutoff_*`,
`od_end_time`. This is enforced by `src/models/features.py:assert_no_leakage`
and a unit test — the single most important safeguard in the project.

## Evaluation
- **Split:** temporal hold-out (latest 20% of trips by creation time) to mimic
  deployment and prevent forward-looking leakage.
- **Metrics (test set):** MAE **31.5 min**, **56.6%** of trips within 15% of
  actual — vs raw OSRM (105.6 / 4.5%) and a non-graph baseline (40.9 / 44.3%).
- **Graph advantage:** −9.4 min MAE (95% CI 8.2–10.7) and +12.3 pts within-15%
  (95% CI 10.8–13.7), via 1,000-sample bootstrap — measured, not claimed.
- **Explainability:** SHAP attributes ~35% of model output to graph-structure
  features (source/destination hub embeddings).

## Limitations & ethical considerations
- **Short window (22 days):** no seasonality / festival-surge modelling; predictions
  may drift in peak season. Retrain on a longer, rolling window in production.
- **Geography:** facility coordinates are geocoded at **city level** (95% coverage);
  fine for maps, insufficient for precise distance/detour analysis (deliberately
  not shipped — see `reports/competitive_analysis.md`).
- **SLA & revenue figures** rest on stated assumptions in `config/config.yaml`
  (promise = 2× OSRM; ₹1,500 revenue-at-risk per late delivery). They are
  directional planning estimates, not audited financials.
- **Fairness:** the model predicts network/corridor behaviour, not people; it should
  not be repurposed for worker surveillance or punitive evaluation.

## Maintenance
Rebuild everything reproducibly with `make all`; the CI workflow runs the test
suite (including the leakage guard) on every push.
