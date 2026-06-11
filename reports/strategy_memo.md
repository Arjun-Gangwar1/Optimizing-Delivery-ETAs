# Network Operations Strategy Memo
**To:** Head of Network Operations  **From:** Data Science Team  **Re:** Cutting SLA breaches with graph-based network intelligence

---

## 1. The problem in one line
OSRM is a *driving-time* engine, not a *delivery-time* engine. Across the network, actual delivery time runs about **2× the OSRM estimate** (median ratio 2.09). Even when we promise customers **2× OSRM**, **55% of deliveries still arrive late**, putting an estimated **Rs 20.30 cr/year of revenue at risk**. The delays are not random — they concentrate in a few gateway hubs and corridors.

## 2. What we can now do that we couldn't before
We modelled the network as a directed graph — **1,657 facilities, 2,783 corridors, 14,817 trips** — and trained an ETA model that *learns each hub's structural delay*:

| ETA method | MAE (min) | Deliveries predicted within 15% |
|---|---|---|
| Raw OSRM (today) | 106 | 4% |
| ML baseline (no graph) | 41 | 44% |
| **Graph-enhanced model** | **32** | **57%** |

The graph model improves accuracy-within-15% by **+12 points over the non-graph baseline** (95% CI 11–14; statistically significant). **Recommendation #1: replace OSRM-based promises with the model's ETA** — it more than *triples* the share of promises we can actually keep relative to a naive buffer.

## 3. The five hubs that hurt us most
Ranked by a composite of betweenness centrality (how much traffic must flow through them), SLA-breach contribution, and volume:

| # | Hub | Betweenness | Share of network SLA breaches | Trips | Revenue-at-risk/yr |
|---|---|---|---|---|---|
| 1 | **Gurgaon_Bilaspur_HB** (Haryana) | 0.216 | 3.2% | 1,991 | Rs 1.01 cr |
| 2 | **Bhiwandi_Mankoli_HB** (Maharashtra) | 0.051 | 4.5% | 1,404 | Rs 1.44 cr |
| 3 | **Bangalore_Nelmngla_H** (Karnataka) | 0.093 | 1.7% | 1,433 | Rs 0.55 cr |
| 4 | **Hyderabad_Shamshbd_H** (Telangana) | 0.119 | 1.0% | 734 | Rs 0.31 cr |
| 5 | **Kolkata_Dankuni_HB** (West Bengal) | 0.096 | 1.6% | 481 | Rs 0.52 cr |

**Gurgaon_Bilaspur_HB** alone is a structural chokepoint — its betweenness (0.22) is roughly double the next hub's, meaning a large fraction of the network's fastest paths run through it. Congestion here propagates everywhere downstream. See `reports/figures/bottleneck_map.png`.

## 4. The corridors to fix first
The chronically delayed, high-volume corridors (actual time far above the OSRM promise):

| Corridor | Trips | Median delay | SLA-breached trips |
|---|---|---|---|
| Mumbai_Chndivli_PC → Bhiwandi_Mankoli_HB | 99 | 2.7× | 85 |
| Bhiwandi_Mankoli_HB → Mumbai Hub | 105 | 2.5× | 72 |
| Mumbai Hub → Mumbai_MiraRd_IP | 72 | 3.1× | 69 |
| Bhiwandi_Mankoli_HB → Mumbai_MiraRd_IP | 78 | 2.8× | 64 |
| Mumbai Hub → Mumbai_Sanpada_I | 67 | 2.5× | 62 |

**Corridor-specific interventions:**
- **Facility upgrade** at the top-3 chokepoint hubs (extra sortation capacity / staffing to cut dwell time) — biggest single lever (see §5).
- **Parallel routing** on the worst corridors above: add a bypass leg so shipments are not forced through a saturated gateway.
- **Route-type shift:** our FTL-vs-Carting framework recommends FTL on **58%** of legs and flags a switch from current practice on **57%** — concentrated on high-volume trunk-central corridors where FTL saves the most time. See `reports/figures/route_decision_matrix.png`.

## 5. What upgrading the top 3 hubs buys us
Simulation: a 35% reduction in the above-OSRM delay at the top-3 hubs (Gurgaon_Bilaspur_HB, Bhiwandi_Mankoli_HB, Bangalore_Nelmngla_H):

- Late deliveries fall from 8,157 to 7,109 — a **13% reduction in late deliveries**.
- **Rs 2.61 cr/year of revenue-at-risk recovered.**
- Against an assumed upgrade capex of Rs 15.00 cr for the three hubs, simple payback is **~5.8 years** — and that ignores the additional upside from re-pricing promises with the new ETA model.

## 6. Recommended sequence
1. **Now (software):** deploy the graph ETA model for customer promises and capacity planning — near-zero capex, immediate accuracy lift.
2. **This quarter (ops):** parallel-route the worst corridors in §4; pilot the FTL/Carting framework on trunk-central lanes.
3. **This year (capex):** upgrade Gurgaon_Bilaspur_HB, Bhiwandi_Mankoli_HB and Bangalore_Nelmngla_H in priority order.

---
*Assumptions (tunable in `config/config.yaml`): SLA promise = 2.0× OSRM; revenue-at-risk Rs 1500/late delivery; figures annualised from a 22-day window (×16.6). Numbers are directional planning estimates, not audited financials.*
