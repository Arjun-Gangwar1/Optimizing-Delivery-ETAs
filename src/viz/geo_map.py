"""Optional extra — geographic map of the network.

The dataset has no lat/long, so we geocode OFFLINE: facility names already parse
to a city + state (Phase 1), and we map those to coordinates with an embedded
lookup of major Indian cities (where essentially all hubs sit), falling back to
a state centroid. No network calls.

Outputs (reports/figures/):
* geo_network_map.html  — interactive folium map: top hubs as circles sized by
  betweenness / coloured by SLA-breach share, worst corridors as red arcs;
* geo_network_static.png — matplotlib lat/long scatter for the PDF/memo.

Run:  python -m src.viz.geo_map   (after audit)
"""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from src.utils import get_logger, load_config

log = get_logger("viz.geo")

# Major Indian cities -> (lat, lon). Covers every top hub city + common nodes.
CITY = {
    "delhi": (28.61, 77.21), "new delhi": (28.61, 77.21), "gurgaon": (28.46, 77.03),
    "gurugram": (28.46, 77.03), "faridabad": (28.41, 77.31), "noida": (28.54, 77.39),
    "ghaziabad": (28.67, 77.45), "sonipat": (28.99, 77.02), "bahadurgarh": (28.69, 76.93),
    "panipat": (29.39, 76.97), "rohtak": (28.90, 76.61), "karnal": (29.69, 76.99),
    "mumbai": (19.08, 72.88), "bhiwandi": (19.30, 73.06), "thane": (19.22, 72.97),
    "kalyan": (19.24, 73.13), "pune": (18.52, 73.86), "nagpur": (21.15, 79.09),
    "nashik": (19.99, 73.79), "aurangabad": (19.88, 75.34), "kolhapur": (16.70, 74.24),
    "bangalore": (12.97, 77.59), "bengaluru": (12.97, 77.59), "mysore": (12.30, 76.64),
    "mysuru": (12.30, 76.64), "hubli": (15.36, 75.12), "mangalore": (12.91, 74.86),
    "belgaum": (15.85, 74.50), "hyderabad": (17.39, 78.49), "secunderabad": (17.44, 78.50),
    "warangal": (17.97, 79.59), "vijayawada": (16.51, 80.65), "visakhapatnam": (17.69, 83.22),
    "vizag": (17.69, 83.22), "guntur": (16.31, 80.44), "tirupati": (13.63, 79.42),
    "chennai": (13.08, 80.27), "maa": (13.08, 80.27), "coimbatore": (11.02, 76.96),
    "madurai": (9.93, 78.12), "trichy": (10.79, 78.70), "salem": (11.66, 78.15),
    "tirupur": (11.11, 77.34), "kolkata": (22.57, 88.36), "howrah": (22.59, 88.31),
    "siliguri": (26.73, 88.40), "durgapur": (23.52, 87.31), "asansol": (23.68, 86.98),
    "ahmedabad": (23.02, 72.57), "surat": (21.17, 72.83), "vadodara": (22.31, 73.18),
    "rajkot": (22.30, 70.80), "anand": (22.56, 72.95), "gandhinagar": (23.22, 72.65),
    "bhavnagar": (21.76, 72.15), "jamnagar": (22.47, 70.06), "jaipur": (26.91, 75.79),
    "jodhpur": (26.24, 73.02), "udaipur": (24.59, 73.71), "kota": (25.21, 75.86),
    "ajmer": (26.45, 74.64), "bikaner": (28.02, 73.31), "lucknow": (26.85, 80.95),
    "kanpur": (26.45, 80.33), "agra": (27.18, 78.01), "varanasi": (25.32, 82.97),
    "prayagraj": (25.44, 81.83), "allahabad": (25.44, 81.83), "meerut": (28.98, 77.71),
    "bareilly": (28.37, 79.43), "gorakhpur": (26.76, 83.37), "chandigarh": (30.73, 76.78),
    "ludhiana": (30.90, 75.86), "amritsar": (31.63, 74.87), "jalandhar": (31.33, 75.58),
    "patiala": (30.34, 76.39), "mohali": (30.70, 76.72), "bhopal": (23.26, 77.41),
    "indore": (22.72, 75.86), "gwalior": (26.22, 78.18), "jabalpur": (23.18, 79.99),
    "patna": (25.59, 85.14), "ranchi": (23.34, 85.31), "jamshedpur": (22.80, 86.20),
    "dhanbad": (23.80, 86.43), "bhubaneswar": (20.30, 85.82), "cuttack": (20.46, 85.88),
    "guwahati": (26.14, 91.74), "kochi": (9.93, 76.27), "cochin": (9.93, 76.27),
    "trivandrum": (8.52, 76.94), "kozhikode": (11.26, 75.78), "thrissur": (10.53, 76.21),
    "raipur": (21.25, 81.63), "dehradun": (30.32, 78.03), "jammu": (32.73, 74.86),
    "shimla": (31.10, 77.17), "panaji": (15.50, 73.83), "goa": (15.50, 73.83),
    "pondicherry": (11.94, 79.81), "puducherry": (11.94, 79.81),
}
STATE = {
    "haryana": (29.06, 76.09), "maharashtra": (19.75, 75.71), "karnataka": (15.32, 75.71),
    "telangana": (17.91, 79.00), "west bengal": (22.99, 87.86), "gujarat": (22.26, 71.19),
    "tamil nadu": (11.13, 78.66), "rajasthan": (27.02, 74.22), "uttar pradesh": (26.85, 80.91),
    "punjab": (31.15, 75.34), "madhya pradesh": (23.47, 77.95), "bihar": (25.10, 85.31),
    "delhi": (28.61, 77.21), "kerala": (10.85, 76.27), "andhra pradesh": (15.91, 79.74),
    "jharkhand": (23.61, 85.28), "odisha": (20.95, 85.10), "assam": (26.20, 92.94),
    "chhattisgarh": (21.28, 81.87), "uttarakhand": (30.07, 79.02), "goa": (15.50, 73.83),
    "himachal pradesh": (31.10, 77.17), "chandigarh": (30.73, 76.78),
}


def geocode(city: str, state: str):
    c = str(city).strip().lower()
    if c in CITY:
        return CITY[c]
    s = str(state).strip().lower()
    return STATE.get(s)


def add_coords(df: pd.DataFrame) -> pd.DataFrame:
    coords = df.apply(lambda r: geocode(r["city"], r["state"]), axis=1)
    df = df.copy()
    df["lat"] = coords.apply(lambda t: t[0] if t else None)
    df["lon"] = coords.apply(lambda t: t[1] if t else None)
    n_geo = df["lat"].notna().mean() * 100
    log.info("Geocoded %.0f%% of facilities (city+state lookup)", n_geo)
    return df


def static_map(hubs, fig_dir):
    g = hubs.dropna(subset=["lat", "lon"])
    fig, ax = plt.subplots(figsize=(9, 10))
    ax.scatter(g["lon"], g["lat"], s=8 + g["total_trips"] / 8, alpha=0.35,
               c="#9ecae1", edgecolors="none", zorder=2)
    top = g.nlargest(10, "bottleneck_score")
    ax.scatter(top["lon"], top["lat"], s=60 + 1500 * top["betweenness"],
               c="#d7301f", edgecolors="black", linewidths=0.5, zorder=4)
    for r in top.itertuples():
        ax.annotate(str(r.name).split(" (")[0], (r.lon, r.lat),
                    fontsize=8, fontweight="bold", xytext=(4, 4),
                    textcoords="offset points", zorder=5)
    ax.set_xlim(67, 93); ax.set_ylim(7, 33)
    ax.set_xlabel("Longitude"); ax.set_ylabel("Latitude")
    ax.set_title("Delhivery network geography\n(red = top-10 bottleneck hubs; "
                 "size = betweenness)", fontweight="bold")
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(f"{fig_dir}/geo_network_static.png", bbox_inches="tight", dpi=130)
    plt.close(fig)


def interactive_map(hubs, corr, fig_dir, top_hubs=60, top_corr=40):
    import folium
    g = hubs.dropna(subset=["lat", "lon"])
    m = folium.Map(location=[22.0, 79.0], zoom_start=5, tiles="cartodbpositron")
    smax = g["bottleneck_score"].max() or 1
    for r in g.nlargest(top_hubs, "total_trips").itertuples():
        sev = r.bottleneck_score / smax
        folium.CircleMarker(
            [r.lat, r.lon], radius=4 + 16 * r.betweenness / (g["betweenness"].max() or 1),
            color="#d7301f" if sev > 0.4 else "#2171b5", fill=True, fill_opacity=0.7,
            popup=(f"{r.name}<br>betweenness {r.betweenness:.3f}"
                   f"<br>SLA-breach share {r.breach_contribution_pct:.1f}%"
                   f"<br>{int(r.total_trips)} trips"),
        ).add_to(m)
    # worst corridors as arcs (need endpoint coords)
    cgeo = corr.merge(g[["facility_id", "lat", "lon"]].rename(
        columns={"facility_id": "source_center", "lat": "slat", "lon": "slon"}),
        on="source_center", how="left").merge(
        g[["facility_id", "lat", "lon"]].rename(
            columns={"facility_id": "destination_center", "lat": "dlat", "lon": "dlon"}),
        on="destination_center", how="left")
    fmax = cgeo["median_factor"].quantile(0.99)
    for r in cgeo.nlargest(top_corr, "sla_impact").itertuples():
        if pd.isna(r.slat) or pd.isna(r.dlat):
            continue
        sev = min(r.median_factor / fmax, 1.0)
        folium.PolyLine([(r.slat, r.slon), (r.dlat, r.dlon)],
                        color="#cb181d", weight=1 + 3 * sev, opacity=0.5,
                        popup=f"{int(r.breached_legs)} breached / {int(r.n_trips)} trips "
                              f"({r.median_factor:.1f}x)").add_to(m)
    m.save(f"{fig_dir}/geo_network_map.html")


def main() -> None:
    cfg = load_config()
    fig_dir = cfg["paths"]["figures_dir"]
    hubs = add_coords(pd.read_parquet(f"{cfg['paths']['processed_dir']}/hub_metrics.parquet"))
    corr = pd.read_parquet(f"{cfg['paths']['processed_dir']}/corridor_ranking.parquet")
    static_map(hubs, fig_dir)
    interactive_map(hubs, corr, fig_dir)
    log.info("Wrote geo_network_static.png and geo_network_map.html")


if __name__ == "__main__":
    main()
