"""Phase 3a — node2vec embeddings of the corridor graph.

node2vec learns a low-dimensional vector for each facility from random walks
over the directed corridor graph. Two facilities that sit in similar parts of
the network (similar neighbours, similar flow patterns) get similar vectors.

Crucially these embeddings encode *structure only* — never the prediction
target — so concatenating them into the ETA model is a legitimate "graph
advantage", not leakage. They let the model learn that, e.g., anything routed
through the Gurgaon gateway carries systematic delay that OSRM cannot see.

Run:  python -m src.models.node2vec_embed   (after build_graph)
"""
from __future__ import annotations

import networkx as nx
import pandas as pd
from node2vec import Node2Vec

from src.utils import get_logger, load_config, set_seed

log = get_logger("models.node2vec")


def main() -> None:
    cfg = load_config()
    set_seed(cfg["seed"])
    p = cfg["model"]["node2vec"]
    G = nx.read_graphml(cfg["paths"]["graph"])

    # Weight walks by trip volume so heavily-used corridors dominate the walks.
    for _, _, d in G.edges(data=True):
        d["weight"] = float(d.get("n_trips", 1))

    log.info("Running node2vec on %d nodes (dim=%d, walks=%d, len=%d)...",
             G.number_of_nodes(), p["dimensions"], p["num_walks"], p["walk_length"])
    n2v = Node2Vec(G, dimensions=p["dimensions"], walk_length=p["walk_length"],
                   num_walks=p["num_walks"], p=p["p"], q=p["q"],
                   weight_key="weight", workers=1, seed=cfg["seed"], quiet=True)
    model = n2v.fit(window=p["window"], min_count=1, batch_words=128,
                    seed=cfg["seed"])

    emb = pd.DataFrame(
        [model.wv[n] for n in G.nodes()],
        index=list(G.nodes()),
        columns=[f"emb_{i}" for i in range(p["dimensions"])],
    )
    emb.index.name = "facility_id"
    out = f"{cfg['paths']['processed_dir']}/node_embeddings.parquet"
    emb.reset_index().to_parquet(out, index=False)
    log.info("Wrote %d embeddings (dim=%d) to %s", len(emb), p["dimensions"], out)


if __name__ == "__main__":
    main()
