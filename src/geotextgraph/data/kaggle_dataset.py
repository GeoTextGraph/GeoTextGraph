"""Pack one folder to upload as a Kaggle dataset.

The default is the embedded entities of one region with their graph, for training. All its files use the node order of nodes.parquet, so row i of embeddings.npy and of
nodes.parquet describe the same entity.

Usage:
    python -m geotextgraph.data.kaggle_dataset
    python -m geotextgraph.data.kaggle_dataset --region europe
    python -m geotextgraph.data.kaggle_dataset --europe-texts

The last form packs the European texts that still have to be embedded, plus some US texts
with their known vectors to check that Kaggle reproduces them.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from geotextgraph.data.entity_texts import REGIONS
from geotextgraph.data.graph import RUNS, load_features


CHECK_TEXTS = 64
TRAINING_FOLDERS = {"usa": "geotextgraph-usa", "europe": "geotextgraph-europe-training"}
MAX_LENGTH = {"usa": 192, "europe": 512}  # token limit of the saved vectors; no European text reaches 512


def pack_europe_texts(out):
    runs = Path("ignore/embeddings")
    core = pd.read_parquet(runs / "qwen3-0.6b_europe_geo" / "entities.parquet")
    neighbours = pd.read_parquet(runs / "qwen3-0.6b_europe_geo_neighbours" / "entities.parquet")
    for name, frame in (("europe_core", core), ("europe_neighbours", neighbours)):
        assert not frame.entity.duplicated().any() and (frame.text.str.len() > 0).all()
        frame.to_parquet(out / f"{name}.parquet", index=False)
    assert not set(core.entity) & set(neighbours.entity)

    us = pd.read_parquet(RUNS["usa"]["core"] / "entities.parquet").sample(CHECK_TEXTS, random_state=0)
    vectors = np.load(RUNS["usa"]["core"] / "embeddings.npy", mmap_mode="r")
    us[["entity", "text"]].to_parquet(out / "check_texts.parquet", index=False)
    np.save(out / "check_embeddings.npy", vectors[us["row"].to_numpy()])


def pack_graph(region, graph_folder, out):
    graph = torch.load(graph_folder / "graph.pt", weights_only=False)
    nodes = pd.read_parquet(graph_folder / "nodes.parquet")
    edges = pd.read_parquet(graph_folder / "edges.parquet")
    texts = pd.concat([pd.read_parquet(run / "entities.parquet", columns=["entity", "text"]) for run in RUNS[region].values()])
    nodes["text"] = nodes.entity.map(texts.set_index("entity").text)
    assert nodes.text.notna().all() and (nodes.text.str.len() > 0).all()
    assert (nodes.node == np.arange(len(nodes))).all()

    features = load_features(graph).numpy()
    assert np.isfinite(features).all() and len(features) == len(nodes)

    nodes[["node", "entity", "text", "source", "split"]].to_parquet(out / "nodes.parquet", index=False)
    edges[["head", "relation_id", "tail", "split"]].to_parquet(out / "edges.parquet", index=False)
    np.save(out / "embeddings.npy", features)
    (out / "geotextgraph.json").write_text(json.dumps({
        "region": region,
        "nodes": len(nodes),
        "edges": len(edges),
        "relations": graph["relations"],
        "embedding_model": "Qwen/Qwen3-Embedding-0.6B",
        "max_length": MAX_LENGTH[region],
    }, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--region", choices=REGIONS, default="usa")
    parser.add_argument("--graph", type=Path, help="default: ignore/graph/<region>_geo_place")
    parser.add_argument("--out", type=Path, default=Path("ignore/kaggle"))
    parser.add_argument("--europe-texts", action="store_true")
    args = parser.parse_args()
    out = args.out / ("geotextgraph-europe" if args.europe_texts else TRAINING_FOLDERS[args.region])
    out.mkdir(parents=True, exist_ok=True)
    if args.europe_texts:
        pack_europe_texts(out)
    else:
        pack_graph(args.region, args.graph or Path(f"ignore/graph/{args.region}_geo_place"), out)
    for path in sorted(out.iterdir()):
        print(f"{path}  {path.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
