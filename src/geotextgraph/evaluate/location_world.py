"""Predict latitude and longitude of world entities from their vectors and measure the error in km.

The same MLP and training as src/geotextgraph/evaluate/location.py (point on the unit sphere,
great-circle loss, epoch chosen on validation), on the world graph of
src/geotextgraph/data/world_graph.py: train on training entities with coordinates, select on the
held-out validation entities, report on the held-out test entities.

Feature sets (rows are graph nodes):
    qwen                frozen Qwen3-Embedding-0.6B vectors
    qwen_lora           Qwen after the joint LoRA training, without the graph transformer
    qwen_gnn            Qwen + graph transformer on the training graph: the held-out
                        entities' own links are hidden, as during link prediction
    qwen_gnn_all_links  Qwen + graph transformer with all links, including the held-out ones
    rdf2vec             RDF2Vec baseline (train/rdf2vec.py --no-geo); zeros for entities no walk reached
    geordf2vec          GeoRDF2Vec baseline (train/rdf2vec.py); zeros for entities no walk reached
The first four are the default.

Usage on Eagle (from geotextgraph/):
    .venv/bin/python -m geotextgraph.evaluate.location_world
    .venv/bin/python -m geotextgraph.evaluate.location_world --features rdf2vec geordf2vec --out runs/world_location_rdf2vec
"""

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from geotextgraph.evaluate.location import distance_km, summarize, to_degrees, to_unit, train

FEATURES = {
    "qwen": "embeddings/qwen3-0.6b_world/embeddings.npy",
    "qwen_lora": "runs/world_qwen_gnn/qwen_vectors_best.npy",
    "qwen_gnn": "runs/world_qwen_gnn/entity_embeddings.npy",
    "qwen_gnn_all_links": "runs/world_qwen_gnn/entity_embeddings_all_links.npy",
    "rdf2vec": "runs/world_rdf2vec/entity_embeddings.npy",
    "geordf2vec": "runs/world_geordf2vec/entity_embeddings.npy",
}
DEFAULT_FEATURES = ["qwen", "qwen_lora", "qwen_gnn", "qwen_gnn_all_links"]
# (south, north, west, east); Europe as in data/entity_texts.py, the USA as three boxes.
REGION_BOXES = {
    "europe": [(34, 82, -32, 60)],
    "usa": [(24.5, 49.5, -125, -66.9), (51, 72, -180, -129), (18.5, 22.5, -161, -154)],
}


def in_boxes(coordinates, boxes):
    lat, lon = coordinates[:, 0], coordinates[:, 1]
    return np.any([(lat >= s) & (lat <= n) & (lon >= w) & (lon <= e) for s, n, w, e in boxes], axis=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--graph", type=Path, default=Path("graph/world"))
    parser.add_argument("--entities", type=Path, default=Path("embeddings/qwen3-0.6b_world/entities.parquet"))
    parser.add_argument("--features", nargs="+", default=DEFAULT_FEATURES, choices=list(FEATURES))
    parser.add_argument("--out", type=Path, default=Path("runs/world_location"))
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--hidden", type=int, default=512)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    log_path = args.out / "train.log"

    def log(message):
        line = f"[{datetime.now():%m-%d %H:%M:%S}] {message}"
        print(line, flush=True)
        with open(log_path, "a", encoding="utf-8") as stream:
            stream.write(line + "\n")

    nodes = pd.read_parquet(args.graph / "nodes.parquet")
    entities = pd.read_parquet(args.entities, columns=["entity", "latitude", "longitude"])
    assert (nodes.node.to_numpy() == np.arange(len(nodes))).all() and (nodes.entity.values == entities.entity.values).all()
    has = (entities.latitude.notna() & entities.longitude.notna()).to_numpy()
    rows = np.flatnonzero(has)
    coordinates = entities.loc[has, ["latitude", "longitude"]].to_numpy()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    y = torch.tensor(to_unit(coordinates), dtype=torch.float32, device=device)
    split_of = nodes.split.to_numpy()[rows]
    split = {name: torch.from_numpy(np.flatnonzero(split_of == name)) for name in ("train", "valid", "test")}
    log(f"{len(rows):,} entities with coordinates: " + ", ".join(f"{k} {len(v):,}" for k, v in split.items()))
    subsets = {"all": np.ones(len(rows), dtype=bool),
               **{name: in_boxes(coordinates, boxes) for name, boxes in REGION_BOXES.items()}}

    def report(predicted):
        errors = distance_km(predicted, y).cpu()
        out = {}
        for part in ("valid", "test"):
            ids = split[part].numpy()
            out[part] = {name: summarize(errors[ids[mask[ids]]]) for name, mask in subsets.items() if mask[ids].any()}
        return out, errors

    centroid = y[split["train"]].mean(0, keepdim=True).expand(len(y), 3)
    results = {"centroid": report(centroid)[0]}
    log(f"centroid baseline test median {results['centroid']['test']['all']['median_km']:.1f} km")

    predictions = nodes.loc[rows, ["node", "entity", "split"]].reset_index(drop=True)
    predictions["lat"], predictions["long"] = coordinates[:, 0], coordinates[:, 1]
    for name in args.features:
        x = torch.from_numpy(np.load(FEATURES[name], mmap_mode="r")[rows].astype(np.float32)).to(device)
        log(f"{name}: training on {tuple(x.shape)} ({device.type})")
        model = train(x, y, split, args, log).to(device)
        with torch.no_grad():
            predicted = torch.cat([model(x[i:i + 65536]) for i in range(0, len(x), 65536)])
        results[name], errors = report(predicted)
        for part in ("valid", "test"):
            log(f"{name} {part}: " + "  ".join(
                f"{subset} median {r['median_km']:.1f} km (n={r['entities']:,})" for subset, r in results[name][part].items()))
        degrees = to_degrees(predicted.cpu()).numpy()
        predictions[f"{name}_lat"], predictions[f"{name}_long"] = degrees[:, 0], degrees[:, 1]
        predictions[f"{name}_error_km"] = errors.numpy()
        torch.save(model.state_dict(), args.out / f"{name}.pt")

    predictions[predictions.split != "train"].to_parquet(args.out / "predictions.parquet", index=False)
    results["args"] = {k: str(v) for k, v in vars(args).items()}
    results["created"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    (args.out / "results.json").write_text(json.dumps(results, indent=2))
    log(f"saved {args.out / 'results.json'} and predictions.parquet (valid and test entities)")


if __name__ == "__main__":
    main()
