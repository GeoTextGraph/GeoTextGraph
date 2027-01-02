"""Predict entity latitude and longitude from entity embeddings and measure the error in km.

Uses the entity splits of the graph (src/geotextgraph/data/graph.py): train on training core entities,
select the epoch on validation, report on test. Test entities were never linked in the
graph during GNN training, so their graph-transformer vectors come from text alone.

The MLP predicts a point on the unit sphere (x, y, z), which avoids the wrap-around at
longitude 180 (Alaska, Guam), and is trained on great-circle distance.

Feature sets:
    qwen               frozen Qwen3-Embedding-0.6B vectors
    text_baseline      output of the link-prediction model trained without the graph
    graph_transformer  output of the link-prediction graph transformer

Usage:
    python -m geotextgraph.evaluate.location
    python -m geotextgraph.evaluate.location --features graph_transformer
"""

import argparse
import json
import re
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from geotextgraph.data.graph import load_features

EARTH_RADIUS_KM = 6371.0
LAT = "<http://www.w3.org/2003/01/geo/wgs84_pos#lat>"
LONG = "<http://www.w3.org/2003/01/geo/wgs84_pos#long>"
TRIPLE = re.compile(r'^<([^>]+)> (<[^>]+>) "([^"]+)"')
THRESHOLDS_KM = (1, 10, 25, 100, 500)


def load_coordinates(path, entities):
    """First latitude and longitude of each entity in the DBpedia coordinates file."""
    wanted, lat, long_ = set(entities), {}, {}
    with open(path, encoding="utf-8") as stream:
        for line in stream:
            match = TRIPLE.match(line)
            if not match or match.group(1) not in wanted:
                continue
            target = lat if match.group(2) == LAT else long_ if match.group(2) == LONG else None
            if target is not None:
                target.setdefault(match.group(1), float(match.group(3)))
    return np.array([[lat.get(e, np.nan), long_.get(e, np.nan)] for e in entities])


def to_unit(coordinates):
    lat, lon = np.radians(coordinates[:, 0]), np.radians(coordinates[:, 1])
    return np.stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)], axis=1)


def to_degrees(unit):
    unit = unit / unit.norm(dim=1, keepdim=True)
    lat = torch.rad2deg(torch.asin(unit[:, 2].clamp(-1, 1)))
    lon = torch.rad2deg(torch.atan2(unit[:, 1], unit[:, 0]))
    return torch.stack([lat, lon], dim=1)


def distance_km(predicted, target):
    """Great-circle distance between unit vectors."""
    predicted = predicted / predicted.norm(dim=1, keepdim=True)
    cross = torch.linalg.cross(predicted, target).norm(dim=1)
    return EARTH_RADIUS_KM * torch.atan2(cross, (predicted * target).sum(1))


def summarize(errors):
    errors = errors.double()
    result = {"entities": len(errors), "mean_km": errors.mean().item(), "median_km": errors.median().item(),
              "p90_km": errors.quantile(0.9).item(),
              "rmse_km": errors.square().mean().sqrt().item()}   # the regression metric of the GeoRDF2Vec paper
    for km in THRESHOLDS_KM:
        result[f"within_{km}km"] = (errors <= km).double().mean().item()
    return result


def mlp(inputs, hidden, dropout, outputs):
    """The probe on frozen vectors: LayerNorm, two GELU hidden layers with dropout, linear output."""
    return nn.Sequential(
        nn.LayerNorm(inputs), nn.Linear(inputs, hidden), nn.GELU(), nn.Dropout(dropout),
        nn.Linear(hidden, hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, outputs))


def train(x, y, split, args, log, device=None):
    device = x.device if device is None else device
    torch.manual_seed(args.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)
    model = mlp(x.shape[1], args.hidden, args.dropout, 3).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs)
    x_dev, y_dev = x.to(device), y.to(device)
    train_ids = split["train"].to(device)
    valid_ids = split["valid"].to(device)
    best, best_state = float("inf"), None
    for epoch in range(1, args.epochs + 1):
        model.train()
        order = train_ids[torch.randperm(len(train_ids), device=device)]
        for start in range(0, len(order), args.batch_size):
            batch = order[start:start + args.batch_size]
            loss = distance_km(model(x_dev[batch]), y_dev[batch]).mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        schedule.step()
        model.eval()
        with torch.no_grad():
            valid = distance_km(model(x_dev[valid_ids]), y_dev[valid_ids])
        median = valid.median().item()
        if median < best:
            best, best_state = median, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if epoch % 5 == 0 or epoch == 1:
            log(f"  epoch {epoch:3d} train loss {loss.item():7.1f} km, valid mean {valid.mean().item():7.1f} km, "
                f"median {median:6.1f} km")
    model = model.cpu()
    model.load_state_dict(best_state)
    model.eval()
    return model


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--graph", type=Path, default=Path("ignore/graph/usa_geo_place"))
    parser.add_argument("--runs", type=Path, default=Path("ignore/runs"))
    parser.add_argument("--coordinates", type=Path, default=Path("data/dbpedia/geo_coordinates_mappingbased_en.ttl"))
    parser.add_argument("--features", nargs="+", default=["qwen", "text_baseline", "graph_transformer"])
    parser.add_argument("--out", type=Path, default=Path("ignore/runs/location"))
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--hidden", type=int, default=512)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    args = parser.parse_args()
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available() else "cpu" if args.device == "auto" else args.device)
    args.out.mkdir(parents=True, exist_ok=True)
    log_path = args.out / "train.log"

    def log(message):
        line = f"[{datetime.now():%H:%M:%S}] {message}"
        print(line, flush=True)
        with open(log_path, "a", encoding="utf-8") as stream:
            stream.write(line + "\n")

    graph = torch.load(args.graph / "graph.pt", weights_only=False)
    nodes = pd.read_parquet(args.graph / "nodes.parquet")
    core = nodes[nodes.source == "core"].reset_index(drop=True)
    coordinates = load_coordinates(args.coordinates, core.entity.tolist())
    valid_coordinates = ~np.isnan(coordinates).any(axis=1)
    core, coordinates = core[valid_coordinates].reset_index(drop=True), coordinates[valid_coordinates]
    y = torch.tensor(to_unit(coordinates), dtype=torch.float32)
    split = {name: torch.from_numpy(np.flatnonzero(core.split == name)) for name in ("train", "valid", "test")}
    log(f"{len(core):,} entities with coordinates: " + ", ".join(f"{k} {len(v):,}" for k, v in split.items()))

    # Reference: always predict the mean location of the training entities.
    centroid = y[split["train"]].mean(0, keepdim=True)
    results = {"centroid": {name: summarize(distance_km(centroid.expand(len(ids), 3), y[ids]))
                            for name, ids in split.items() if name != "train"}}
    log(f"centroid baseline test median {results['centroid']['test']['median_km']:.1f} km")

    predictions = core[["node", "entity", "split"]].copy()
    predictions["lat"], predictions["long"] = coordinates[:, 0], coordinates[:, 1]
    for name in args.features:
        if name == "qwen":
            matrix = load_features(graph)
        else:
            matrix = torch.from_numpy(np.load(args.runs / name / "entity_embeddings.npy"))
        x = matrix[torch.from_numpy(core.node.to_numpy())].float()
        log(f"{name}: training on {tuple(x.shape)} ({device})")
        model = train(x, y, split, args, log, device)
        with torch.no_grad():
            predicted = model(x)
        results[name] = {}
        for part in ("valid", "test"):
            results[name][part] = summarize(distance_km(predicted[split[part]], y[split[part]]))
            log(f"{name} {part}: " + json.dumps({k: round(v, 3) for k, v in results[name][part].items()}))
        degrees = to_degrees(predicted).numpy()
        predictions[f"{name}_lat"], predictions[f"{name}_long"] = degrees[:, 0], degrees[:, 1]
        predictions[f"{name}_error_km"] = distance_km(predicted, y).numpy()
        torch.save(model.state_dict(), args.out / f"{name}.pt")

    predictions.to_parquet(args.out / "predictions.parquet", index=False)
    results["args"] = {k: str(v) for k, v in vars(args).items()}
    results["created"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    (args.out / "results.json").write_text(json.dumps(results, indent=2))
    log(f"saved {args.out / 'results.json'} and predictions.parquet")


if __name__ == "__main__":
    main()
