"""Build the place-relation graph over the embedded US or European entities with entity-disjoint splits.

Nodes are the rows of the core and neighbour embedding runs, minus DBpedia intermediate
"__" nodes. Edges are DBpedia place relations (subject -> object) between two nodes.
A random 10% / 10% of the core entities that have edges are held out as validation /
test entities: their edges are removed from the training graph and become the
targets, so evaluation measures how the model places entities it has never seen.

Usage:
    python -m geotextgraph.data.graph
    python -m geotextgraph.data.graph --region europe --max-holdout-links 500
"""

import argparse
import json
import re
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from geotextgraph.data.entity_texts import PLACE_RELATIONS, REGIONS, iri, triples

RUNS = {
    region: {
        "core": Path(f"ignore/embeddings/qwen3-0.6b_{region}_geo"),
        "neighbour": Path(f"ignore/embeddings/qwen3-0.6b_{region}_geo_neighbours"),
    }
    for region in REGIONS
}
DBO = "http://dbpedia.org/ontology/"
GEO_LAT = "<http://www.w3.org/2003/01/geo/wgs84_pos#lat>"
GEO_LONG = "<http://www.w3.org/2003/01/geo/wgs84_pos#long>"
GEO_TRIPLE = re.compile(r'^<([^>]+)> (<[^>]+>) "([^"]+)"')


def load_nodes(runs):
    frames = []
    for source, run in runs.items():
        frame = pd.read_parquet(run / "entities.parquet", columns=["row", "entity"])
        frame["source"] = source
        frames.append(frame)
    nodes = pd.concat(frames, ignore_index=True)
    nodes = nodes[~nodes.entity.str.contains("__", regex=False)].reset_index(drop=True)
    assert not nodes.entity.duplicated().any()
    nodes.insert(0, "node", np.arange(len(nodes)))
    return nodes


def load_edges(data, index, hubs):
    seen = set()
    for line in triples(data / "mappingbased_objects_en.ttl"):
        subject, predicate, obj = line.split(b" ", 2)
        if not obj.startswith(b"<"):
            continue
        relation = iri(predicate)
        if relation not in PLACE_RELATIONS:
            continue
        source, target = iri(subject), iri(obj)
        if source in hubs or target in hubs or source == target:
            continue
        if source in index and target in index:
            seen.add((index[source], relation[len(DBO):], index[target]))
    return pd.DataFrame(sorted(seen), columns=["head", "relation", "tail"])


def load_node_coordinates(path, entities):
    """Load (coords_deg [N, 2], has_geo [N]) from DBpedia coordinates TTL."""
    wanted, lat, lon = set(entities), {}, {}
    with open(path, encoding="utf-8") as stream:
        for line in stream:
            match = GEO_TRIPLE.match(line)
            if not match or match.group(1) not in wanted:
                continue
            target = lat if match.group(2) == GEO_LAT else lon if match.group(2) == GEO_LONG else None
            if target is not None:
                target.setdefault(match.group(1), float(match.group(3)))
    coords = torch.zeros(len(entities), 2, dtype=torch.float32)
    has_geo = torch.zeros(len(entities), dtype=torch.bool)
    for idx, entity in enumerate(entities):
        if entity in lat and entity in lon:
            coords[idx, 0] = lat[entity]
            coords[idx, 1] = lon[entity]
            has_geo[idx] = True
    return coords, has_geo


def split_entities(nodes, edges, fraction, seed, max_links=None):
    links = pd.concat([edges["head"], edges["tail"]]).value_counts()
    linked = links.index if max_links is None else links.index[links <= max_links]
    candidates = nodes[(nodes.source == "core") & nodes.node.isin(linked)].node.to_numpy()
    rng = np.random.default_rng(seed)
    rng.shuffle(candidates)
    size = int(len(candidates) * fraction)
    split = np.full(len(nodes), "train", dtype=object)
    split[candidates[:size]] = "valid"
    split[candidates[size:2 * size]] = "test"
    return split


def assign_edges(edges, split):
    head, tail = split[edges["head"]], split[edges["tail"]]
    result = np.full(len(edges), "dropped", dtype=object)
    result[(head == "train") & (tail == "train")] = "train"
    for name in ("valid", "test"):
        result[((head == name) & (tail == "train")) | ((head == "train") & (tail == name))] = name
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, default=Path("data/dbpedia"))
    parser.add_argument("--region", choices=REGIONS, default="usa")
    parser.add_argument("--out", type=Path, help="default: ignore/graph/<region>_geo_place")
    parser.add_argument("--core-dir", type=Path,
                        help="Directory containing core entities.parquet and embeddings.npy.")
    parser.add_argument("--neighbour-dir", type=Path,
                        help="Directory containing neighbour entities.parquet and embeddings.npy.")
    parser.add_argument("--holdout", type=float, default=0.1, help="fraction of core entities for valid and for test")
    parser.add_argument("--max-holdout-links", type=int,
                        help="never hold out entities with more links, so that a few hubs do not dominate the test")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    args.out = args.out or Path(f"ignore/graph/{args.region}_geo_place")
    args.out.mkdir(parents=True, exist_ok=True)
    runs = {
        "core": args.core_dir or RUNS[args.region]["core"],
        "neighbour": args.neighbour_dir or RUNS[args.region]["neighbour"],
    }

    nodes = load_nodes(runs)
    index = dict(zip(nodes.entity, nodes.node))
    print(f"{len(nodes):,} nodes")
    edges = load_edges(args.data, index, REGIONS[args.region]["hubs"])
    relations = sorted(edges.relation.unique())
    edges["relation_id"] = edges.relation.map({name: i for i, name in enumerate(relations)})
    print(f"{len(edges):,} edges, {len(relations)} relations")

    nodes["split"] = split_entities(nodes, edges, args.holdout, args.seed, args.max_holdout_links)
    edges["split"] = assign_edges(edges, nodes.split.to_numpy())
    degree = np.bincount(np.concatenate([edges["head"], edges["tail"]]), minlength=len(nodes))
    nodes["degree"] = degree

    nodes.to_parquet(args.out / "nodes.parquet", index=False)
    edges.to_parquet(args.out / "edges.parquet", index=False)
    tensors = {
        "region": args.region,
        "num_nodes": len(nodes),
        "relations": relations,
        "feature_rows": {},
        "feature_dirs": {source: str(run) for source, run in runs.items()},
    }
    for source in runs:
        mask = nodes.source == source
        tensors["feature_rows"][source] = (
            torch.tensor(nodes.node[mask].to_numpy()), torch.tensor(nodes.row[mask].to_numpy()))
    for name in ("train", "valid", "test"):
        part = edges[edges.split == name]
        tensors[f"{name}_edge_index"] = torch.tensor(part[["head", "tail"]].to_numpy().T, dtype=torch.long)
        tensors[f"{name}_edge_type"] = torch.tensor(part.relation_id.to_numpy(), dtype=torch.long)
    for name in ("train", "valid", "test"):
        tensors[f"{name}_nodes"] = torch.tensor(nodes.node[nodes.split == name].to_numpy(), dtype=torch.long)
    coord_path = args.data / "geo_coordinates_mappingbased_en.ttl"
    geo_grounded = 0
    if coord_path.exists():
        coords_deg, has_geo = load_node_coordinates(coord_path, nodes.entity.tolist())
        tensors["coords_deg"] = coords_deg
        tensors["has_geo"] = has_geo
        geo_grounded = int(has_geo.sum().item())
    torch.save(tensors, args.out / "graph.pt")

    meta = {
        "region": args.region,
        "nodes": int(len(nodes)),
        "nodes_by_source": nodes.source.value_counts().to_dict(),
        "isolated_nodes": int((degree == 0).sum()),
        "geo_grounded_nodes": geo_grounded,
        "edges": int(len(edges)),
        "edges_by_split": edges.split.value_counts().to_dict(),
        "nodes_by_split": nodes.split.value_counts().to_dict(),
        "relations": dict(Counter(edges.relation).most_common()),
        "holdout": args.holdout,
        "max_holdout_links": args.max_holdout_links,
        "seed": args.seed,
        "features": {source: str(run / "embeddings.npy") for source, run in runs.items()},
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    (args.out / "meta.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))


def load_features(graph):
    """Assemble the (num_nodes, 1024) feature matrix from the embedding runs."""
    features = torch.zeros(graph["num_nodes"], 1024)
    runs = RUNS[graph.get("region", "usa")]
    feature_dirs = graph.get("feature_dirs", {})
    for source, (node_ids, rows) in graph["feature_rows"].items():
        run_dir = Path(feature_dirs[source]) if source in feature_dirs else runs[source]
        matrix = np.load(run_dir / "embeddings.npy", mmap_mode="r")
        features[node_ids] = torch.from_numpy(np.ascontiguousarray(matrix[rows.numpy()]))
    return features


if __name__ == "__main__":
    main()
