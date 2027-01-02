"""Build the link graph over all world entities, with entity-disjoint validation and test sets.

Nodes are the rows of the world embedding run (data/entity_texts.py --region world), so
node i has the vector in row i of its embeddings.npy. Edges are DBpedia ontology links
(subject -> object) between two nodes, from mappingbased_objects_en.ttl. Only link types
with at least --min-links links are kept; self-links and duplicates are dropped.

A fixed number of linked entities, each with at most --max-holdout-links links, are held
out for validation and for test: their links leave the training graph and become the
targets, so evaluation measures how the model links entities it has never seen linked.

Usage:
    python -m geotextgraph.data.world_graph --embeddings embeddings/qwen3-0.6b_world --out graph/world
"""

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from geotextgraph.data.entity_texts import DBO, PLACE_RELATIONS, triples

DBR_PREFIX = b"<http://dbpedia.org/resource/"
DBO_PREFIX = b"<" + DBO.encode()


def load_links(data, index):
    """(head, relation, tail) rows for DBpedia ontology links between two nodes."""
    heads, tails, relations, names = [], [], [], {}
    for line in triples(data / "mappingbased_objects_en.ttl"):
        subject, predicate, obj = line.split(b" ", 2)
        if not (obj.startswith(DBR_PREFIX) and predicate.startswith(DBO_PREFIX)):
            continue
        head = index.get(subject[29:-1])
        tail = index.get(obj[29:obj.index(b">")])
        if head is None or tail is None or head == tail:
            continue
        heads.append(head)
        tails.append(tail)
        relations.append(names.setdefault(predicate[len(DBO_PREFIX):-1].decode(), len(names)))
    links = pd.DataFrame({"head": np.array(heads, dtype=np.int64), "relation_code": np.array(relations, dtype=np.int32),
                          "tail": np.array(tails, dtype=np.int64)}).drop_duplicates()
    links["relation"] = pd.Categorical.from_codes(links.pop("relation_code"), list(names))
    return links


def split_entities(num_nodes, edges, count, seed, max_links):
    links = np.bincount(np.concatenate([edges["head"], edges["tail"]]), minlength=num_nodes)
    candidates = np.flatnonzero((links > 0) & (links <= max_links))
    rng = np.random.default_rng(seed)
    rng.shuffle(candidates)
    split = np.full(num_nodes, "train", dtype=object)
    split[candidates[:count]] = "valid"
    split[candidates[count:2 * count]] = "test"
    return split, links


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
    parser.add_argument("--embeddings", type=Path, required=True, help="world run folder with entities.parquet")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--min-links", type=int, default=1000, help="keep link types with at least this many links")
    parser.add_argument("--holdout", type=int, default=25000, help="entities held out for validation, and for test")
    parser.add_argument("--max-holdout-links", type=int, default=500)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    entities = pd.read_parquet(args.embeddings / "entities.parquet", columns=["row", "entity"])
    assert (entities.row.to_numpy() == np.arange(len(entities))).all()
    index = {name[len("http://dbpedia.org/resource/"):].encode(): row for row, name in zip(entities.row, entities.entity)}
    print(f"{len(entities):,} nodes", flush=True)

    links = load_links(args.data, index)
    del index
    counts = links.relation.value_counts()
    kept = sorted(counts[counts >= args.min_links].index)
    print(f"{len(links):,} distinct links of {len(counts)} types; {len(kept)} types have at least "
          f"{args.min_links:,} links", flush=True)
    edges = links[links.relation.isin(kept)].copy()
    edges["relation"] = edges.relation.astype(str)
    edges["relation_id"] = edges.relation.map({name: i for i, name in enumerate(kept)}).astype(np.int64)
    edges = edges.sort_values(["head", "relation_id", "tail"]).reset_index(drop=True)

    split, degree = split_entities(len(entities), edges, args.holdout, args.seed, args.max_holdout_links)
    edges["split"] = assign_edges(edges, split)
    nodes = pd.DataFrame({"node": entities.row, "entity": entities.entity, "split": split, "degree": degree})
    nodes.to_parquet(args.out / "nodes.parquet", index=False)
    edges[["head", "relation", "relation_id", "tail", "split"]].to_parquet(args.out / "edges.parquet", index=False)

    place = sorted(name[len(DBO):] for name in PLACE_RELATIONS if name[len(DBO):] in kept)
    meta = {
        "region": "world",
        "nodes": int(len(nodes)),
        "linked_nodes": int((degree > 0).sum()),
        "isolated_nodes": int((degree == 0).sum()),
        "edges": int(len(edges)),
        "edges_by_split": edges.split.value_counts().to_dict(),
        "nodes_by_split": nodes.split.value_counts().to_dict(),
        "relations": kept,
        "relation_counts": {name: int(counts[name]) for name in kept},
        "place_relations": place,
        "dropped_relation_types": int(len(counts) - len(kept)),
        "dropped_links": int(len(links) - len(edges)),
        "min_links": args.min_links,
        "holdout": args.holdout,
        "max_holdout_links": args.max_holdout_links,
        "seed": args.seed,
        "features": str(args.embeddings / "embeddings.npy"),
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    (args.out / "meta.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps({k: v for k, v in meta.items() if k not in ("relations", "relation_counts")}, indent=2))


if __name__ == "__main__":
    main()
