"""Run GeoRDF2Vec / RDF2Vec on our US place graph for a like-for-like location comparison.

export: write the graph as a subject,predicate,object CSV for the authors' geo_rdf2vec.py.
        All place edges are kept (the "links given" setting). Coordinates are added as
        POINT literals only for training core entities, so validation and test locations
        stay hidden; GeoRDF2Vec's flooding assigns them a geometry from their neighbours.
vectors: read a trained word2vec model and save one vector per graph node, aligned with
        nodes.parquet, as ignore/runs/<name>/entity_embeddings.npy (zeros where missing),
        so src/geotextgraph/evaluate/location.py can use it as a feature set.

Usage (Python 3.12 environment with gensim):
    py -3.12 -m geotextgraph.evaluate.geordf2vec_us export
    cd ignore/geordf2vec_us && py -3.12 ../GeoRDF2Vec/geo_rdf2vec.py --file data/usa_geo_place/triples.csv --cpus 8 --walks 20 --depth 4
    py -3.12 -m geotextgraph.evaluate.geordf2vec_us vectors --model ignore/geordf2vec_us/model/usa_geo_place/<run>/word2vec.model --name geordf2vec
"""

import argparse
import csv
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

GRAPH = Path("ignore/graph/usa_geo_place")
WORKDIR = Path("ignore/geordf2vec_us")
DBO = "http://dbpedia.org/ontology/"
HAS_GEOMETRY = "http://www.opengis.net/ont/geosparql#hasGeometry"
COORDINATE = re.compile(r'^<([^>]+)> <http://www.w3.org/2003/01/geo/wgs84_pos#(lat|long)> "([^"]+)"')


def load_coordinates(path, entities):
    wanted, found = set(entities), {}
    with open(path, encoding="utf-8") as stream:
        for line in stream:
            match = COORDINATE.match(line)
            if match and match.group(1) in wanted:
                found.setdefault(match.group(1), {}).setdefault(match.group(2), float(match.group(3)))
    return {entity: (c["lat"], c["long"]) for entity, c in found.items() if "lat" in c and "long" in c}


def export(args):
    nodes = pd.read_parquet(GRAPH / "nodes.parquet")
    edges = pd.read_parquet(GRAPH / "edges.parquet")
    train_core = nodes[(nodes.split == "train") & (nodes.source == "core")].entity.tolist()
    coordinates = load_coordinates(args.coordinates, train_core)
    out = WORKDIR / "data/usa_geo_place"
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "triples.csv", "w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["subject", "predicate", "object"])
        entity = nodes.entity.to_numpy()
        for head, relation, tail in edges[["head", "relation", "tail"]].itertuples(index=False):
            writer.writerow([entity[head], DBO + relation, entity[tail]])
        for name, (lat, lon) in coordinates.items():
            writer.writerow([name, HAS_GEOMETRY, f"POINT ({lon} {lat})"])
    summary = {"edges": len(edges), "geometry_triples": len(coordinates), "nodes": len(nodes)}
    (out / "export.json").write_text(json.dumps(summary, indent=2))
    print(summary)


def vectors(args):
    from gensim.models import Word2Vec

    nodes = pd.read_parquet(GRAPH / "nodes.parquet")
    wv = Word2Vec.load(str(args.model)).wv
    matrix = np.zeros((len(nodes), wv.vector_size), dtype=np.float32)
    found = 0
    for index, entity in enumerate(nodes.entity):
        if entity in wv.key_to_index:
            matrix[index] = wv[entity]
            found += 1
    run = Path("ignore/runs") / args.name
    run.mkdir(parents=True, exist_ok=True)
    np.save(run / "entity_embeddings.npy", matrix)
    by_split = {split: int(sum(1 for e, s in zip(nodes.entity, nodes.split) if s == split and e in wv.key_to_index))
                for split in ("train", "valid", "test")}
    info = {"model": str(args.model), "nodes_with_vector": found, "nodes": len(nodes), "by_split": by_split}
    (run / "README.json").write_text(json.dumps(info, indent=2))
    print(info)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    export_parser = commands.add_parser("export")
    export_parser.add_argument("--coordinates", type=Path, default=Path("data/dbpedia/geo_coordinates_mappingbased_en.ttl"))
    vectors_parser = commands.add_parser("vectors")
    vectors_parser.add_argument("--model", type=Path, required=True)
    vectors_parser.add_argument("--name", required=True)
    args = parser.parse_args()
    {"export": export, "vectors": vectors}[args.command](args)


if __name__ == "__main__":
    main()
