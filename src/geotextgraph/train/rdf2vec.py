"""Train RDF2Vec or GeoRDF2Vec (Böckling et al., docs/157180417.pdf) entity vectors on our graphs.

A reimplementation of the authors' geo_rdf2vec.py (github.com/MartinBoeckling/GeoRDF2Vec) with
the same steps and defaults. Their script keeps every walk in memory as Python lists, which does
not fit 5M entities; here the graph is held in integer arrays, walks are generated for many
start vertices at once, and word2vec reads them from a text corpus on disk.

1. Graph. The links of the graph folder (data/graph.py or data/world_graph.py) of every split:
   RDF2Vec can only embed entities that appear in walks, so held-out entities keep their links
   and the comparison is with our vectors that also use all links. --triples adds DBpedia files
   such as instance types, transitive types, article categories and SKOS categories (the paper's
   DBpedia setup); a triple is added when its subject is already a vertex and its object is an
   IRI. Each training entity with coordinates links to a POINT vertex by geo:hasGeometry, as the
   WKT literals in the authors' graphs; entities with equal coordinates share the vertex.
   Validation and test coordinates stay hidden.
2. Flooding (GeoRDF2Vec). Breadth-first search from the POINT vertices over undirected edges; a
   vertex first reached at distance k gets the centroid of the POINT vertices at distance k, a
   plain mean of longitude and latitude as shapely's centroid of a point collection. When the
   source sets of two parents overlap, the shared sources count more than once (the authors
   merge sets exactly, which does not scale).
3. Edge weights (GeoRDF2Vec). Great-circle distance between the two endpoints' geometries, 0
   when either has none; min-max scaled over all edges incident to the walking vertex (paper
   Eq. 6); weight exp(-scaled distance). RDF2Vec: every weight is 1.
   The authors' code passes (longitude, latitude) to geopy, which expects (latitude, longitude):
   distances come out with the axes swapped, and wherever the longitude is beyond +-90 degrees
   (most of the USA, East Asia, Australia) geopy raises and the distance becomes 0. Here the
   distance is the one the paper describes.
4. Walks. --walks random walks of at most --depth steps from every vertex along outgoing edges,
   each step chosen in proportion to the edge weights; a walk is the sequence vertex, predicate,
   vertex, ... Walks that cannot leave their start vertex are skipped, as in the authors' code.
5. word2vec with the authors' settings: gensim CBOW, 200 dimensions, window 5, 10 epochs,
   min_count 0, seed 15.

Outputs in --out: entity_embeddings.npy (graph nodes x 200, zeros for entities no walk
reached), has_vector.npy and meta.json.

Usage:
    python -m geotextgraph.train.rdf2vec --graph ignore/graph/usa_geo_place --out ignore/runs/geordf2vec_ours
    python -m geotextgraph.train.rdf2vec --no-geo --graph graph/world --out runs/world_rdf2vec \
        --entities embeddings/qwen3-0.6b_world/entities.parquet --triples data/dbpedia/instance_types_en.ttl ...
"""

import argparse
import json
import re
import time
from array import array
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from geotextgraph.data.entity_texts import triples

EARTH_RADIUS_KM = 6371.0
HAS_GEOMETRY = "http://www.opengis.net/ont/geosparql#hasGeometry"
COORDINATE = re.compile(r'^<([^>]+)> <http://www.w3.org/2003/01/geo/wgs84_pos#(lat|long)> "([^"]+)"')
DIGITS = 8                                    # corpus tokens: 8 characters and one separator
POWERS = 10 ** np.arange(DIGITS - 1, -1, -1, dtype=np.int64)
SPACE, NEWLINE, PREDICATE_MARK = ord(" "), ord("\n"), ord("p")


def read_coordinates(nodes, entities_path, coordinates_path):
    """(N, 2) latitude and longitude of each node, NaN where unknown."""
    if entities_path is not None:
        frame = pd.read_parquet(entities_path, columns=["entity", "latitude", "longitude"])
        if len(frame) == len(nodes) and (frame.entity.values == nodes.entity.values).all():
            return frame[["latitude", "longitude"]].to_numpy(dtype=np.float64)
        frame = frame.set_index("entity").reindex(nodes.entity)
        return frame[["latitude", "longitude"]].to_numpy(dtype=np.float64)
    wanted, found = set(nodes.entity), {}
    with open(coordinates_path, encoding="utf-8") as stream:
        for line in stream:
            match = COORDINATE.match(line)
            if match and match.group(1) in wanted:
                found.setdefault(match.group(1), {}).setdefault(match.group(2), float(match.group(3)))
    return np.array([[found.get(e, {}).get("lat", np.nan), found.get(e, {}).get("long", np.nan)] for e in nodes.entity])


def build_graph(args, log):
    nodes = pd.read_parquet(args.graph / "nodes.parquet")
    assert (nodes.node.to_numpy() == np.arange(len(nodes))).all()
    edges = pd.read_parquet(args.graph / "edges.parquet", columns=["head", "relation", "relation_id", "tail"])
    names = edges.drop_duplicates("relation_id").set_index("relation_id").relation.astype(str)
    predicates = [names[i] for i in range(int(edges.relation_id.max()) + 1)]
    num_entities = len(nodes)
    heads, rels, tails = [edges["head"].to_numpy(np.int64)], [edges.relation_id.to_numpy(np.int64)], [edges["tail"].to_numpy(np.int64)]
    log(f"{num_entities:,} entities, {len(edges):,} links of {len(predicates)} types (all splits)")

    # POINT vertices for training entities with coordinates.
    coordinates = read_coordinates(nodes, args.entities, args.coordinates)
    visible = (nodes.split == "train").to_numpy() & ~np.isnan(coordinates).any(1)
    if "source" in nodes:                          # regional graphs: only core entities, as geordf2vec_us.py
        visible &= (nodes.source == "core").to_numpy()
    with_point = np.flatnonzero(visible)
    points, point_of = np.unique(coordinates[with_point], axis=0, return_inverse=True)
    point_ids = num_entities + np.arange(len(points))
    predicates.append(HAS_GEOMETRY)
    heads.append(with_point.astype(np.int64))
    rels.append(np.full(len(with_point), len(predicates) - 1, dtype=np.int64))
    tails.append(point_ids[point_of.ravel()])
    log(f"{len(with_point):,} training entities with coordinates -> {len(points):,} POINT vertices")

    # Extra DBpedia triples whose subject is already a vertex.
    num_vertices = num_entities + len(points)
    if args.triples:
        index = {f"<{entity}>".encode(): i for i, entity in enumerate(nodes.entity)}
        extra, predicate_index = {}, {}
        h, r, t = array("q"), array("q"), array("q")
        for path in args.triples:
            started, added = time.time(), len(h)
            for line in triples(path):
                subject, predicate, obj = line.split(b" ", 2)
                if not obj.startswith(b"<"):
                    continue
                head = index.get(subject)
                if head is None:
                    head = extra.get(subject)
                    if head is None:
                        continue
                obj = obj[:obj.index(b">") + 1]
                tail = index.get(obj)
                if tail is None:
                    tail = extra.get(obj)
                    if tail is None:
                        tail = extra[obj] = num_vertices
                        num_vertices += 1
                relation = predicate_index.get(predicate)
                if relation is None:
                    relation = predicate_index[predicate] = len(predicates)
                    predicates.append(predicate[1:-1].decode())
                h.append(head)
                r.append(relation)
                t.append(tail)
            log(f"{path.name}: {len(h) - added:,} triples in {time.time() - started:.0f} s; {num_vertices:,} vertices")
        heads.append(np.frombuffer(h, dtype=np.int64))
        rels.append(np.frombuffer(r, dtype=np.int64))
        tails.append(np.frombuffer(t, dtype=np.int64))
        del index, extra

    triples_array = pd.DataFrame({"h": np.concatenate(heads), "r": np.concatenate(rels), "t": np.concatenate(tails)})
    before = len(triples_array)
    triples_array = triples_array.drop_duplicates()
    head, rel, tail = (triples_array[c].to_numpy() for c in ("h", "r", "t"))
    log(f"graph: {num_vertices:,} vertices, {len(head):,} edges ({before - len(head):,} duplicates dropped), "
        f"{len(predicates)} predicates")
    return nodes, num_vertices, head, rel, tail, point_ids, points, predicates


def csr(keys, num_vertices):
    """Order of the rows sorted by key, and the start of each key's rows."""
    order = np.argsort(keys, kind="stable")
    indptr = np.zeros(num_vertices + 1, dtype=np.int64)
    np.cumsum(np.bincount(keys, minlength=num_vertices), out=indptr[1:])
    return order, indptr


def gather(indptr, vertices):
    """Row positions of all rows of the given vertices in a CSR order, and their owner vertex."""
    starts, lengths = indptr[vertices], indptr[vertices + 1] - indptr[vertices]
    owners = np.repeat(vertices, lengths)
    offsets = np.arange(lengths.sum()) - np.repeat(np.cumsum(lengths) - lengths, lengths)
    return np.repeat(starts, lengths) + offsets, owners


def flood(num_vertices, head, tail, point_ids, points, log):
    """Longitude/latitude sums and source counts per vertex after geographic information flooding."""
    ends = np.concatenate([head, tail])
    order, indptr = csr(ends, num_vertices)
    neighbours = np.concatenate([tail, head])[order]
    del ends, order
    total = np.zeros((num_vertices, 2))
    count = np.zeros(num_vertices)
    reached = np.zeros(num_vertices, dtype=bool)
    total[point_ids] = points[:, ::-1]               # (longitude, latitude) as the WKT x, y
    count[point_ids] = 1
    reached[point_ids] = True
    frontier, layer = point_ids, 0
    while len(frontier):
        layer += 1
        positions, parents = gather(indptr, frontier)
        targets = neighbours[positions]
        new = ~reached[targets]
        targets, parents = targets[new], parents[new]
        for axis in range(2):
            total[:, axis] += np.bincount(targets, weights=total[parents, axis], minlength=num_vertices)
        count += np.bincount(targets, weights=count[parents], minlength=num_vertices)
        frontier = np.unique(targets)
        reached[frontier] = True
        log(f"  flooding distance {layer}: {len(frontier):,} new vertices, {reached.sum():,} reached")
    return total, count, reached


def geo_weights(num_vertices, head, tail, point_ids, points, log):
    total, count, reached = flood(num_vertices, head, tail, point_ids, points, log)
    centroid = np.where(reached[:, None], total / np.maximum(count, 1)[:, None], np.nan)
    lon, lat = np.radians(centroid[:, 0]), np.radians(centroid[:, 1])
    a = (np.sin((lat[tail] - lat[head]) / 2) ** 2
         + np.cos(lat[head]) * np.cos(lat[tail]) * np.sin((lon[tail] - lon[head]) / 2) ** 2)
    distance = 2 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(np.clip(a, 0, 1)))
    distance = np.nan_to_num(distance, nan=0.0)      # an endpoint without geometry
    # Min-max range of the distances of all edges incident to each vertex.
    incident_vertex = np.concatenate([head, tail])
    order, indptr = csr(incident_vertex, num_vertices)
    incident_distance = np.concatenate([distance, distance])[order]
    has = indptr[1:] > indptr[:-1]
    low, high = np.zeros(num_vertices), np.zeros(num_vertices)
    low[has] = np.minimum.reduceat(incident_distance, indptr[:-1][has])
    high[has] = np.maximum.reduceat(incident_distance, indptr[:-1][has])
    spread = (high - low)[head]
    scaled = np.divide(distance - low[head], spread, out=np.zeros_like(distance), where=spread > 0)
    stats = {"vertices_with_geometry": int(reached.sum()), "edges_with_distance": int((distance > 0).sum()),
             "median_edge_km": float(np.median(distance[distance > 0])) if (distance > 0).any() else 0.0}
    return np.exp(-scaled), stats


def encode(ids, predicate):
    """(…) integer ids -> (…, 8) ASCII digits; predicates start with 'p'; negative ids -> spaces."""
    digits = ((np.maximum(ids, 0)[..., None] // POWERS) % 10 + 48).astype(np.uint8)
    if predicate:
        digits[..., 0] = PREDICATE_MARK
    digits[ids < 0] = SPACE
    return digits


def write_walks(path, num_vertices, head, rel, tail, weight, args, log):
    order, indptr = csr(head, num_vertices)
    out_tail, out_rel = tail[order], rel[order]
    cumulative = np.cumsum(weight[order])
    before = np.concatenate([[0.0], cumulative])
    start_weight = before[indptr[:-1]]
    total_weight = before[indptr[1:]] - start_weight
    rng = np.random.default_rng(args.seed)
    steps = args.depth
    width = (2 * steps + 1) * (DIGITS + 1)
    walks_written = tokens = 0
    started = time.time()
    with open(path, "wb") as stream:
        for round_index in range(args.walks):
            for batch in np.array_split(rng.permutation(num_vertices), max(1, num_vertices // args.batch)):
                n = len(batch)
                vertices = np.full((n, steps + 1), -1, dtype=np.int64)
                edges_rel = np.full((n, steps), -1, dtype=np.int64)
                vertices[:, 0] = batch
                current, alive = batch.copy(), total_weight[batch] > 0
                for step in range(steps):
                    alive &= total_weight[current] > 0
                    rows = np.flatnonzero(alive)
                    if not len(rows):
                        break
                    v = current[rows]
                    target = start_weight[v] + rng.random(len(rows)) * total_weight[v]
                    edge = np.clip(np.searchsorted(cumulative, target, side="right"), indptr[v], indptr[v + 1] - 1)
                    current[rows] = out_tail[edge]
                    vertices[rows, step + 1] = out_tail[edge]
                    edges_rel[rows, step] = out_rel[edge]
                keep = edges_rel[:, 0] >= 0               # walks that left their start vertex
                vertices, edges_rel = vertices[keep], edges_rel[keep]
                if not len(vertices):
                    continue
                line = np.full((len(vertices), 2 * steps + 1, DIGITS + 1), SPACE, dtype=np.uint8)
                line[:, 0::2, :DIGITS] = encode(vertices, False)
                line[:, 1::2, :DIGITS] = encode(edges_rel, True)
                line[:, -1, -1] = NEWLINE
                line.reshape(len(vertices), width).tofile(stream)
                walks_written += len(vertices)
                tokens += int((vertices >= 0).sum() + (edges_rel >= 0).sum())
            log(f"  walk round {round_index + 1}/{args.walks}: {walks_written:,} walks, {tokens:,} tokens, "
                f"{time.time() - started:.0f} s")
    return walks_written, tokens


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--graph", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--entities", type=Path, help="entities.parquet with latitude/longitude per node")
    parser.add_argument("--coordinates", type=Path, default=Path("data/dbpedia/geo_coordinates_mappingbased_en.ttl"),
                        help="DBpedia coordinates, used when --entities is not given")
    parser.add_argument("--triples", type=Path, nargs="*", default=[], help="extra DBpedia TTL files, read in order")
    parser.add_argument("--no-geo", dest="geo", action="store_false", help="plain RDF2Vec: every edge weight 1")
    parser.add_argument("--walks", type=int, default=50, help="walks per vertex")
    parser.add_argument("--depth", type=int, default=4, help="steps per walk")
    parser.add_argument("--dimensions", type=int, default=200)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--batch", type=int, default=2_000_000, help="walks generated at once")
    parser.add_argument("--seed", type=int, default=15)
    parser.add_argument("--keep-corpus", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    log_path = args.out / "train.log"
    times = {}

    def log(message):
        line = f"[{datetime.now():%m-%d %H:%M:%S}] {message}"
        print(line, flush=True)
        with open(log_path, "a", encoding="utf-8") as stream:
            stream.write(line + "\n")

    def timed(name, started):
        times[name] = round(time.time() - started, 1)

    log(f"{'GeoRDF2Vec' if args.geo else 'RDF2Vec'}: {vars(args)}")
    started = time.time()
    nodes, num_vertices, head, rel, tail, point_ids, points, predicates = build_graph(args, log)
    timed("graph_s", started)

    started = time.time()
    if args.geo:
        weight, geo_stats = geo_weights(num_vertices, head, tail, point_ids, points, log)
        log(f"edge weights: mean {weight.mean():.3f}, {geo_stats}")
    else:
        weight, geo_stats = np.ones(len(head)), {}
    timed("weights_s", started)

    started = time.time()
    corpus = args.out / "walks.txt"
    walks, tokens = write_walks(corpus, num_vertices, head, rel, tail, weight, args, log)
    timed("walks_s", started)
    del weight

    from gensim.models import Word2Vec
    started = time.time()
    model = Word2Vec(corpus_file=str(corpus), vector_size=args.dimensions, min_count=0, workers=args.workers,
                     seed=args.seed, epochs=args.epochs)
    timed("word2vec_s", started)
    log(f"word2vec: {len(model.wv.key_to_index):,} tokens in {times['word2vec_s']:.0f} s")

    vectors = np.zeros((len(nodes), args.dimensions), dtype=np.float32)
    has_vector = np.zeros(len(nodes), dtype=bool)
    keys = model.wv.key_to_index
    for node in range(len(nodes)):
        key = f"{node:0{DIGITS}d}"
        if key in keys:
            vectors[node] = model.wv.vectors[keys[key]]
            has_vector[node] = True
    np.save(args.out / "entity_embeddings.npy", vectors)
    np.save(args.out / "has_vector.npy", has_vector)
    model.save(str(args.out / "word2vec.model"))
    if not args.keep_corpus:
        corpus.unlink()
    split = nodes.split.to_numpy()
    meta = {
        "method": "GeoRDF2Vec" if args.geo else "RDF2Vec",
        "args": {k: str(v) for k, v in vars(args).items()},
        "vertices": int(num_vertices), "edges": int(len(head)), "predicates": len(predicates),
        "point_vertices": int(len(points)), "walks": int(walks), "tokens": int(tokens),
        "entities_with_vector": {name: int(has_vector[split == name].sum()) for name in ("train", "valid", "test")},
        "entities": {name: int((split == name).sum()) for name in ("train", "valid", "test")},
        "geo": geo_stats, "times": times,
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    (args.out / "meta.json").write_text(json.dumps(meta, indent=2))
    log(f"saved {args.out / 'entity_embeddings.npy'}: {has_vector.sum():,} of {len(nodes):,} entities have a vector")


if __name__ == "__main__":
    main()
