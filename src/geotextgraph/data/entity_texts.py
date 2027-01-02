"""Build Qwen input texts for DBpedia entities: US or European places with coordinates, or the whole world.

Run from the repository root:
    python -m geotextgraph.data.entity_texts
    python -m geotextgraph.data.entity_texts --neighbours-of ignore/embeddings/qwen3-0.6b_usa_geo/entities.parquet \
        --out ignore/embeddings/qwen3-0.6b_usa_geo_neighbours/entities.parquet

The second form selects graph neighbours outside the core set instead: entities linked
by a place relation to at least two distinct core entities, excluding hub nodes.

Add --region europe to both forms for Europe: entities linked to a European country whose
coordinates lie in Europe. Russia counts only west of 60 degrees east.

Use --region world for every entity with a short abstract or a DBpedia ontology type, with
or without coordinates. Helper nodes such as Person__1 are left out. The output then also
has latitude and longitude columns, empty where DBpedia has no coordinates.

Field definitions are documented in docs/entity_text_fields.md.
"""
import argparse
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from urllib.parse import unquote

import pandas as pd

DBR = "http://dbpedia.org/resource/"
DBO = "http://dbpedia.org/ontology/"
LAT = b"<http://www.w3.org/2003/01/geo/wgs84_pos#lat>"
LONG = b"<http://www.w3.org/2003/01/geo/wgs84_pos#long>"
COUNTRY = b"<http://dbpedia.org/ontology/country>"
DBO_TYPE = b"<http://dbpedia.org/ontology/type>"
LITERAL = re.compile(rb'^<([^>]+)> <([^>]+)> "((?:[^"\\]|\\.)*)"(?:\^\^<([^>]+)>|@(\S+))? \.')
LITERAL_PREDICATES = {
    DBO + "populationTotal",
    DBO + "elevation",
    DBO + "areaTotal",
    DBO + "foundingYear",
    DBO + "foundingDate",
}
COORDINATES = re.compile(
    r"\(?\s*\d{1,3}(?:\.\d+)?°\s*(?:\d{1,2}(?:\.\d+)?′\s*)?(?:\d{1,2}(?:\.\d+)?″\s*)?[NSEW]\b[^)]*?\)?(?=[\s,;.]|$)"
)
# A sentence ends at ./!/? followed by whitespace and a capital letter, or directly by
# a capitalized word after a lower-case letter, which repairs abstracts such as
# "census.William" where DBpedia lost the space.
SENTENCE_BREAK = re.compile(r"(?<=[.!?])\s+(?=[A-Z])|(?<=[a-z]\.)(?=[A-Z][a-z])")
ABBREVIATIONS = ("St.", "Mt.", "Ft.", "U.S.", "D.C.", "Inc.", "Co.", "Jr.", "Sr.", "No.", "Dr.")
SERIALIZATION_VERSION = "rich-no-coordinates-v1"
PLACE_RELATIONS = {
    DBO + name for name in (
        "isPartOf", "location", "city", "district", "locationCity", "nearestCity", "region",
        "countySeat", "largestCity", "capital", "county", "state", "municipality", "borough",
        "principalArea", "ground", "headquarter", "campus",
    )
}
HUBS = {
    DBR + name for name in (
        "United_States", "Eastern_Time_Zone", "Central_Time_Zone", "Mountain_Time_Zone", "Pacific_Time_Zone",
    )
}
MIN_CORE_LINKS = 2
EUROPEAN_COUNTRIES = {
    DBR + name for name in (
        "Albania", "Andorra", "Austria", "Belarus", "Belgium", "Bosnia_and_Herzegovina", "Bulgaria", "Croatia",
        "Czech_Republic", "Denmark", "England", "Estonia", "Faroe_Islands", "Finland", "France", "Germany",
        "Gibraltar", "Greece", "Guernsey", "Hungary", "Iceland", "Ireland", "Isle_of_Man", "Italy", "Jersey",
        "Kosovo", "Latvia", "Liechtenstein", "Lithuania", "Luxembourg", "Macedonia", "Malta", "Moldova", "Monaco",
        "Montenegro", "Netherlands", "Northern_Ireland", "Norway", "Poland", "Portugal", "Republic_of_Ireland",
        "Republic_of_Macedonia", "Romania", "Russia", "San_Marino", "Scotland", "Serbia", "Slovakia", "Slovenia",
        "Spain", "Sweden", "Switzerland", "Transnistria", "Ukraine", "United_Kingdom", "Vatican_City", "Wales",
        "Åland_Islands",
    )
}
# Each region: its countries, the (south, north, west, east) box its coordinates must lie in,
# and the nodes too general to be useful graph neighbours.
REGIONS = {
    "usa": {"countries": {DBR + "United_States"}, "box": None, "hubs": HUBS},
    "world": {"countries": None, "box": None, "hubs": set()},
    "europe": {
        "countries": EUROPEAN_COUNTRIES,
        "box": (34, 82, -32, 60),
        "hubs": HUBS | EUROPEAN_COUNTRIES | {DBR + name for name in ("Europe", "European_Union", "Soviet_Union", "Yugoslavia")},
    },
}


def triples(path):
    with open(path, "rb") as stream:
        for line in stream:
            if not line.startswith(b"#"):
                yield line


def iri(term):
    return term[1:term.index(b">")].decode("utf-8")


def resource_name(uri):
    return unquote(uri[len(DBR):]).replace("_", " ")


def class_words(uri):
    text = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", " ", uri[len(DBO):])
    return text[:1] + text[1:].lower()


def number(value):
    try:
        return float(value)
    except ValueError:
        return None


def first_sentences(text, count=2):
    text = re.sub(r"\s{2,}", " ", COORDINATES.sub("", text)).strip()
    sentences, current = [], ""
    for piece in SENTENCE_BREAK.split(text):
        current = f"{current} {piece}" if current else piece
        if current.endswith(ABBREVIATIONS):
            continue
        sentences.append(current)
        current = ""
        if len(sentences) == count:
            break
    if current and len(sentences) < count:
        sentences.append(current)
    return " ".join(sentences)


def select_entities(data, region, include_ungrounded=False):
    lat, long_, linked = {}, {}, set()
    for line in triples(data / "geo_coordinates_mappingbased_en.ttl"):
        subject, predicate, obj = line.split(b" ", 2)
        if predicate == LAT:
            lat.setdefault(subject, float(obj.split(b'"')[1]))
        elif predicate == LONG:
            long_.setdefault(subject, float(obj.split(b'"')[1]))
    for line in triples(data / "mappingbased_objects_en.ttl"):
        if COUNTRY in line:
            subject, predicate, obj = line.split(b" ", 2)
            if predicate == COUNTRY and obj.startswith(b"<") and iri(obj) in region["countries"]:
                linked.add(subject)
    selected = set(linked) if include_ungrounded else (linked & lat.keys() & long_.keys())
    if region["box"]:
        south, north, west, east = region["box"]
        inside = {
            s for s in selected
            if (s not in lat or s not in long_)
            or (south <= lat[s] <= north and west <= long_[s] <= east)
        }
        print(f"Dropped {len(selected) - len(inside)} linked entities with coordinates outside the region", flush=True)
        selected = inside
    return {iri(subject) for subject in selected}


HELPER_NODE = re.compile(r"__\d+$")


def select_world(data):
    """Every entity with a short abstract or a DBpedia ontology type, except helper nodes."""
    selected = set()
    for line in triples(data / "short_abstracts_en.ttl"):
        if line.startswith(b"<" + DBR.encode()):
            selected.add(iri(line))
    print(f"{len(selected):,} entities with an abstract", flush=True)
    for line in triples(data / "instance_types_en.ttl"):
        subject, _, obj = line.split(b" ", 2)
        if subject.startswith(b"<" + DBR.encode()) and obj.startswith(b"<" + DBO.encode()):
            selected.add(iri(subject))
    print(f"{len(selected):,} with an abstract or a type", flush=True)
    helpers = {entity for entity in selected if HELPER_NODE.search(entity)}
    print(f"{len(helpers):,} helper nodes left out", flush=True)
    return selected - helpers


def coordinates(data, entities):
    """First latitude and longitude of each entity that has them."""
    lat, long_ = {}, {}
    for line in triples(data / "geo_coordinates_mappingbased_en.ttl"):
        subject, predicate, obj = line.split(b" ", 2)
        if predicate in (LAT, LONG):
            entity = iri(subject)
            if entity in entities:
                (lat if predicate == LAT else long_).setdefault(entity, float(obj.split(b'"')[1]))
    return lat, long_


def select_neighbours(data, core, hubs, min_core_links=MIN_CORE_LINKS):
    """Entities outside the core linked by a place relation to at least two core entities."""
    links = defaultdict(set)
    for line in triples(data / "mappingbased_objects_en.ttl"):
        subject, predicate, obj = line.split(b" ", 2)
        if not obj.startswith(b"<"):
            continue
        relation = iri(predicate)
        if relation not in PLACE_RELATIONS:
            continue
        source, target = iri(subject), iri(obj)
        if source in core and target not in core:
            other, inner = target, source
        elif target in core and source not in core:
            other, inner = source, target
        else:
            continue
        if other.startswith(DBR) and other not in hubs:
            links[other].add(inner)
    return {entity for entity, inner in links.items() if len(inner) >= min_core_links}


def collect(data, entities):
    kinds = defaultdict(list)
    for line in triples(data / "mappingbased_objects_en.ttl"):
        subject, predicate, obj = line.split(b" ", 2)
        if predicate == DBO_TYPE and obj.startswith(b"<"):
            entity = iri(subject)
            if entity in entities:
                kinds[entity].append(iri(obj))

    # Classes are ordered by how many DBpedia entities have them: a superclass always
    # has at least as many instances as its subclass, so rarer means more specific.
    types = defaultdict(list)
    class_count = Counter()
    for name in ("instance_types_en.ttl", "instance_types_transitive_en.ttl"):
        for line in triples(data / name):
            subject, _, obj = line.split(b" ", 2)
            cls = iri(obj)
            local = cls[len(DBO):]
            if not (cls.startswith(DBO) and local and "%" not in local and "/" not in local):
                continue
            class_count[cls] += 1
            entity = iri(subject)
            if entity in entities and cls not in types[entity]:
                types[entity].append(cls)

    literals = defaultdict(lambda: defaultdict(list))
    for line in triples(data / "mappingbased_literals_en.ttl"):
        match = LITERAL.match(line)
        if not match:
            continue
        entity = match.group(1).decode("utf-8")
        predicate = match.group(2).decode("utf-8")
        if entity in entities and predicate in LITERAL_PREDICATES:
            literals[entity][predicate].append(match.group(3).decode("utf-8", "replace"))

    abstracts = {}
    for line in triples(data / "short_abstracts_en.ttl"):
        match = LITERAL.match(line)
        if match:
            entity = match.group(1).decode("utf-8")
            if entity in entities:
                abstracts[entity] = json.loads(b'"' + match.group(3) + b'"')
    return kinds, types, class_count, literals, abstracts


def first_literal(values, *predicates):
    for predicate in predicates:
        if values.get(DBO + predicate):
            return values[DBO + predicate][0]
    return None


def serialize(entity, kinds, types, literals, abstracts, class_count):
    ordered = sorted(types[entity], key=lambda cls: (class_count[cls], cls))
    type_names = [class_words(cls) for cls in ordered]
    lines = [f"Name: {resource_name(entity)}"]
    if type_names:                               # every US and European entity has a type
        lines.append(f"Type: {', '.join(type_names)}")

    known = {name.lower() for name in type_names}
    kind = [resource_name(uri) for uri in kinds.get(entity, []) if uri.startswith(DBR)]
    kind = [name for name in dict.fromkeys(kind) if name.lower() not in known]
    if kind:
        lines.append(f"Kind: {', '.join(kind)}")

    values = literals.get(entity, {})
    population = number(first_literal(values, "populationTotal") or "")
    if population is not None:
        lines.append(f"Population: {int(population)}")
    elevation = number(first_literal(values, "elevation") or "")
    if elevation is not None:
        lines.append(f"Elevation: {round(elevation)} m")
    area = number(first_literal(values, "areaTotal") or "")
    if area is not None:
        lines.append(f"Area: {area / 1e6:.1f} km²")
    founded = first_literal(values, "foundingYear", "foundingDate")
    if founded and re.match(r"\d{4}", founded):
        lines.append(f"Established: {founded[:4]}")
    if entity in abstracts:
        description = first_sentences(abstracts[entity])
        if description:
            lines.append(f"Description: {description}")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, default=Path("data/dbpedia"))
    parser.add_argument("--out", type=Path, default=Path("ignore/embeddings/qwen3-0.6b_usa_geo/entities.parquet"))
    parser.add_argument("--neighbours-of", type=Path,
                        help="entities.parquet of the core set; select its outside neighbours instead.")
    parser.add_argument("--region", choices=REGIONS, default="usa")
    parser.add_argument("--include-ungrounded", action="store_true",
                        help="Include region entities without explicit lat/long coordinates in the core set.")
    parser.add_argument("--min-core-links", type=int, default=MIN_CORE_LINKS,
                        help="Minimum directed links to the core set required for outside neighbours.")
    args = parser.parse_args()
    region = REGIONS[args.region]

    if args.neighbours_of:
        core = set(pd.read_parquet(args.neighbours_of)["entity"])
        entities = select_neighbours(args.data, core, region["hubs"], min_core_links=args.min_core_links)
        print(f"Selected {len(entities)} neighbours of {len(core)} core entities", flush=True)
    elif args.region == "world":
        entities = select_world(args.data)
        print(f"Selected {len(entities):,} entities", flush=True)
    else:
        entities = select_entities(args.data, region, include_ungrounded=args.include_ungrounded)
        print(f"Selected {len(entities)} entities", flush=True)
    kinds, types, class_count, literals, abstracts = collect(args.data, entities)

    rows = []
    for entity in sorted(entities):
        text = serialize(entity, kinds, types, literals, abstracts, class_count)
        rows.append({
            "entity": entity,
            "text": text,
            "text_sha1": hashlib.sha1(text.encode("utf-8")).hexdigest(),
        })
    frame = pd.DataFrame(rows)
    frame.insert(0, "row", range(len(frame)))
    if args.region == "world":
        lat, long_ = coordinates(args.data, entities)
        frame["latitude"] = frame.entity.map(lat).astype("float64")
        frame["longitude"] = frame.entity.map(long_).astype("float64")
        print(f"{frame.latitude.notna().sum():,} entities have coordinates", flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(args.out, index=False)

    fields = Counter(line.split(":", 1)[0] for text in frame["text"] for line in text.split("\n"))
    print(f"Wrote {len(frame)} texts to {args.out}")
    print("Field coverage:", dict(fields))
    print("Serialization:", SERIALIZATION_VERSION)


if __name__ == "__main__":
    main()
