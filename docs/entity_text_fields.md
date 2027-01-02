# Entity text fields for Qwen embedding

This document lists the fields embedded for each entity and how each field is converted to text. It describes the chosen **rich serialization without coordinates** (`rich-no-coordinates-v1`), used with Qwen3-Embedding-0.6B.

The texts are built by `src/geotextgraph/data/entity_texts.py` and embedded by `src/geotextgraph/embed/qwen.py`.

## Entity set

The set contains the **68,808** DBpedia 2016-04 English entities that meet both conditions:

- `dbo:country` points to `dbr:United_States` in `mappingbased_objects_en.ttl`.
- Both `geo:lat` and `geo:long` exist in `geo_coordinates_mappingbased_en.ttl`.

Coordinates are used only to select entities. They are not embedded.

Places without a `dbo:country` statement are not included, even if they are in the United States. For example, `Springfield,_Illinois` and `Golden_Gate_Bridge` are not in the set.

## Source files

All files are DBpedia 2016-04 English dumps in `data/dbpedia/`:

| File | Used for |
| --- | --- |
| `geo_coordinates_mappingbased_en.ttl` | Entity selection only |
| `mappingbased_objects_en.ttl` | Entity selection and `Kind` |
| `instance_types_en.ttl`, `instance_types_transitive_en.ttl` | `Type` |
| `mappingbased_literals_en.ttl` | `Population`, `Elevation`, `Area`, `Established` |
| `short_abstracts_en.ttl` | `Description` |

`downloads.dbpedia.org` was unreachable on 2026-12-12. `mappingbased_literals_en.ttl.bz2` and `short_abstracts_en.ttl.bz2` were downloaded from the Internet Archive's January 2025 snapshot of `https://downloads.dbpedia.org/2016-04/core-i18n/en/`. Both archives passed `bzip2 -t`.

## Embedded fields

Fields appear in the order below. A field with no value for an entity is omitted, including its label.

| # | Field | Source | Conversion to text | Entities with the field |
| --- | --- | --- | --- | --- |
| 1 | `Name` | Entity IRI, after `http://dbpedia.org/resource/` | Percent-decode, then replace `_` with a space. Keep commas and parenthesized disambiguation, e.g. `Fairview Park, Ohio`. | 68,808 (100%) |
| 2 | `Type` | Most specific class from `instance_types_en.ttl`, followed by its superclasses from `instance_types_transitive_en.ttl` | Keep only `http://dbpedia.org/ontology/` classes. Order from most specific to most general and remove duplicates. Split CamelCase into words, capitalizing only the first, e.g. `PopulatedPlace` becomes `Populated place`. Join with `, `. | 68,808 (100%) |
| 3 | `Kind` | `dbo:type` in `mappingbased_objects_en.ttl` | Object IRI converted like `Name`, e.g. `Unincorporated area`. Multiple values joined with `, `. Omitted when it repeats a `Type` value. | 48,784 (70.9%) |
| 4 | `Population` | `dbo:populationTotal` | Integer without separators, e.g. `16826`. | 39,193 (57.0%) |
| 5 | `Elevation` | `dbo:elevation`, stored in metres | Rounded to whole metres, with unit: `228 m`. | 54,553 (79.3%) |
| 6 | `Area` | `dbo:areaTotal`, stored in square metres | Converted to square kilometres, rounded to one decimal place, with unit: `12.1 km²`. | 36,816 (53.5%) |
| 7 | `Established` | `dbo:foundingYear`, otherwise the year of `dbo:foundingDate` | Year only, e.g. `1894`. | 5,437 (7.9%) |
| 8 | `Description` | `rdfs:comment` in `short_abstracts_en.ttl` | First two sentences of the English short abstract, with coordinate strings such as `41°26′N 81°51′W` removed. | 68,760 (99.9%) |

Fields 4–7 come from `mappingbased_literals_en.ttl`.

Details of the conversion:

- **Type order.** Classes are ordered by how many DBpedia entities have them, from fewest to most. A superclass always has at least as many instances as its subclasses, so this puts the most specific class first.
- **Multiple literal values.** Elevation and area often have two values that differ only by unit conversion, such as `228.0` and `227.9904`. The first value in the file is used.
- **Sentences.** A sentence ends at `.`, `!` or `?` followed by a capital letter. Common abbreviations such as `St.`, `Mt.` and `U.S.` do not end a sentence. Sentences joined without a space, such as `census.William`, are split.
- **Coordinates in abstracts.** 355 abstracts contained coordinate strings, which were removed.

## Serialization

Each entity is written as one line per present field, in the fixed order above, joined with a single newline and no trailing newline:

```text
Name: <name>
Type: <type 1>, <type 2>, ...
Kind: <kind>
Population: <integer>
Elevation: <metres> m
Area: <km²> km²
Established: <year>
Description: <first two sentences of the short abstract>
```

No instruction prefix is added: Qwen3-Embedding uses instructions only on queries, and these texts are documents.

The maximum length is **192 tokens**. With the Qwen tokenizer, texts have a median of about 90 tokens and a 99th percentile of about 170 tokens. In the final run, 48 texts (0.07%) exceeded the limit. Because `Description` is the last field, truncation shortens only the description.

## Examples

All examples are generated texts from the set.

```text
Name: Fairview Park, Ohio
Type: City, Settlement, Populated place, Location, Place
Population: 16826
Elevation: 228 m
Area: 12.1 km²
Description: Fairview Park is a city in Cuyahoga County, Ohio, United States. It borders Cleveland to the east, Westlake and North Olmsted to the west, Rocky River to the north and Brook Park to the south.
```

```text
Name: Hemet High School
Type: School, Educational institution, Organisation, Agent
Kind: State school
Established: 1894
Description: Hemet High School is a public high school of approximately 2,500 students located in East Hemet, California and is part of the Hemet Unified School District. Hemet High is accredited by the WASC Accrediting Commission for Schools.
```

```text
Name: Cavendish, Vermont
Type: Town, Settlement, Populated place, Location, Place
Kind: New England town
Population: 1367
Elevation: 310 m
Area: 102.8 km²
Description: Cavendish is a town in Windsor County, Vermont, United States. The town was named after William Cavendish, 4th Duke of Devonshire.
```

```text
Name: Burnt Factory, Virginia
Type: Settlement, Populated place, Location, Place
Kind: Unincorporated area
Description: Burnt Factory is an unincorporated community in Frederick County, Virginia, USA. Burnt Factory lies to the northeast of Winchester along Opequon Creek.
```

As a Python string, each text is the fields joined with `\n`:

```python
"Name: Fairview Park, Ohio\nType: City, Settlement, Populated place, Location, Place\nPopulation: 16826\nElevation: 228 m\nArea: 12.1 km²\nDescription: Fairview Park is a city in ..."
```

## Most specific types in the set

| Type | Entities |
| --- | --- |
| Settlement | 31,445 |
| Town | 16,316 |
| City | 9,129 |
| School | 3,362 |
| Village | 2,867 |
| Television station | 1,654 |
| Lake | 1,261 |
| University | 781 |
| Protected area | 556 |
| Historic building | 479 |

## Data not embedded

| Data | Source | Reason |
| --- | --- | --- |
| Coordinates and any other exact position values | `geo_coordinates_mappingbased_en.ttl`, coordinate strings in abstracts | Excluded by choice. Coordinates select the entity set only. |
| Postal codes, area codes, street addresses and UTC offsets | `mappingbased_literals_en.ttl` | They encode position. |
| Entity-to-entity location links, such as `isPartOf`, `state`, `city`, `country` and `location` | `mappingbased_objects_en.ttl` | These form the graph used by the graph transformer and the link-prediction targets. |
| Other literals, such as population density, land and water area, number of students and mottos | `mappingbased_literals_en.ttl` | Derived from embedded values, or present for few entities. |
| Wikipedia categories | `article_categories_en.ttl` | They mostly repeat location and state names. |
| `owl:Thing`, schema.org, Wikidata and DUL classes | `instance_types_transitive_en.ttl` | They repeat DBpedia ontology classes or carry no information, such as `owl:Thing` or Wikidata identifiers. |
| Homepages and raw infobox properties | `mappingbased_objects_en.ttl`, `infobox_properties_en.ttl` | Noisy and inconsistent. |
| Long abstracts | `long_abstracts_en.ttl` | Too long for the token limit; the short abstract carries the main description. |

## Location information that remains

The text has no coordinates, but some location context remains:

- Names often include the state or county from Wikipedia titles, such as `Fairview Park, Ohio`.
- Short abstracts usually name the county, state and country, and sometimes neighbouring places, such as "a city in Cuyahoga County, Ohio, United States. It borders Cleveland to the east".
- Elevation describes terrain, not position.

Because abstracts state facts that link prediction tries to predict, such as `isPartOf` and `state`, these embeddings should be used for classification, similarity and retrieval. They should not be used to evaluate link prediction on location relations.

## Output

The run directory `ignore/embeddings/qwen3-0.6b_usa_geo/` is ignored by git and contains:

| File | Content |
| --- | --- |
| `entities.parquet` | `row`, `entity` IRI, `text` and `text_sha1` for each entity |
| `embeddings.npy` | float32 array of shape (68,808, 1,024). Row `i` belongs to `entities.parquet` row `i`. Raw last-token vectors, not normalized. |
| `meta.json` | Model, precision, pooling, maximum length, truncation count, serialization version and run time |
| `parts/` | Chunks of 2,048 rows written during the run, so an interrupted run resumes |
