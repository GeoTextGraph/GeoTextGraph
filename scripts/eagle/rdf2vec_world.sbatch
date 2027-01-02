#!/usr/bin/env bash
# RDF2Vec / GeoRDF2Vec baselines on the world graph (src/geotextgraph/train/rdf2vec.py), with the
# DBpedia files of the paper's setup: instance types, transitive types, article and SKOS categories.
# Extra arguments are passed on, e.g.:
#   sbatch -D logs code/scripts/eagle/rdf2vec_world.sbatch --out runs/world_geordf2vec
#   sbatch -D logs code/scripts/eagle/rdf2vec_world.sbatch --no-geo --out runs/world_rdf2vec
#SBATCH --job-name=gtg-world-rdf2vec
#SBATCH --account=pl1200-01
#SBATCH --partition=proxima-cpu
#SBATCH --cpus-per-task=64
#SBATCH --mem=200G
#SBATCH --time=48:00:00
#SBATCH --output=%x-%j.out
set -euo pipefail
GTG_DIR=${GTG_DIR:-$HOME/pl1200-01/project_data/$USER/geotextgraph}
cd "$GTG_DIR"
export PYTHONPATH="$GTG_DIR/code/src"
echo "$(date +%T) job $SLURM_JOB_ID on $(hostname)"
DBP=data/dbpedia
.venv/bin/python -m geotextgraph.train.rdf2vec --graph graph/world \
    --entities embeddings/qwen3-0.6b_world/entities.parquet \
    --triples $DBP/instance_types_en.ttl $DBP/instance_types_transitive_en.ttl \
              $DBP/article_categories_en.ttl $DBP/skos_categories_en.ttl \
    --workers "$SLURM_CPUS_PER_TASK" "$@"
echo "$(date +%T) done"
