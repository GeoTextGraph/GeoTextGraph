#!/usr/bin/env bash
# Build the Qwen input texts for all DBpedia entities (src/geotextgraph/data/entity_texts.py --region world).
# Submit from the geotextgraph folder on Eagle, after copying the code to code/src:
#   sbatch -D logs ../code/scripts/eagle/build_world_texts.sbatch     (or: sbatch -D logs <this file>)
#SBATCH --job-name=gtg-world-texts
#SBATCH --account=pl1200-01
#SBATCH --partition=standard
#SBATCH --cpus-per-task=4
#SBATCH --mem=96G
#SBATCH --time=04:00:00
#SBATCH --output=%x-%j.out
set -euo pipefail
GTG_DIR=${GTG_DIR:-$HOME/pl1200-01/project_data/$USER/geotextgraph}
cd "$GTG_DIR"
export PYTHONPATH="$GTG_DIR/code/src"
echo "$(date +%T) start on $(hostname)"
.venv/bin/python -m geotextgraph.data.entity_texts --region world --data data/dbpedia \
    --out embeddings/qwen3-0.6b_world/entities.parquet
echo "$(date +%T) done"
