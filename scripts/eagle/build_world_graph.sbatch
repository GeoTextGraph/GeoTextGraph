#!/usr/bin/env bash
# Build the world link graph and its validation/test split (src/geotextgraph/data/world_graph.py).
#SBATCH --job-name=gtg-world-graph
#SBATCH --account=pl1200-01
#SBATCH --partition=standard
#SBATCH --cpus-per-task=4
#SBATCH --mem=96G
#SBATCH --time=03:00:00
#SBATCH --output=%x-%j.out
set -euo pipefail
GTG_DIR=${GTG_DIR:-$HOME/pl1200-01/project_data/$USER/geotextgraph}
cd "$GTG_DIR"
export PYTHONPATH="$GTG_DIR/code/src"
echo "$(date +%T) start on $(hostname)"
.venv/bin/python -m geotextgraph.data.world_graph --data data/dbpedia \
    --embeddings embeddings/qwen3-0.6b_world --out graph/world
echo "$(date +%T) done"
