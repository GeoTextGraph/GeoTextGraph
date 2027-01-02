#!/usr/bin/env bash
# Entity type classifier on the world vectors (src/geotextgraph/evaluate/entity_type_world.py).
# Extra arguments are passed on, e.g.:
#   sbatch -D logs code/scripts/eagle/entity_type_world.sbatch
#   sbatch -D logs code/scripts/eagle/entity_type_world.sbatch --features qwen qwen_gnn --levels top
#SBATCH --job-name=gtg-world-type
#SBATCH --account=pl1200-01
#SBATCH --partition=proxima-cpu
#SBATCH --cpus-per-task=32
#SBATCH --mem=96G
#SBATCH --time=08:00:00
#SBATCH --output=%x-%j.out
set -euo pipefail
GTG_DIR=${GTG_DIR:-$HOME/pl1200-01/project_data/$USER/geotextgraph}
cd "$GTG_DIR"
export PYTHONPATH="$GTG_DIR/code/src"
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
echo "$(date +%T) job $SLURM_JOB_ID on $(hostname)"
.venv/bin/python -m geotextgraph.evaluate.entity_type_world "$@"
echo "$(date +%T) done"
