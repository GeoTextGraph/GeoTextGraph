#!/usr/bin/env bash
# Latitude/longitude regressor on the world vectors (src/train_location_regressor_world.py).
# Extra arguments are passed on, e.g.:
#   sbatch -D logs code/scripts/eagle/location_world.sbatch
#   sbatch -D logs code/scripts/eagle/location_world.sbatch --features qwen qwen_gnn
#SBATCH --job-name=gtg-world-location
#SBATCH --account=pl1200-01
#SBATCH --partition=proxima-cpu
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=%x-%j.out
set -euo pipefail
GTG_DIR=${GTG_DIR:-$HOME/pl1200-01/project_data/$USER/geotextgraph}
cd "$GTG_DIR"
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
echo "$(date +%T) job $SLURM_JOB_ID on $(hostname)"
.venv/bin/python code/src/train_location_regressor_world.py "$@"
echo "$(date +%T) done"
