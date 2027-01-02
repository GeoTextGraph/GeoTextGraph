#!/usr/bin/env bash
# Train Qwen3-Embedding-0.6B (LoRA) and the graph transformer on the world graph
# (src/geotextgraph/train/qwen_gnn_world.py). Extra arguments are passed on, e.g.:
#   sbatch -D logs code/scripts/eagle/train_world.sbatch --out runs/world_qwen_gnn
#   sbatch -D logs --time=01:30:00 code/scripts/eagle/train_world.sbatch --out runs/world_benchmark --benchmark
# Submitting the same --out again continues from the last checkpoint.
#SBATCH --job-name=gtg-world-train
#SBATCH --account=pl1200-01
#SBATCH --partition=proxima
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=180G
#SBATCH --time=24:00:00
#SBATCH --output=%x-%j.out
set -euo pipefail
GTG_DIR=${GTG_DIR:-$HOME/pl1200-01/project_data/$USER/geotextgraph}
cd "$GTG_DIR"
export PYTHONPATH="$GTG_DIR/code/src"
export HF_HUB_OFFLINE=1 PYTORCH_ALLOC_CONF=expandable_segments:True
echo "$(date +%T) job $SLURM_JOB_ID on $(hostname)"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
.venv/bin/python -m geotextgraph.train.qwen_gnn_world --graph graph/world --embeddings embeddings/qwen3-0.6b_world \
    --model models/qwen/Qwen3-Embedding-0.6B "$@"
echo "$(date +%T) done"
