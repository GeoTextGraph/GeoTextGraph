#!/usr/bin/env bash
# Embed all world entity texts with Qwen3-Embedding-0.6B (src/geotextgraph/embed/qwen_gpu.py).
# Four array tasks share the parts, one H100 each; the last one joins them into
# embeddings/qwen3-0.6b_world/embeddings.npy. Resubmitting resumes from the saved parts.
#SBATCH --job-name=gtg-world-embed
#SBATCH --account=pl1200-01
#SBATCH --partition=proxima
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --array=0-3
#SBATCH --output=%x-%A_%a.out
set -euo pipefail
GTG_DIR=${GTG_DIR:-$HOME/pl1200-01/project_data/$USER/geotextgraph}
cd "$GTG_DIR"
export PYTHONPATH="$GTG_DIR/code/src"
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
echo "$(date +%T) task $SLURM_ARRAY_TASK_ID on $(hostname)"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
.venv/bin/python -m geotextgraph.embed.qwen_gpu --run-dir embeddings/qwen3-0.6b_world \
    --model models/qwen/Qwen3-Embedding-0.6B --reference code/reference_usa_256.npz
echo "$(date +%T) done"
