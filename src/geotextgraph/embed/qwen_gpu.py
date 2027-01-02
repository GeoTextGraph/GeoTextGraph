"""Embed entity texts with Qwen3-Embedding-0.6B on GPUs, for millions of entities.

Gives the same kind of vectors as embed/qwen.py: raw last-token vectors, not normalized,
no instruction prefix. They are computed in bfloat16 on the GPU and stored as float32.

Rows are split into fixed parts that are saved one by one, so a stopped job resumes, and
several jobs (for example a Slurm array) can share the work:
    python -m geotextgraph.embed.qwen_gpu --run-dir DIR --model MODEL_DIR --task 0 --tasks 4
Each task takes the parts whose number modulo --tasks equals --task. The task that finishes
last joins all parts into DIR/embeddings.npy and writes DIR/meta.json.

--reference is an .npz file with `texts` and `vectors` embedded earlier. Before starting,
the task embeds those texts and stops if any vector differs (cosine similarity below 0.99).
"""
import argparse
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoModel, AutoTokenizer


def log(message):
    print(f"[{datetime.now():%H:%M:%S}] {message}", flush=True)


@torch.no_grad()
def embed(model, tokenizer, token_ids, budget, device):
    """Vectors for lists of token IDs, longest first, in batches of at most `budget` tokens with padding."""
    lengths = np.array([len(ids) for ids in token_ids])
    order = np.argsort(-lengths, kind="stable")
    result = np.empty((len(token_ids), model.config.hidden_size), dtype=np.float32)
    start = 0
    while start < len(order):
        rows = order[start:start + max(1, budget // int(lengths[order[start]]))]
        start += len(rows)
        # Padding goes on the right, where a causal model never looks, so no mask is needed.
        padded = torch.full((len(rows), int(lengths[rows[0]])), tokenizer.pad_token_id, dtype=torch.long)
        for i, row in enumerate(rows):
            padded[i, :lengths[row]] = torch.tensor(token_ids[row])
        hidden = model(input_ids=padded.to(device)).last_hidden_state
        last = torch.from_numpy(lengths[rows] - 1).to(device)
        result[rows] = hidden[torch.arange(len(rows), device=device), last].float().cpu().numpy()
    return result


def save_atomic(path, array):
    temporary = path.with_name(path.name + ".tmp.npy")
    np.save(temporary, array)
    os.replace(temporary, path)


def join_parts(args, parts, rows, token_counts_path, started):
    """Join all parts into embeddings.npy, once, by whichever task gets the lock."""
    try:
        lock = os.open(args.run_dir / "join.lock", os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        log("another task is joining the parts")
        return
    os.close(lock)
    log("joining parts into embeddings.npy")
    temporary = args.run_dir / "embeddings.tmp.npy"
    out = np.lib.format.open_memmap(temporary, mode="w+", dtype=np.float32, shape=(rows, 1024))
    for number, (start, end) in enumerate(parts):
        block = np.load(args.run_dir / "parts" / f"part_{number:05d}.npy")
        assert block.shape == (end - start, 1024) and np.isfinite(block).all(), number
        out[start:end] = block
    out.flush()
    del out
    os.replace(temporary, args.run_dir / "embeddings.npy")
    counts = np.load(token_counts_path)
    meta = {
        "model": "Qwen/Qwen3-Embedding-0.6B",
        "model_revision": args.revision,
        "precision": "float32 on CPU" if args.cpu else "bfloat16 on GPU, stored as float32",
        "pooling": "last token",
        "normalized": False,
        "instruction_prefix": None,
        "max_length": args.max_length,
        "truncated_texts": int((counts > args.max_length).sum()),
        "tokens": {"median": float(np.median(counts)), "mean": float(counts.mean()), "max": int(counts.max())},
        "serialization": "rich-no-coordinates-v1, see docs/entity_text_fields.md (Type omitted when empty)",
        "rows": rows,
        "dimensions": 1024,
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "seconds_last_task": round(time.time() - started),
    }
    (args.run_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    log(f"wrote embeddings.npy ({rows:,} x 1024) and meta.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run-dir", type=Path, required=True, help="Folder with entities.parquet")
    parser.add_argument("--model", required=True, help="Model folder or Hugging Face name")
    parser.add_argument("--revision", default="97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3", help="Recorded in meta.json")
    parser.add_argument("--max-length", type=int, default=32768)
    parser.add_argument("--batch-tokens", type=int, default=65536, help="Tokens per batch, including padding")
    parser.add_argument("--part-size", type=int, default=50000)
    parser.add_argument("--task", type=int, default=int(os.environ.get("SLURM_ARRAY_TASK_ID", 0)))
    parser.add_argument("--tasks", type=int, default=int(os.environ.get("SLURM_ARRAY_TASK_COUNT", 1)))
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--cpu", action="store_true", help="Run on the CPU in float32, for small tests")
    args = parser.parse_args()

    started = time.time()
    if args.cpu:
        device, dtype = torch.device("cpu"), torch.float32
    else:
        assert torch.cuda.is_available(), "no GPU visible"
        device, dtype = torch.device("cuda"), torch.bfloat16
    name = "CPU" if args.cpu else torch.cuda.get_device_name(device)
    log(f"task {args.task}/{args.tasks} on {name}, torch {torch.__version__}")
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModel.from_pretrained(args.model, dtype=dtype, attn_implementation="sdpa").to(device).eval()

    if args.reference:
        reference = np.load(args.reference)
        ids = tokenizer(list(reference["texts"]), truncation=True, max_length=args.max_length)["input_ids"]
        new = torch.from_numpy(embed(model, tokenizer, ids, args.batch_tokens, device))
        similarity = torch.nn.functional.cosine_similarity(new, torch.from_numpy(reference["vectors"]))
        log(f"check against {len(ids)} earlier vectors: cosine min {similarity.min():.5f}, mean {similarity.mean():.5f}")
        assert similarity.min() > 0.99, "vectors differ from the earlier ones"

    texts = pd.read_parquet(args.run_dir / "entities.parquet", columns=["text"])["text"]
    rows = len(texts)
    parts = [(start, min(start + args.part_size, rows)) for start in range(0, rows, args.part_size)]
    (args.run_dir / "parts").mkdir(exist_ok=True)
    counts_dir = args.run_dir / "token_counts"
    counts_dir.mkdir(exist_ok=True)
    mine = [n for n in range(len(parts)) if n % args.tasks == args.task]
    todo = [n for n in mine if not (args.run_dir / "parts" / f"part_{n:05d}.npy").exists()]
    log(f"{rows:,} texts in {len(parts)} parts; this task: {len(mine)} parts, {len(todo)} still to do")

    done_rows, run_started = 0, time.time()
    for position, number in enumerate(todo):
        start, end = parts[number]
        ids = tokenizer(texts.iloc[start:end].tolist(), truncation=True, max_length=args.max_length + 1)["input_ids"]
        counts = np.array([len(x) for x in ids])
        ids = [x[:args.max_length] for x in ids]
        vectors = embed(model, tokenizer, ids, args.batch_tokens, device)
        assert np.isfinite(vectors).all(), f"invalid numbers in part {number}"
        save_atomic(counts_dir / f"part_{number:05d}.npy", counts)
        save_atomic(args.run_dir / "parts" / f"part_{number:05d}.npy", vectors)
        done_rows += end - start
        rate = done_rows / (time.time() - run_started)
        left = sum(parts[n][1] - parts[n][0] for n in todo[position + 1:]) / rate
        log(f"part {number} ({position + 1}/{len(todo)}) done, {rate:,.0f} texts/s, "
            f"longest {counts.max()} tokens, about {left / 60:.0f} min left for this task")

    if all((args.run_dir / "parts" / f"part_{n:05d}.npy").exists() for n in range(len(parts))):
        all_counts = np.concatenate([np.load(counts_dir / f"part_{n:05d}.npy") for n in range(len(parts))])
        np.save(args.run_dir / "token_counts.npy", all_counts)
        join_parts(args, parts, rows, args.run_dir / "token_counts.npy", started)
    else:
        log("my parts are done; other tasks are still working")


if __name__ == "__main__":
    main()
