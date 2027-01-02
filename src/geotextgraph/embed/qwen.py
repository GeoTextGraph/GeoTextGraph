"""Embed entity texts with a frozen Qwen3-Embedding-0.6B model.

Run from the repository root after data/entity_texts.py:
    python -m geotextgraph.embed.qwen

Vectors are written in chunks, so an interrupted run resumes where it stopped.
Outputs in the run directory:
    embeddings.npy   float32 [rows, 1024], raw last-token vectors (not normalized)
    entities.parquet row -> entity IRI, text, text hash (written by the build step)
    meta.json        model and serialization settings
"""
import argparse
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path

os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("TRANSFORMERS_NO_TF", "1")

import numpy as np
import pandas as pd
import torch
from sentence_transformers import SentenceTransformer
from sentence_transformers.models import Normalize

MODEL = "Qwen/Qwen3-Embedding-0.6B"


def resolve_device_and_dtype(device_arg, precision_arg):
    if device_arg == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = device_arg
    if device == "cpu":
        return "cpu", torch.float32, "fp32"
    if precision_arg == "auto":
        # Qwen activations can overflow in fp16, so GPUs without bf16 (T4, P100) use fp32.
        if torch.cuda.is_bf16_supported():
            return "cuda", torch.bfloat16, "bf16"
        return "cuda", torch.float32, "fp32"
    mapping = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}
    return "cuda", mapping[precision_arg], precision_arg


def load_model(max_length, device, dtype):
    try:
        model = SentenceTransformer(MODEL, device=device, model_kwargs={"torch_dtype": dtype})
    except TypeError:
        model = SentenceTransformer(MODEL, device=device, model_kwargs={"dtype": dtype})
    model.max_seq_length = max_length
    # Keep raw vectors; normalization is applied later if an experiment needs it.
    for index in reversed(range(len(model))):
        if isinstance(model[index], Normalize):
            del model[index]
    return model


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run-dir", type=Path, default=Path("ignore/embeddings/qwen3-0.6b_usa_geo"))
    parser.add_argument("--max-length", type=int, default=192)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--chunk-size", type=int, default=2048)
    parser.add_argument("--limit", type=int, help="Embed only the first N rows (smoke test).")
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--precision", choices=("auto", "fp32", "fp16", "bf16"), default="auto")
    args = parser.parse_args()

    device, dtype, prec_name = resolve_device_and_dtype(args.device, args.precision)
    frame = pd.read_parquet(args.run_dir / "entities.parquet")
    if args.limit:
        frame = frame.iloc[:args.limit]
    texts = frame["text"].tolist()
    # One parts folder per precision, so a resumed run never mixes fp32 and bf16 vectors.
    parts_name = "parts" if prec_name == "fp32" else f"parts_{prec_name}"
    parts_dir = args.run_dir / (parts_name if not args.limit else f"{parts_name}_limit_{args.limit}")
    parts_dir.mkdir(parents=True, exist_ok=True)

    started = time.perf_counter()
    model = load_model(args.max_length, device, dtype)
    print(f"Loaded {MODEL} on {device} ({prec_name}) in {time.perf_counter() - started:.0f}s; modules: "
          f"{[type(m).__name__ for m in model]}", flush=True)
    token_counts = [len(ids) for ids in model.tokenizer(texts, add_special_tokens=True)["input_ids"]]
    truncated = sum(count > args.max_length for count in token_counts)

    chunks = range(0, len(texts), args.chunk_size)
    done = 0
    run_start = time.perf_counter()
    for number, start in enumerate(chunks):
        path = parts_dir / f"part_{number:05d}.npy"
        end = min(start + args.chunk_size, len(texts))
        if path.exists():
            continue
        chunk_start = time.perf_counter()
        vectors = model.encode(
            texts[start:end],
            batch_size=args.batch_size,
            convert_to_numpy=True,
            normalize_embeddings=False,
            show_progress_bar=False,
        ).astype(np.float32)
        if not np.isfinite(vectors).all():
            raise FloatingPointError(f"non-finite vectors in rows {start}-{end - 1} ({prec_name}); try --precision fp32")
        np.save(path, vectors)
        done += end - start
        elapsed = time.perf_counter() - run_start
        rate = done / elapsed
        remaining = sum(1 for n, s in enumerate(chunks) if not (parts_dir / f"part_{n:05d}.npy").exists())
        left = remaining * args.chunk_size / rate if rate else 0
        print(f"[{datetime.now():%H:%M:%S}] chunk {number + 1}/{len(chunks)} rows {start}-{end - 1} "
              f"{(end - start) / (time.perf_counter() - chunk_start):.1f} rows/s, "
              f"ETA {left / 3600:.1f} h", flush=True)

    vectors = np.concatenate([np.load(parts_dir / f"part_{n:05d}.npy") for n in range(len(chunks))])
    assert vectors.shape == (len(texts), 1024), vectors.shape
    assert np.isfinite(vectors).all()
    out = args.run_dir / ("embeddings.npy" if not args.limit else f"embeddings_limit_{args.limit}.npy")
    np.save(out, vectors)

    meta = {
        "model": MODEL,
        "device": device,
        "precision": f"{prec_name} on {device}",
        "pooling": "last token",
        "normalized": False,
        "instruction_prefix": None,
        "max_length": args.max_length,
        "truncated_texts": truncated,
        "serialization": "rich-no-coordinates-v1, see docs/entity_text_fields.md",
        "rows": len(texts),
        "dimensions": int(vectors.shape[1]),
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "seconds": round(time.perf_counter() - started),
    }
    meta_path = args.run_dir / ("meta.json" if not args.limit else f"meta_limit_{args.limit}.json")
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Wrote {out} {vectors.shape} and {meta_path}")


if __name__ == "__main__":
    main()
