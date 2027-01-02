"""Classify the DBpedia ontology type of world entities from their vectors.

The same MLP and training as src/geotextgraph/evaluate/location.py (LayerNorm, two hidden
layers of 512 with GELU and dropout, AdamW, cosine schedule, epoch chosen on validation),
with one output per type and cross-entropy loss instead of a point on the sphere. Train on
training entities that have a type, select the epoch on the held-out validation entities of
src/geotextgraph/data/world_graph.py by macro F1, report on the held-out test entities.

Labels come from the Type line of each entity text (data/entity_texts.py), which lists the
entity's DBpedia ontology classes from the most specific to the most general. Entities
without a Type line are left out. Levels:
    top       the most general class, e.g. Agent, Place, Work, Species (25 classes)
    specific  the most specific class with at least --min-count training entities; an entity
              whose classes are all rarer gets its most general class

The Type line is part of the text Qwen embeds, so high scores show that the vectors keep the
type, not that the model infers it from other fields.

Feature sets are those of location_world.py. The majority class is the reference.

Usage on Eagle (from geotextgraph/):
    .venv/bin/python -m geotextgraph.evaluate.entity_type_world
    .venv/bin/python -m geotextgraph.evaluate.entity_type_world --features qwen --levels top
"""

import argparse
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
from torch import nn

from geotextgraph.evaluate.location import mlp
from geotextgraph.evaluate.location_world import DEFAULT_FEATURES, FEATURES

LEVELS = ("top", "specific")
TYPE_PREFIX = "Type: "


def read_types(path):
    """DBpedia classes of each entity from its text, most specific first; [] without a type."""
    types = []
    for batch in pq.ParquetFile(path).iter_batches(batch_size=200_000, columns=["text"]):
        for text in batch.column(0).to_pylist():
            line = next((line for line in text.split("\n") if line.startswith(TYPE_PREFIX)), None)
            types.append(line[len(TYPE_PREFIX):].split(", ") if line else [])
    return types


def label_names(types, train_rows, level, min_count):
    """One class name per entity at the given level; None for entities without a type."""
    if level == "top":
        return [classes[-1] if classes else None for classes in types]
    count = Counter(cls for row in train_rows for cls in types[row])
    return [next((cls for cls in classes if count[cls] >= min_count), classes[-1]) if classes else None
            for classes in types]


def scores(logits, target, num_classes):
    """Accuracy, top-5 accuracy, macro and weighted F1 and multi-class MCC, plus per-class values."""
    predicted = logits.argmax(1)
    confusion = torch.bincount(target * num_classes + predicted, minlength=num_classes ** 2)
    confusion = confusion.view(num_classes, num_classes).double()
    hits, support, predicted_count = confusion.diag(), confusion.sum(1), confusion.sum(0)
    precision = hits / predicted_count.clamp_min(1)
    recall = hits / support.clamp_min(1)
    f1 = 2 * precision * recall / (precision + recall).clamp_min(1e-12)
    total, correct = confusion.sum(), hits.sum()
    mcc = (correct * total - (predicted_count * support).sum()) / torch.sqrt(
        (total ** 2 - (predicted_count ** 2).sum()) * (total ** 2 - (support ** 2).sum())).clamp_min(1e-12)
    present = support > 0
    top5 = logits.topk(min(5, num_classes), dim=1).indices
    summary = {
        "entities": int(total.item()),
        "accuracy": (correct / total).item(),
        "top5_accuracy": (top5 == target[:, None]).any(1).double().mean().item(),
        "macro_f1": f1[present].mean().item(),     # over the classes present in this split
        "weighted_f1": ((f1 * support).sum() / total).item(),
        "mcc": mcc.item(),
    }
    per_class = [{"support": int(s), "precision": p, "recall": r, "f1": f}
                 for s, p, r, f in zip(support.tolist(), precision.tolist(), recall.tolist(), f1.tolist())]
    return summary, per_class


def predict(model, x):
    with torch.no_grad():
        return torch.cat([model(x[i:i + 65536]) for i in range(0, len(x), 65536)])


def mean_std(runs):
    """Mean and standard deviation of each metric over runs, as the paper's mean ± std tables."""
    keys = [k for k in runs[0] if k != "entities"]
    return ({k: float(np.mean([r[k] for r in runs])) for k in keys} | {"entities": runs[0]["entities"]},
            {k: float(np.std([r[k] for r in runs])) for k in keys})


def train(x, y, split, num_classes, args, log, seed):
    device = x.device
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    model = mlp(x.shape[1], args.hidden, args.dropout, num_classes).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs)
    train_ids, valid_ids = split["train"].to(device), split["valid"].to(device)
    best, best_state = -1.0, None
    for epoch in range(1, args.epochs + 1):
        model.train()
        order = train_ids[torch.randperm(len(train_ids), device=device)]
        for start in range(0, len(order), args.batch_size):
            batch = order[start:start + args.batch_size]
            loss = nn.functional.cross_entropy(model(x[batch]), y[batch])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        schedule.step()
        model.eval()
        valid, _ = scores(predict(model, x[valid_ids]), y[valid_ids], num_classes)
        if valid["macro_f1"] > best:
            best, best_state = valid["macro_f1"], {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if epoch % 5 == 0 or epoch == 1:
            log(f"  epoch {epoch:3d} train loss {loss.item():.4f}, valid accuracy {valid['accuracy']:.4f}, "
                f"macro F1 {valid['macro_f1']:.4f}")
    model.load_state_dict(best_state)
    model.eval()
    return model


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--graph", type=Path, default=Path("graph/world"))
    parser.add_argument("--entities", type=Path, default=Path("embeddings/qwen3-0.6b_world/entities.parquet"))
    parser.add_argument("--features", nargs="+", default=DEFAULT_FEATURES, choices=list(FEATURES))
    parser.add_argument("--levels", nargs="+", default=list(LEVELS), choices=LEVELS)
    parser.add_argument("--min-count", type=int, default=1000,
                        help="training entities a class needs to be its own label at the specific level")
    parser.add_argument("--max-train", type=int, default=1_000_000,
                        help="random sample of typed training entities (0 = all of them)")
    parser.add_argument("--out", type=Path, default=Path("runs/world_entity_type"))
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--hidden", type=int, default=512)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--seeds", type=int, default=3, help="runs with seeds --seed, --seed + 1, ...; reported as mean ± std")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    log_path = args.out / "train.log"

    def log(message):
        line = f"[{datetime.now():%m-%d %H:%M:%S}] {message}"
        print(line, flush=True)
        with open(log_path, "a", encoding="utf-8") as stream:
            stream.write(line + "\n")

    nodes = pd.read_parquet(args.graph / "nodes.parquet", columns=["node", "entity", "split"])
    entities = pd.read_parquet(args.entities, columns=["entity"])
    assert (nodes.node.to_numpy() == np.arange(len(nodes))).all() and (nodes.entity.values == entities.entity.values).all()
    types = read_types(args.entities)
    typed = np.array([len(classes) > 0 for classes in types])
    split_of = nodes.split.to_numpy()
    rng = np.random.default_rng(args.seed)
    train_rows = np.flatnonzero(typed & (split_of == "train"))
    log(f"{typed.sum():,} of {len(types):,} entities have a type; {len(train_rows):,} of them are training entities")
    if args.max_train and len(train_rows) > args.max_train:
        train_rows = np.sort(rng.choice(train_rows, args.max_train, replace=False))
    rows = np.sort(np.concatenate([train_rows, np.flatnonzero(typed & (split_of != "train"))]))
    split = {name: torch.from_numpy(np.flatnonzero(split_of[rows] == name)) for name in ("train", "valid", "test")}
    log("entities used: " + ", ".join(f"{k} {len(v):,}" for k, v in split.items()))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    labels = {}
    for level in args.levels:
        names = np.array(label_names(types, train_rows, level, args.min_count), dtype=object)[rows]
        classes = [name for name, _ in Counter(names[split["train"].numpy()]).most_common()]
        index = {name: i for i, name in enumerate(classes)}
        y = torch.tensor([index.get(name, -1) for name in names])
        unseen = int((y < 0).sum())
        if unseen:
            log(f"{level}: {unseen} validation/test entities have a class without training entities; left out")
        labels[level] = (classes, y)
        log(f"{level}: {len(classes)} classes; largest {classes[0]!r} "
            f"({(y[split['train']] == 0).double().mean().item():.1%} of training entities)")

    results = {level: {"classes": labels[level][0]} for level in args.levels}
    predictions = nodes.loc[rows, ["node", "entity", "split"]].reset_index(drop=True)
    keep_rows = (predictions.split != "train").to_numpy()
    for level in args.levels:
        classes, y = labels[level]
        predictions[f"{level}_true"] = [classes[i] if i >= 0 else None for i in y.tolist()]
        # Classes are sorted by training frequency, so this ranks the most common classes first.
        by_frequency = -torch.arange(len(classes), dtype=torch.float32)
        results[level]["majority"] = {}
        for part in ("valid", "test"):
            ids = split[part][y[split[part]] >= 0]
            majority = by_frequency.expand(len(ids), -1)
            results[level]["majority"][part] = scores(majority, y[ids], len(classes))[0]
        log(f"{level} majority baseline test accuracy {results[level]['majority']['test']['accuracy']:.4f}")

    for name in args.features:
        x = torch.from_numpy(np.load(FEATURES[name], mmap_mode="r")[rows].astype(np.float32)).to(device)
        for level in args.levels:
            classes, y_all = labels[level]
            y = y_all.clamp_min(0).to(device)       # left-out entities are never trained or scored
            part_ids = {part: ids[y_all[ids] >= 0] for part, ids in split.items()}
            runs = []
            for run, seed in enumerate(range(args.seed, args.seed + args.seeds)):
                log(f"{name} / {level}: training on {tuple(x.shape)}, {len(classes)} classes, seed {seed} ({device.type})")
                model = train(x, y, part_ids, len(classes), args, log, seed)
                logits = predict(model, x)
                summaries = {"seed": seed}
                for part in ("valid", "test"):
                    ids = part_ids[part].to(device)
                    summaries[part], per_class = scores(logits[ids], y[ids], len(classes))
                    log(f"{name} / {level} {part} (seed {seed}): "
                        + json.dumps({k: round(v, 4) for k, v in summaries[part].items()}))
                runs.append(summaries)
                if run == 0:               # per-class values, predictions and weights of the first seed
                    first_per_class = {cls: values for cls, values in zip(classes, per_class) if values["support"]}
                    predicted = logits.argmax(1).cpu().numpy()
                    predictions[f"{level}_{name}"] = [classes[i] for i in predicted]
                    torch.save({"state_dict": model.state_dict(), "classes": classes}, args.out / f"{name}_{level}.pt")
            results[level][name] = {"runs": runs, "test_per_class": first_per_class}
            for part in ("valid", "test"):
                results[level][name][part], results[level][name][f"{part}_std"] = mean_std([r[part] for r in runs])
            if args.seeds > 1:
                mean, std = results[level][name]["test"], results[level][name]["test_std"]
                log(f"{name} / {level} test over {args.seeds} seeds: " + "  ".join(
                    f"{k} {mean[k]:.4f}±{std[k]:.4f}" for k in ("accuracy", "macro_f1", "mcc")))
        del x

    predictions[keep_rows].to_parquet(args.out / "predictions.parquet", index=False)
    results["args"] = {k: str(v) for k, v in vars(args).items()}
    results["created"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    (args.out / "results.json").write_text(json.dumps(results, indent=2))
    log(f"saved {args.out / 'results.json'} and predictions.parquet (valid and test entities)")


if __name__ == "__main__":
    main()
