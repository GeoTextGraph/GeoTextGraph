"""Train an entity encoder on inductive link prediction over the place graph.

Qwen vectors stay frozen; the graph transformer, relation embeddings and ComplEx
decoder are trained. Each step hides a random 10% of the training core entities
from the message-passing graph and asks the model to recover their edges, which
mirrors evaluation, where validation and test entities have no edges at all.

A query is (new entity, relation, ?) or (?, relation, new entity). The known
endpoint is ranked against all nodes, with other true answers filtered out.

--no-graph trains the same architecture without message passing: the text-only
baseline.

Usage:
    python src/train_link_prediction.py --name transformer
    python src/train_link_prediction.py --name text --no-graph
"""

import argparse
import json
import math
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from build_graph import load_features
from models import ComplExDecoder, EntityGraphEncoder


def log(message, path):
    line = f"[{datetime.now():%H:%M:%S}] {message}"
    print(line, flush=True)
    with open(path, "a", encoding="utf-8") as stream:
        stream.write(line + "\n")


def make_queries(head, relation, tail, new):
    """Queries for edges with exactly one endpoint in the boolean node mask `new`."""
    head_new, tail_new = new[head], new[tail]
    keep = head_new ^ tail_new
    head, relation, tail, head_new = head[keep], relation[keep], tail[keep], head_new[keep]
    anchor = torch.where(head_new, head, tail)
    target = torch.where(head_new, tail, head)
    return anchor, relation, target, head_new


class Filter:
    """All true answers for (anchor, relation, direction) across every split."""

    def __init__(self, edges):
        self.answers = {}
        for column, anchor_col, target_col in ((True, "head", "tail"), (False, "tail", "head")):
            grouped = edges.groupby([anchor_col, "relation_id"])[target_col].apply(np.array)
            for (anchor, relation), targets in grouped.items():
                self.answers[(int(anchor), int(relation), column)] = targets

    def known(self, anchor, relation, predict_tail):
        return self.answers[(int(anchor), int(relation), bool(predict_tail))]


@torch.no_grad()
def evaluate(encoder, decoder, features, graph, split, filt, limit=None, batch=512):
    encoder.eval()
    decoder.eval()
    z = encoder(features, graph["train_edge_index"], graph["train_edge_type"])
    new = torch.zeros(graph["num_nodes"], dtype=torch.bool)
    new[graph[f"{split}_nodes"]] = True
    edge_index, edge_type = graph[f"{split}_edge_index"], graph[f"{split}_edge_type"]
    anchor, relation, target, predict_tail = make_queries(edge_index[0], edge_type, edge_index[1], new)
    if limit and len(anchor) > limit:
        pick = torch.randperm(len(anchor), generator=torch.Generator().manual_seed(0))[:limit]
        anchor, relation, target, predict_tail = anchor[pick], relation[pick], target[pick], predict_tail[pick]
    ranks = []
    for start in range(0, len(anchor), batch):
        part = slice(start, start + batch)
        scores = decoder.query(z[anchor[part]], relation[part], predict_tail[part]) @ z.T
        true_scores = scores[torch.arange(scores.shape[0]), target[part]].clone()
        for row, (a, r, p) in enumerate(zip(anchor[part], relation[part], predict_tail[part])):
            scores[row, torch.from_numpy(filt.known(a, r, p))] = -math.inf
        ranks.append(1 + (scores > true_scores[:, None]).sum(1))
    ranks = torch.cat(ranks).double()
    encoder.train()
    decoder.train()
    metrics = {"queries": len(ranks), "mrr": (1 / ranks).mean().item()}
    for k in (1, 3, 10):
        metrics[f"hits@{k}"] = (ranks <= k).double().mean().item()
    for name, mask in (("predict_tail", predict_tail), ("predict_head", ~predict_tail)):
        if mask.any():
            metrics[f"mrr_{name}"] = (1 / ranks[mask]).mean().item()
    return metrics, z


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--graph", type=Path, default=Path("ignore/graph/usa_geo_place"))
    parser.add_argument("--runs", type=Path, default=Path("ignore/runs"))
    parser.add_argument("--name", required=True)
    parser.add_argument("--no-graph", action="store_true", help="text-only baseline without message passing")
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--heads", type=int, default=8)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--steps", type=int, default=150)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--hide", type=float, default=0.1, help="fraction of training core entities hidden per step")
    parser.add_argument("--negatives", type=int, default=4096, help="shared random negatives per step")
    parser.add_argument("--eval-every", type=int, default=25)
    parser.add_argument("--eval-queries", type=int, default=4000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    run = args.runs / args.name
    run.mkdir(parents=True, exist_ok=True)
    log_path = run / "train.log"
    (run / "args.json").write_text(json.dumps(vars(args), indent=2, default=str))

    graph = torch.load(args.graph / "graph.pt", weights_only=False)
    nodes = pd.read_parquet(args.graph / "nodes.parquet")
    edges = pd.read_parquet(args.graph / "edges.parquet")
    features = load_features(graph)
    filt = Filter(edges)
    num_nodes, num_relations = graph["num_nodes"], len(graph["relations"])
    log(f"{num_nodes:,} nodes, {graph['train_edge_index'].shape[1]:,} train edges, {num_relations} relations", log_path)
    empty_index, empty_type = torch.empty(2, 0, dtype=torch.long), torch.empty(0, dtype=torch.long)

    train_head, train_tail = graph["train_edge_index"]
    train_type = graph["train_edge_type"]
    train_degree = torch.bincount(torch.cat([train_head, train_tail]), minlength=num_nodes)
    candidates = torch.from_numpy(((nodes.split == "train") & (nodes.source == "core")).to_numpy()) & (train_degree > 0)
    candidates = candidates.nonzero().squeeze(1)
    log(f"{len(candidates):,} training entities can be hidden, {int(len(candidates) * args.hide):,} per step", log_path)

    encoder = EntityGraphEncoder(num_relations, layers=args.layers, heads=args.heads, dropout=args.dropout)
    decoder = ComplExDecoder(num_relations)
    parameters = list(encoder.parameters()) + list(decoder.parameters())
    log(f"{sum(p.numel() for p in parameters):,} trainable parameters, graph={'off' if args.no_graph else 'on'}", log_path)
    optimizer = torch.optim.AdamW(parameters, lr=args.lr, weight_decay=args.weight_decay)
    schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: min(1, (step + 1) / args.warmup)
                                                 * 0.5 * (1 + math.cos(math.pi * min(step, args.steps) / args.steps)))

    best, history, started = -1.0, [], time.time()
    for step in range(1, args.steps + 1):
        hidden = torch.zeros(num_nodes, dtype=torch.bool)
        hidden[candidates[torch.randperm(len(candidates))[:int(len(candidates) * args.hide)]]] = True
        visible = ~hidden[train_head] & ~hidden[train_tail]
        anchor, relation, target, predict_tail = make_queries(train_head, train_type, train_tail, hidden)
        negatives = torch.randint(num_nodes, (args.negatives,))
        if args.no_graph:
            # Without message passing each node is encoded independently: encode only the nodes in use.
            needed = torch.unique(torch.cat([anchor, target, negatives]))
            z = torch.zeros(num_nodes, features.shape[1]).index_copy(
                0, needed, encoder(features[needed], empty_index, empty_type))
        else:
            z = encoder(features, graph["train_edge_index"][:, visible], train_type[visible])
        query = decoder.query(z[anchor], relation, predict_tail)
        positive = (query * z[target]).sum(-1, keepdim=True)
        scores = torch.cat([positive, query @ z[negatives].T], dim=1)
        loss = nn.functional.cross_entropy(scores, torch.zeros(len(scores), dtype=torch.long))
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(parameters, 1.0)
        optimizer.step()
        schedule.step()
        elapsed = time.time() - started
        log(f"step {step}/{args.steps} loss {loss.item():.4f} queries {len(anchor):,} "
            f"{elapsed / step:.1f} s/step, ETA {elapsed / step * (args.steps - step) / 60:.0f} min", log_path)

        if step % args.eval_every == 0 or step == args.steps:
            if args.no_graph:
                saved = graph["train_edge_index"], graph["train_edge_type"]
                graph["train_edge_index"], graph["train_edge_type"] = empty_index, empty_type
            metrics, _ = evaluate(encoder, decoder, features, graph, "valid", filt, limit=args.eval_queries)
            if args.no_graph:
                graph["train_edge_index"], graph["train_edge_type"] = saved
            history.append({"step": step, "loss": loss.item(), **metrics})
            log(f"valid (sample) mrr {metrics['mrr']:.4f} hits@1 {metrics['hits@1']:.4f} "
                f"hits@10 {metrics['hits@10']:.4f}", log_path)
            if metrics["mrr"] > best:
                best = metrics["mrr"]
                torch.save({"encoder": encoder.state_dict(), "decoder": decoder.state_dict(), "step": step},
                           run / "model.pt")

    state = torch.load(run / "model.pt", weights_only=False)
    encoder.load_state_dict(state["encoder"])
    decoder.load_state_dict(state["decoder"])
    if args.no_graph:
        graph["train_edge_index"], graph["train_edge_type"] = empty_index, empty_type
    results = {"best_step": state["step"], "seconds_training": round(time.time() - started)}
    for split in ("valid", "test"):
        results[split], z = evaluate(encoder, decoder, features, graph, split, filt)
        log(f"{split} (full) " + json.dumps({k: round(v, 4) for k, v in results[split].items()}), log_path)
    np.save(run / "entity_embeddings.npy", z.numpy())
    results["history"] = history
    results["created"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    (run / "results.json").write_text(json.dumps(results, indent=2))
    log(f"saved {run / 'results.json'} and entity_embeddings.npy {tuple(z.shape)}", log_path)


if __name__ == "__main__":
    main()
