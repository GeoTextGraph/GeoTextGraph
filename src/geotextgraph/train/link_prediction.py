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
    python -m geotextgraph.train.link_prediction --name transformer
    python -m geotextgraph.train.link_prediction --name text --no-graph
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

from geotextgraph.data.graph import load_features, load_node_coordinates
from geotextgraph.model.geo_encoding import latlon_to_unit_xyz
from geotextgraph.model.gnn import GEO_MODES, ComplExDecoder, EntityGraphEncoder, GeoLocationHead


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


def resolve_device_and_amp(device_arg, precision_arg):
    if device_arg == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_arg)
    if device.type != "cuda":
        return device, None, "fp32"
    if precision_arg == "auto":
        if torch.cuda.is_bf16_supported():
            return device, torch.bfloat16, "bf16"
        return device, torch.float16, "fp16"
    mapping = {"fp32": None, "fp16": torch.float16, "bf16": torch.bfloat16}
    return device, mapping[precision_arg], precision_arg


@torch.no_grad()
def evaluate(
    encoder,
    decoder,
    features,
    graph,
    split,
    filt,
    limit=None,
    batch=512,
    coords_deg=None,
    has_geo=None,
    mask_eval_geo=False,
    device=None,
    amp_dtype=None,
):
    encoder.eval()
    decoder.eval()
    if device is None:
        device = features.device
    eval_has_geo = has_geo
    if has_geo is not None and mask_eval_geo:
        eval_has_geo = has_geo.clone()
        eval_has_geo[graph["valid_nodes"].to(device)] = False
        eval_has_geo[graph["test_nodes"].to(device)] = False
    train_edge_index = graph["train_edge_index"].to(device)
    train_edge_type = graph["train_edge_type"].to(device)
    with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=amp_dtype is not None):
        z = encoder(
            features,
            train_edge_index,
            train_edge_type,
            coords_deg=coords_deg,
            has_geo=eval_has_geo,
        )
    z = z.float()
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
        a_dev = anchor[part].to(device)
        r_dev = relation[part].to(device)
        p_dev = predict_tail[part].to(device)
        # Scores in float32: low-precision ties would all count in the true answer's favour.
        q_vec = decoder.query(z[a_dev], r_dev, p_dev).float()
        scores = (q_vec @ z.T).cpu()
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
    return metrics, z.cpu()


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
    parser.add_argument("--geo-mode", choices=GEO_MODES, default="none")
    parser.add_argument("--geo-heads", type=int, default=4)
    parser.add_argument("--flood-hops", type=int, default=2)
    parser.add_argument("--flood-degree-penalty", type=float, default=0.0)
    parser.add_argument("--flood-text-temp", type=float, default=0.0)
    parser.add_argument("--use-centrality", action="store_true")
    parser.add_argument("--geo-mask-prob", type=float, default=0.15)
    parser.add_argument("--aux-geo-loss-weight", type=float, default=0.0)
    parser.add_argument("--mask-eval-geo", action=argparse.BooleanOptionalAction, default=True,
                        help="hide validation/test coordinates at evaluation and in the saved embeddings (default)")
    parser.add_argument("--coordinates", type=Path, default=Path("data/dbpedia/geo_coordinates_mappingbased_en.ttl"))
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--precision", choices=("auto", "fp32", "fp16", "bf16"), default="auto")
    parser.add_argument("--chunk-size", type=int, default=32768)
    parser.add_argument("--no-checkpoint", action="store_true")
    parser.add_argument("--resume", action="store_true", help="resume training from run/last.pt (or model.pt) if present")
    args = parser.parse_args()

    device, amp_dtype, prec_name = resolve_device_and_amp(args.device, args.precision)
    torch.manual_seed(args.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)
    run = args.runs / args.name
    run.mkdir(parents=True, exist_ok=True)
    log_path = run / "train.log"
    (run / "args.json").write_text(json.dumps(vars(args), indent=2, default=str))

    graph = torch.load(args.graph / "graph.pt", weights_only=False)
    nodes = pd.read_parquet(args.graph / "nodes.parquet")
    edges = pd.read_parquet(args.graph / "edges.parquet")
    features = load_features(graph).to(device)
    filt = Filter(edges)
    num_nodes, num_relations = graph["num_nodes"], len(graph["relations"])
    log(
        f"{num_nodes:,} nodes, {graph['train_edge_index'].shape[1]:,} train edges, {num_relations} relations "
        f"(device={device}, precision={prec_name})",
        log_path,
    )
    empty_index = torch.empty(2, 0, dtype=torch.long, device=device)
    empty_type = torch.empty(0, dtype=torch.long, device=device)

    train_edge_index = graph["train_edge_index"].to(device)
    train_head, train_tail = train_edge_index
    train_type = graph["train_edge_type"].to(device)
    train_degree = torch.bincount(torch.cat([train_head, train_tail]), minlength=num_nodes).cpu()
    candidates = torch.from_numpy(((nodes.split == "train") & (nodes.source == "core")).to_numpy()) & (train_degree > 0)
    candidates = candidates.nonzero().squeeze(1).to(device)
    log(f"{len(candidates):,} training entities can be hidden, {int(len(candidates) * args.hide):,} per step", log_path)

    coords_deg = graph.get("coords_deg")
    has_geo = graph.get("has_geo")
    if args.geo_mode != "none" and (coords_deg is None or has_geo is None):
        if args.coordinates.exists():
            coords_deg, has_geo = load_node_coordinates(args.coordinates, nodes.entity.tolist())
            log(f"loaded coordinates for {int(has_geo.sum()):,}/{num_nodes:,} nodes from {args.coordinates}", log_path)
        else:
            raise FileNotFoundError(
                f"geo_mode={args.geo_mode!r} requires coords_deg/has_geo in graph.pt or {args.coordinates}"
            )
    if coords_deg is not None:
        coords_deg = coords_deg.to(device)
    if has_geo is not None:
        has_geo = has_geo.to(device)
    # Validation and test entities are new entities: their coordinates are never a training
    # input or target (they are what the location regressor is evaluated on).
    train_has_geo = None
    if has_geo is not None:
        held_out = torch.zeros(num_nodes, dtype=torch.bool, device=device)
        held_out[graph["valid_nodes"].to(device)] = True
        held_out[graph["test_nodes"].to(device)] = True
        train_has_geo = has_geo & ~held_out

    encoder = EntityGraphEncoder(
        num_relations,
        layers=args.layers,
        heads=args.heads,
        dropout=args.dropout,
        use_checkpoint=not args.no_checkpoint,
        geo_mode=args.geo_mode,
        geo_heads=args.geo_heads,
        flood_hops=args.flood_hops,
        flood_degree_penalty=args.flood_degree_penalty,
        flood_text_temp=args.flood_text_temp,
        use_centrality=args.use_centrality,
        chunk_size=args.chunk_size,
    ).to(device)
    decoder = ComplExDecoder(num_relations).to(device)
    geo_head = (
        GeoLocationHead(features.shape[1]).to(device)
        if (args.geo_mode != "none" and args.aux_geo_loss_weight > 0)
        else None
    )
    parameters = list(encoder.parameters()) + list(decoder.parameters())
    if geo_head is not None:
        parameters = parameters + list(geo_head.parameters())
    log(
        f"{sum(p.numel() for p in parameters):,} trainable parameters, "
        f"graph={'off' if args.no_graph else 'on'}, geo_mode={args.geo_mode}",
        log_path,
    )
    optimizer = torch.optim.AdamW(parameters, lr=args.lr, weight_decay=args.weight_decay)
    schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: min(1, (step + 1) / args.warmup)
                                                 * 0.5 * (1 + math.cos(math.pi * min(step, args.steps) / args.steps)))
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda" and amp_dtype == torch.float16))

    best, history, started = -1.0, [], time.time()
    start_step = 1
    resume_path = next((p for p in (run / "last.pt", run / "model.pt") if p.exists()), None) if args.resume else None
    if resume_path is not None and "optimizer" in torch.load(resume_path, map_location="cpu", weights_only=False):
        ckpt_state = torch.load(resume_path, map_location=device, weights_only=False)
        encoder.load_state_dict(ckpt_state["encoder"])
        decoder.load_state_dict(ckpt_state["decoder"])
        if geo_head is not None and "geo_head" in ckpt_state:
            geo_head.load_state_dict(ckpt_state["geo_head"])
        optimizer.load_state_dict(ckpt_state["optimizer"])
        schedule.load_state_dict(ckpt_state["scheduler"])
        scaler.load_state_dict(ckpt_state["scaler"])
        best, history = ckpt_state["best"], ckpt_state["history"]
        start_step = int(ckpt_state["step"]) + 1
        log(f"resumed from step {ckpt_state['step']} in {resume_path.name} (best valid sample mrr {best:.4f})", log_path)
    elif resume_path is not None:
        # An older best-step checkpoint without optimizer state: continue from that step.
        ckpt_state = torch.load(resume_path, map_location=device, weights_only=False)
        encoder.load_state_dict(ckpt_state["encoder"])
        decoder.load_state_dict(ckpt_state["decoder"])
        if geo_head is not None and "geo_head" in ckpt_state:
            geo_head.load_state_dict(ckpt_state["geo_head"])
        resumed_step = int(ckpt_state["step"])
        for _ in range(resumed_step):
            schedule.step()
        start_step = resumed_step + 1
        init_metrics, _ = evaluate(
            encoder,
            decoder,
            features,
            graph,
            "valid",
            filt,
            limit=args.eval_queries,
            coords_deg=coords_deg,
            has_geo=has_geo,
            mask_eval_geo=args.mask_eval_geo,
            device=device,
            amp_dtype=amp_dtype,
        )
        best = init_metrics["mrr"]
        log(f"resumed from step {resumed_step} (valid sample mrr {best:.4f})", log_path)
        started = time.time()

    for step in range(start_step, args.steps + 1):
        hidden = torch.zeros(num_nodes, dtype=torch.bool, device=device)
        hidden[candidates[torch.randperm(len(candidates), device=device)[:int(len(candidates) * args.hide)]]] = True
        visible = ~hidden[train_head] & ~hidden[train_tail]
        anchor, relation, target, predict_tail = make_queries(train_head, train_type, train_tail, hidden)
        negatives = torch.randint(num_nodes, (args.negatives,), device=device)
        optimizer.zero_grad()
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=amp_dtype is not None):
            if args.no_graph:
                # Without message passing each node is encoded independently: encode only the nodes in use.
                needed = torch.unique(torch.cat([anchor, target, negatives]))
                needed_coords = coords_deg[needed] if coords_deg is not None else None
                needed_has_geo = (train_has_geo & ~hidden)[needed] if train_has_geo is not None else None
                encoded = encoder(
                    features[needed], empty_index, empty_type, coords_deg=needed_coords, has_geo=needed_has_geo
                )
                z = torch.zeros(num_nodes, features.shape[1], device=device, dtype=encoded.dtype).index_copy(
                    0, needed, encoded
                )
                geo_dropped = None
            else:
                step_has_geo = None
                geo_dropped = None
                if train_has_geo is not None and args.geo_mode != "none":
                    visible_geo = train_has_geo & ~hidden
                    geo_dropped = visible_geo & (torch.rand(num_nodes, device=device) < args.geo_mask_prob)
                    step_has_geo = visible_geo & ~geo_dropped
                z = encoder(
                    features,
                    train_edge_index[:, visible],
                    train_type[visible],
                    coords_deg=coords_deg,
                    has_geo=step_has_geo,
                )
            query = decoder.query(z[anchor], relation, predict_tail)
            positive = (query * z[target]).sum(-1, keepdim=True)
            scores = torch.cat([positive, query @ z[negatives].T], dim=1).float()
            loss = nn.functional.cross_entropy(scores, torch.zeros(len(scores), dtype=torch.long, device=device))
            if geo_head is not None and geo_dropped is not None and geo_dropped.any():
                pred_xyz = geo_head(z[geo_dropped]).float()
                target_xyz = latlon_to_unit_xyz(coords_deg[geo_dropped]).float()
                aux_loss = (1.0 - (pred_xyz * target_xyz).sum(-1)).mean()
                loss = loss + args.aux_geo_loss_weight * aux_loss
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(parameters, 1.0)
        scaler.step(optimizer)
        scaler.update()
        schedule.step()
        elapsed = time.time() - started
        done_steps = step - start_step + 1
        log(f"step {step}/{args.steps} loss {loss.item():.4f} queries {len(anchor):,} "
            f"{elapsed / done_steps:.1f} s/step, ETA {elapsed / done_steps * (args.steps - step) / 60:.0f} min", log_path)

        if step % args.eval_every == 0 or step == args.steps:
            if args.no_graph:
                saved = graph["train_edge_index"], graph["train_edge_type"]
                graph["train_edge_index"], graph["train_edge_type"] = empty_index, empty_type
            metrics, _ = evaluate(
                encoder,
                decoder,
                features,
                graph,
                "valid",
                filt,
                limit=args.eval_queries,
                coords_deg=coords_deg,
                has_geo=has_geo,
                mask_eval_geo=args.mask_eval_geo,
                device=device,
                amp_dtype=amp_dtype,
            )
            if args.no_graph:
                graph["train_edge_index"], graph["train_edge_type"] = saved
            history.append({"step": step, "loss": loss.item(), **metrics})
            log(f"valid (sample) mrr {metrics['mrr']:.4f} hits@1 {metrics['hits@1']:.4f} "
                f"hits@10 {metrics['hits@10']:.4f}", log_path)
            if metrics["mrr"] > best:
                best = metrics["mrr"]
                ckpt = {"encoder": encoder.state_dict(), "decoder": decoder.state_dict(), "step": step}
                if geo_head is not None:
                    ckpt["geo_head"] = geo_head.state_dict()
                torch.save(ckpt, run / "model.pt")
            last = {"encoder": encoder.state_dict(), "decoder": decoder.state_dict(), "step": step,
                    "optimizer": optimizer.state_dict(), "scheduler": schedule.state_dict(),
                    "scaler": scaler.state_dict(), "best": best, "history": history}
            if geo_head is not None:
                last["geo_head"] = geo_head.state_dict()
            torch.save(last, run / "last.pt.tmp")
            (run / "last.pt.tmp").replace(run / "last.pt")

    state = torch.load(run / "model.pt", map_location=device, weights_only=False)
    encoder.load_state_dict(state["encoder"])
    decoder.load_state_dict(state["decoder"])
    if geo_head is not None and "geo_head" in state:
        geo_head.load_state_dict(state["geo_head"])
    if args.no_graph:
        graph["train_edge_index"], graph["train_edge_type"] = empty_index.cpu(), empty_type.cpu()
    results = {
        "best_step": state["step"],
        "seconds_training": round(time.time() - started),
        "device": str(device),
        "precision": prec_name,
        "geo_mode": args.geo_mode,
        "geo_heads": args.geo_heads if args.geo_mode in ("explicit", "hybrid") else 0,
        "flood_hops": args.flood_hops,
        "flood_degree_penalty": args.flood_degree_penalty,
        "flood_text_temp": args.flood_text_temp,
        "use_centrality": args.use_centrality,
    }
    for split in ("valid", "test"):
        results[split], z = evaluate(
            encoder,
            decoder,
            features,
            graph,
            split,
            filt,
            coords_deg=coords_deg,
            has_geo=has_geo,
            mask_eval_geo=args.mask_eval_geo,
            device=device,
            amp_dtype=amp_dtype,
        )
        log(f"{split} (full) " + json.dumps({k: round(v, 4) for k, v in results[split].items()}), log_path)
    np.save(run / "entity_embeddings.npy", z.numpy())
    results["history"] = history
    results["created"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    (run / "results.json").write_text(json.dumps(results, indent=2))
    log(f"saved {run / 'results.json'} and entity_embeddings.npy {tuple(z.shape)}", log_path)


if __name__ == "__main__":
    main()
