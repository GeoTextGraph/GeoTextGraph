"""Train Qwen3-Embedding-0.6B (LoRA) and the graph transformer together on the world graph.

Same method as the Kaggle notebook (ignore/kaggle/train_qwen_gnn_europe_kaggle.ipynb):

Stage 1 trains the graph transformer and the ComplEx scorer on the saved, frozen Qwen
vectors. It is the baseline. Stage 2 continues from it and also trains Qwen through
LoRA on q_proj and v_proj. In every step a set of training entities loses its links;
the model must predict those links from the entity's text and the rest of the graph.
After each stage 2 round all entities are embedded again with the updated Qwen.

Changes for the world graph (5M entities): training uses a sampled 2-hop subgraph per
step; evaluation runs the GNN one layer at a time over chunks of entities and ranks the
answer among all entities; texts are stored as flat token arrays; the vectors of each
round are saved as .npy files that checkpoints refer to.

    python src/train_qwen_gnn_world.py --graph graph/world --embeddings embeddings/qwen3-0.6b_world \
        --model models/qwen/Qwen3-Embedding-0.6B --out runs/world_qwen_gnn

A stopped run continues from its last checkpoint when started again with the same --out.
--benchmark runs a few steps of everything on the real graph and reports speed and memory.
--smoke uses a tiny subgraph to test the code, also on a CPU.
"""
import argparse
import json
import math
import os
import shutil
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from transformers import AutoModel, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from models import ComplExDecoder, EntityGraphEncoder  # noqa: E402

START = time.time()


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--graph", type=Path, required=True)
    p.add_argument("--embeddings", type=Path, required=True, help="world run: entities.parquet, embeddings.npy")
    p.add_argument("--model", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--no-train-qwen", dest="train_qwen", action="store_false",
                   help="control run: the same stage 2 with Qwen frozen")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max-hours", type=float, default=22.5, help="save a checkpoint and stop after this long")
    p.add_argument("--checkpoint-minutes", type=float, default=30)
    # graph model, as on Kaggle
    p.add_argument("--layers", type=int, default=2)
    p.add_argument("--heads", type=int, default=8)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--hidden-per-step", type=int, default=4000)
    p.add_argument("--neighbours", type=int, nargs=2, default=(16, 8))
    p.add_argument("--max-queries-per-entity", type=int, default=500, help="random links asked about a hidden entity per step")
    p.add_argument("--negatives", type=int, default=4096)
    p.add_argument("--weight-decay", type=float, default=0.01)
    # stage 1
    p.add_argument("--stage1-steps", type=int, default=12000)
    p.add_argument("--stage1-lr", type=float, default=5e-4)
    p.add_argument("--stage1-warmup", type=int, default=50)
    p.add_argument("--stage1-eval-every", type=int, default=2000)
    # stage 2
    p.add_argument("--rounds", type=int, default=2)
    p.add_argument("--qwen-batch", type=int, default=128, help="entities per step whose texts go through trainable Qwen")
    p.add_argument("--train-tokens", type=int, default=8192, help="tokens per group in Qwen's training pass")
    p.add_argument("--embed-tokens", type=int, default=65536, help="tokens per batch when only embedding")
    p.add_argument("--qwen-lr", type=float, default=1e-4)
    p.add_argument("--gnn-lr", type=float, default=1e-4)
    p.add_argument("--stage2-warmup", type=int, default=50)
    p.add_argument("--lora-rank", type=int, default=8)
    p.add_argument("--lora-alpha", type=float, default=16)
    p.add_argument("--lora-layers", type=int, default=28)
    p.add_argument("--max-length", type=int, default=32768)
    # evaluation
    p.add_argument("--valid-queries", type=int, default=20000, help="fixed random sample of validation questions")
    p.add_argument("--test-queries", type=int, default=0, help="0 = all test questions")
    # testing the code
    p.add_argument("--benchmark", action="store_true", help="a few steps of everything, to measure speed and memory")
    p.add_argument("--smoke", action="store_true", help="tiny subgraph; results are meaningless")
    p.add_argument("--max-stage2-steps", type=int, help="end stage 2 early (testing)")
    p.add_argument("--refresh-limit", type=int, help="re-embed only this many entities after a round (testing)")
    p.add_argument("--no-final-embeddings", dest="final_embeddings", action="store_false")
    p.add_argument("--skip-vector-check", action="store_true", help="for tests with made-up vectors")
    args = p.parse_args()
    if args.benchmark:
        args.stage1_steps, args.stage1_eval_every, args.rounds = 40, 40, 1
        args.max_stage2_steps, args.refresh_limit = 30, 50000
        args.valid_queries, args.test_queries, args.final_embeddings = 2000, 2000, False
    if args.smoke:
        args.stage1_steps, args.stage1_eval_every, args.rounds = 4, 2, 2
        args.qwen_batch, args.train_tokens, args.negatives = 4, 300, 32
        args.hidden_per_step, args.neighbours, args.embed_tokens = 4, (3, 2), 2048
        args.valid_queries, args.test_queries = 0, 0
    return args


ARGS = parse_args()
OUT = ARGS.out
OUT.mkdir(parents=True, exist_ok=True)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
assert DEVICE.type == "cuda" or ARGS.smoke, "no GPU visible"
QWEN_DTYPE = torch.bfloat16 if DEVICE.type == "cuda" else torch.float32
torch.backends.cuda.matmul.allow_tf32 = True     # ranking 5M candidates in plain float32 would take hours
torch.backends.cudnn.allow_tf32 = True
torch.manual_seed(ARGS.seed)


def log(message):
    line = f"[{datetime.now():%m-%d %H:%M:%S}] {message}"
    print(line, flush=True)
    with open(OUT / "train.log", "a", encoding="utf-8") as stream:
        stream.write(line + "\n")


def gpu_memory():
    if DEVICE.type != "cuda":
        return ""
    peak = torch.cuda.max_memory_allocated() / 2**30
    torch.cuda.reset_peak_memory_stats()
    return f", GPU peak {peak:.1f} GB"


def save_atomic(payload, path):
    temporary = path.with_name(path.name + ".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, path)


def save_array_atomic(tensor, path, chunk=1 << 18):
    """Write a (rows, dim) tensor to .npy in chunks, without a second copy in memory."""
    temporary = path.with_name(path.name + ".tmp.npy")
    out = np.lib.format.open_memmap(temporary, mode="w+", dtype=np.float32, shape=tuple(tensor.shape))
    for start in range(0, tensor.shape[0], chunk):
        out[start:start + chunk] = tensor[start:start + chunk].float().cpu().numpy()
    out.flush()
    del out
    os.replace(temporary, path)


def elapsed_hours():
    return (time.time() - START) / 3600


# ---------------------------------------------------------------- data
log(f"settings: {json.dumps({k: (str(v) if isinstance(v, Path) else v) for k, v in vars(ARGS).items()})}")
if DEVICE.type == "cuda":
    log(f"GPU: {torch.cuda.get_device_name()}, {torch.cuda.get_device_properties(0).total_memory / 2**30:.0f} GB, "
        f"torch {torch.__version__}")
meta = json.loads((ARGS.graph / "meta.json").read_text())
RELATIONS = meta["relations"]
NUM_RELATIONS = len(RELATIONS)
PLACE_IDS = [RELATIONS.index(name) for name in meta["place_relations"]]
nodes = pd.read_parquet(ARGS.graph / "nodes.parquet", columns=["node", "split"])
all_edges = pd.read_parquet(ARGS.graph / "edges.parquet", columns=["head", "relation_id", "tail", "split"])
vectors = np.load(ARGS.embeddings / "embeddings.npy", mmap_mode="r")
assert len(nodes) == len(vectors) and (nodes.node.to_numpy() == np.arange(len(nodes))).all()
keep_rows = None

if ARGS.smoke:
    # A few linked entities from each split plus their direct neighbours.
    rng = np.random.default_rng(ARGS.seed)
    used = all_edges[all_edges.split != "dropped"]
    linked = np.union1d(used["head"], used["tail"])
    seeds = np.concatenate([rng.choice(np.intersect1d(nodes.node[nodes.split == s], linked), n, replace=False)
                            for s, n in (("train", 30), ("valid", 8), ("test", 8))])
    touching = used[used["head"].isin(seeds) | used["tail"].isin(seeds)].groupby("split").head(60)
    keep_rows = np.unique(np.concatenate([seeds, touching["head"], touching["tail"]]))
    new_id = pd.Series(np.arange(len(keep_rows)), index=keep_rows)
    all_edges = all_edges[all_edges["head"].isin(keep_rows) & all_edges["tail"].isin(keep_rows)].copy()
    all_edges["head"], all_edges["tail"] = all_edges["head"].map(new_id), all_edges["tail"].map(new_id)
    nodes = nodes.iloc[keep_rows].reset_index(drop=True)
    nodes["node"] = np.arange(len(nodes))

edges = all_edges[all_edges.split != "dropped"].reset_index(drop=True)   # links between two held-out
NUM_NODES = len(nodes)                                                     # entities only filter the ranking
log(f"loading {NUM_NODES:,} saved Qwen vectors")
rows = keep_rows if keep_rows is not None else slice(None)
saved_cpu = torch.from_numpy(np.ascontiguousarray(vectors[rows], dtype=np.float32))
features = saved_cpu.to(DEVICE)              # stage 1 uses the saved vectors; stage 2 replaces them each round

graph = {}
for split in ("train", "valid", "test"):
    part = edges[edges.split == split]
    graph[split] = tuple(torch.tensor(part[c].to_numpy(), dtype=torch.long, device=DEVICE)
                         for c in ("head", "relation_id", "tail"))
train_head, train_relation, train_tail = graph["train"]
degree = torch.bincount(torch.cat([train_head, train_tail]), minlength=NUM_NODES).cpu()
trainable = torch.from_numpy((nodes.split == "train").to_numpy()) & (degree > 0)
candidates = trainable.nonzero().squeeze(1)      # training entities that may lose their links
assert len(candidates) >= ARGS.hidden_per_step >= ARGS.qwen_batch
log(f"{NUM_NODES:,} nodes, {len(train_head):,} training links, {NUM_RELATIONS} link types, "
    f"{len(candidates):,} training entities, {ARGS.hidden_per_step:,} hidden per step")


# ---------------------------------------------------------------- tokens
class Tokens:
    """Token IDs of all texts as one flat int32 array plus offsets."""

    def __init__(self, flat, offsets):
        self.flat, self.offsets = flat, offsets
        self.lengths = np.diff(offsets)

    def __getitem__(self, i):
        return self.flat[self.offsets[i]:self.offsets[i + 1]]


def build_tokens(tokenizer, texts):
    flat, lengths = [], []
    for start in range(0, len(texts), 100000):
        ids = tokenizer(texts[start:start + 100000], truncation=True, max_length=ARGS.max_length)["input_ids"]
        flat.extend(np.asarray(x, dtype=np.int32) for x in ids)
        lengths.extend(len(x) for x in ids)
        if start % 1000000 == 0:
            log(f"  tokenized {start + len(ids):,}/{len(texts):,}")
    return Tokens(np.concatenate(flat), np.concatenate([[0], np.cumsum(lengths)]).astype(np.int64))


tokenizer = AutoTokenizer.from_pretrained(ARGS.model)
cache = ARGS.embeddings / f"tokens_max{ARGS.max_length}.npz"
if ARGS.smoke:
    all_texts = pd.read_parquet(ARGS.embeddings / "entities.parquet", columns=["text"]).text
    tokens = build_tokens(tokenizer, all_texts.iloc[keep_rows].tolist())
elif cache.exists():
    stored = np.load(cache)
    tokens = Tokens(stored["flat"], stored["offsets"])
else:
    log("tokenizing all texts once (cached for later runs)")
    all_texts = pd.read_parquet(ARGS.embeddings / "entities.parquet", columns=["text"]).text.tolist()
    tokens = build_tokens(tokenizer, all_texts)
    del all_texts
    temporary = cache.with_name(cache.name + ".tmp.npz")
    np.savez(temporary, flat=tokens.flat, offsets=tokens.offsets)
    os.replace(temporary, cache)
assert len(tokens.lengths) == NUM_NODES
log(f"tokens: {len(tokens.flat):,} in total, longest text {tokens.lengths.max()}")


# ---------------------------------------------------------------- steps and loss
def make_queries(head, relation, tail, new):
    """Links with exactly one endpoint in the mask `new`: (new entity, relation, known answer, direction)."""
    head_new, tail_new = new[head], new[tail]
    keep = head_new ^ tail_new
    head, relation, tail, head_new = head[keep], relation[keep], tail[keep], head_new[keep]
    return torch.where(head_new, head, tail), relation, torch.where(head_new, tail, head), head_new


def keep_per_group(group, limit):
    """Positions of at most `limit` random items for every value in `group`."""
    order = torch.randperm(len(group), device=group.device)
    order = order[torch.argsort(group[order], stable=True)]
    sorted_group = group[order].contiguous()
    position = torch.arange(len(order), device=group.device) - torch.searchsorted(sorted_group, sorted_group)
    return order[position < limit]


def sample_graph(needed, visible):
    """The part of the visible graph the two GNN layers need for the entities in the mask `needed`.

    Entities with many links keep a new random selection in every step.
    """
    head, relation, tail = train_head[visible], train_relation[visible], train_tail[visible]
    source, receiver = torch.cat([head, tail]), torch.cat([tail, head])
    link_type = torch.cat([relation, relation + NUM_RELATIONS])
    included, frontier, chosen = needed.clone(), needed, []
    for limit in ARGS.neighbours:
        links = frontier[receiver].nonzero().squeeze(1)
        links = links[keep_per_group(receiver[links], limit)]
        chosen.append(links)
        reached = torch.zeros_like(included)
        reached[source[links]] = True
        frontier = reached & ~included
        included |= reached
    chosen = torch.cat(chosen)
    node_ids = included.nonzero().squeeze(1)
    local = torch.full((NUM_NODES,), -1, device=node_ids.device)
    local[node_ids] = torch.arange(len(node_ids), device=node_ids.device)
    return node_ids, local, (local[source[chosen]], local[receiver[chosen]], link_type[chosen])


def prepare_step(hidden, negatives, also_needed=None):
    """Questions about the hidden entities and the sampled graph that answers them, in local numbering."""
    anchor, relation, target, predict_tail = make_queries(train_head, train_relation, train_tail, hidden)
    # A hidden hub such as a country would otherwise bring hundreds of thousands of questions
    # and a subgraph of millions of entities; evaluation entities have at most 500 links too.
    keep = keep_per_group(anchor, ARGS.max_queries_per_entity)
    anchor, relation, target, predict_tail = anchor[keep], relation[keep], target[keep], predict_tail[keep]
    needed = torch.zeros(NUM_NODES, dtype=torch.bool, device=DEVICE)
    for ids in (anchor, target, negatives, also_needed):
        if ids is not None:
            needed[ids] = True
    node_ids, local, links = sample_graph(needed, ~hidden[train_head] & ~hidden[train_tail])
    return node_ids, local, links, (local[anchor], relation, local[target], predict_tail), local[negatives]


def link_loss(z, decoder, queries, negatives):
    """The correct answer competes with shared random entities."""
    anchor, relation, target, predict_tail = queries
    query = decoder.query(z[anchor], relation, predict_tail)
    positive = (query * z[target]).sum(-1, keepdim=True)
    scores = torch.cat([positive, query @ z[negatives].T], dim=1)
    return nn.functional.cross_entropy(scores, torch.zeros(len(scores), dtype=torch.long, device=scores.device))


def schedule(optimizer, warmup, total):
    return torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda s: min(1, (s + 1) / warmup) * 0.5 * (1 + math.cos(math.pi * min(s, total) / total)))


def new_gnn():
    encoder = EntityGraphEncoder(NUM_RELATIONS, layers=ARGS.layers, heads=ARGS.heads, dropout=ARGS.dropout).to(DEVICE)
    return encoder, ComplExDecoder(NUM_RELATIONS).to(DEVICE)


def short(metrics):
    return f"MRR {metrics['mrr']:.4f}  Hits@1 {metrics['hits@1']:.4f}  Hits@10 {metrics['hits@10']:.4f}"


# ---------------------------------------------------------------- evaluation
def split_mask(split):
    return torch.from_numpy((nodes.split == split).to_numpy()).to(DEVICE)


def known_answers(queries):
    """Every true answer in any split (also dropped links), once per distinct question: question of each query, offsets, answers."""
    anchor, relation, _, predict_tail = (q.cpu().numpy() for q in queries)
    frame = pd.DataFrame({"anchor": anchor, "relation_id": relation, "predict_tail": predict_tail})
    frame["question"] = frame.groupby(["anchor", "relation_id", "predict_tail"]).ngroup()
    distinct = frame.drop_duplicates("question")
    forward = distinct[distinct.predict_tail].merge(all_edges.rename(columns={"head": "anchor", "tail": "answer"}),
                                                    on=["anchor", "relation_id"])
    backward = distinct[~distinct.predict_tail].merge(all_edges.rename(columns={"tail": "anchor", "head": "answer"}),
                                                      on=["anchor", "relation_id"])
    pairs = pd.concat([forward, backward])[["question", "answer"]].sort_values("question", kind="stable")
    offsets = np.concatenate([[0], np.cumsum(np.bincount(pairs.question, minlength=len(distinct)))])
    return [torch.from_numpy(np.array(x)).to(DEVICE) for x in (frame.question, offsets, pairs.answer)]


def eval_set(split, limit):
    queries = make_queries(*graph[split], split_mask(split))
    if limit and limit < len(queries[0]):
        pick = torch.from_numpy(np.sort(np.random.default_rng(ARGS.seed).choice(len(queries[0]), limit, replace=False)))
        queries = tuple(q[pick.to(DEVICE)] for q in queries)
    return queries, known_answers(queries)


eval_sets = {"valid": eval_set("valid", ARGS.valid_queries), "test": eval_set("test", ARGS.test_queries)}
log(f"evaluation questions: {len(eval_sets['valid'][0][0]):,} validation, {len(eval_sets['test'][0][0]):,} test")


@torch.no_grad()
def encode_full(encoder, inputs, splits=("train",), node_chunk=65536, edge_chunk=500000):
    """GNN output for every entity, one layer at a time over chunks of receiving entities."""
    encoder.eval()
    head, relation, tail = (torch.cat(column) for column in zip(*(graph[s] for s in splits)))
    src, dst = torch.cat([head, tail]), torch.cat([tail, head])
    types = torch.cat([relation, relation + NUM_RELATIONS])
    order = torch.argsort(dst)
    src, dst, types = src[order], dst[order], types[order]
    del order, head, relation, tail
    ptr = torch.searchsorted(dst, torch.arange(NUM_NODES + 1, device=DEVICE))
    relations = encoder.relation_embeddings.weight
    x = torch.empty_like(inputs)
    for start in range(0, NUM_NODES, node_chunk):
        x[start:start + node_chunk] = encoder.input_norm(inputs[start:start + node_chunk])
    result = torch.empty(NUM_NODES, inputs.shape[1])          # next layer, on the CPU
    for block in encoder.blocks:
        start = 0
        while start < NUM_NODES:
            end = min(start + node_chunk, NUM_NODES)
            by_edges = int(torch.searchsorted(ptr, ptr[start] + edge_chunk, right=True)) - 1
            end = max(start + 1, min(end, by_edges))
            first, last = int(ptr[start]), int(ptr[end])
            receivers = torch.arange(start, end, device=DEVICE)
            sub = torch.unique(torch.cat([receivers, src[first:last]]))
            out = block(x[sub], torch.searchsorted(sub, src[first:last]), torch.searchsorted(sub, dst[first:last]),
                        types[first:last], relations)
            result[start:end] = out[torch.searchsorted(sub, receivers)].cpu()
            start = end
        for begin in range(0, NUM_NODES, 1 << 20):
            x[begin:begin + (1 << 20)] = result[begin:begin + (1 << 20)].to(DEVICE)
    for start in range(0, NUM_NODES, node_chunk):
        x[start:start + node_chunk] = encoder.output_norm(x[start:start + node_chunk])
    encoder.train()
    return x


@torch.no_grad()
def evaluate(encoder, decoder, inputs, split, details=False, batch=256):
    """Filtered ranks of the known answer among all entities."""
    started = time.time()
    z = encode_full(encoder, inputs)
    decoder.eval()
    (anchor, relation, target, predict_tail), (question, offsets, answers) = eval_sets[split]
    ranks = []
    for start in range(0, len(anchor), batch):
        part = slice(start, min(start + batch, len(anchor)))
        scores = decoder.query(z[anchor[part]], relation[part], predict_tail[part]) @ z.T
        true_scores = scores.gather(1, target[part][:, None])
        distinct, row = question[part].unique(return_inverse=True)
        counts = offsets[distinct + 1] - offsets[distinct]
        rows_ = torch.repeat_interleave(torch.arange(len(distinct), device=DEVICE), counts)
        shift = torch.repeat_interleave(offsets[distinct] - (counts.cumsum(0) - counts), counts)
        known = torch.zeros(len(distinct), NUM_NODES, dtype=torch.bool, device=DEVICE)
        known[rows_, answers[shift + torch.arange(len(rows_), device=DEVICE)]] = True
        scores.masked_fill_(known[row], -math.inf)
        ranks.append(1 + (scores > true_scores).sum(1))
        del scores, known
    decoder.train()
    del z
    ranks = torch.cat(ranks).double()

    def summary(mask):
        r = ranks[mask]
        out = {"queries": int(len(r)), "mrr": (1 / r).mean().item()}
        for k in (1, 3, 10):
            out[f"hits@{k}"] = (r <= k).double().mean().item()
        return out

    metrics = summary(torch.ones_like(ranks, dtype=torch.bool))
    for name, mask in (("new_entity_is_head", predict_tail), ("new_entity_is_tail", ~predict_tail)):
        if mask.any():
            metrics[f"mrr_{name}"] = (1 / ranks[mask]).mean().item()
    if details:
        place = torch.isin(relation, torch.tensor(PLACE_IDS, device=DEVICE))
        if place.any():
            metrics["place_links"] = summary(place)
        metrics["by_link_type"] = {RELATIONS[r]: summary(relation == r)
                                   for r in relation.unique().tolist() if (relation == r).sum() >= 20}
    metrics["seconds"] = round(time.time() - started)
    return metrics


# ---------------------------------------------------------------- stage 1
def train_stage1():
    encoder, decoder = new_gnn()
    parameters = [*encoder.parameters(), *decoder.parameters()]
    log(f"stage 1: {sum(p.numel() for p in parameters):,} trainable weights")
    optimizer = torch.optim.AdamW(parameters, lr=ARGS.stage1_lr, weight_decay=ARGS.weight_decay)
    scheduler = schedule(optimizer, ARGS.stage1_warmup, ARGS.stage1_steps)
    best, history, started = None, [], time.time()
    for step in range(1, ARGS.stage1_steps + 1):
        hidden = torch.zeros(NUM_NODES, dtype=torch.bool)
        hidden[candidates[torch.randperm(len(candidates))[:ARGS.hidden_per_step]]] = True
        hidden = hidden.to(DEVICE)
        negatives = torch.randint(NUM_NODES, (ARGS.negatives,), device=DEVICE)
        node_ids, _, links, queries, negatives = prepare_step(hidden, negatives)
        z = encoder.propagate(features[node_ids], *links)
        loss = link_loss(z, decoder, queries, negatives)
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(parameters, 1.0)
        optimizer.step()
        scheduler.step()
        if step in (1, 10) or step % 100 == 0:
            per_step = (time.time() - started) / step
            log(f"stage 1 step {step}/{ARGS.stage1_steps}  loss {loss.item():.4f}  subgraph {len(node_ids):,} "
                f"entities, {len(links[0]):,} links  {per_step:.2f} s/step, "
                f"{per_step * (ARGS.stage1_steps - step) / 60:.0f} min left{gpu_memory()}")
        if step % ARGS.stage1_eval_every == 0 or step == ARGS.stage1_steps:
            metrics = evaluate(encoder, decoder, features, "valid")
            history.append({"step": step, "loss": loss.item(), **metrics})
            log(f"stage 1 step {step} valid {short(metrics)}  ({metrics['seconds']} s){gpu_memory()}")
            if best is None or metrics["mrr"] > best["valid"]["mrr"]:
                best = {"train_qwen": None, "step": step, "valid": metrics,
                        "encoder": {k: v.cpu().clone() for k, v in encoder.state_dict().items()},
                        "decoder": {k: v.cpu().clone() for k, v in decoder.state_dict().items()}}
    best["history"] = history
    save_atomic(best, OUT / "stage1.pt")
    return best


if (OUT / "stage1.pt").exists():
    stage1 = torch.load(OUT / "stage1.pt", map_location="cpu", weights_only=True)
    log("stage 1 loaded from stage1.pt")
else:
    stage1 = train_stage1()
log(f"stage 1 best: step {stage1['step']}, valid {short(stage1['valid'])}")


# ---------------------------------------------------------------- Qwen with LoRA
class LoRALinear(nn.Module):
    def __init__(self, base, rank, alpha):
        super().__init__()
        self.base, self.scale = base, alpha / rank
        self.down = nn.Parameter(torch.empty(rank, base.in_features))
        self.up = nn.Parameter(torch.zeros(base.out_features, rank))
        nn.init.kaiming_uniform_(self.down, a=math.sqrt(5))

    def forward(self, x):
        change = (x.to(self.down.dtype) @ self.down.T) @ self.up.T
        return self.base(x) + (change * self.scale).to(x.dtype)


qwen = AutoModel.from_pretrained(ARGS.model, dtype=QWEN_DTYPE, attn_implementation="sdpa")
qwen.config.use_cache = False
qwen.requires_grad_(False)
torch.manual_seed(ARGS.seed)
for layer in qwen.layers[len(qwen.layers) - ARGS.lora_layers:]:
    for name in ("q_proj", "v_proj"):
        setattr(layer.self_attn, name, LoRALinear(getattr(layer.self_attn, name), ARGS.lora_rank, ARGS.lora_alpha))
qwen.to(DEVICE)
lora = {name: p for name, p in qwen.named_parameters() if p.requires_grad}
log(f"Qwen: {sum(p.numel() for p in lora.values()):,} trainable LoRA weights")


def run_qwen(node_ids):
    """Vector of the last token of each text. Padding is on the right, where a causal model never looks."""
    lengths = tokens.lengths[node_ids]
    padded = torch.full((len(node_ids), int(lengths.max())), tokenizer.pad_token_id, dtype=torch.long)
    for i, node in enumerate(node_ids):
        padded[i, :lengths[i]] = torch.from_numpy(tokens[node].astype(np.int64))
    hidden = qwen(input_ids=padded.to(DEVICE)).last_hidden_state
    last = torch.from_numpy(lengths - 1).to(DEVICE)
    return hidden[torch.arange(len(node_ids), device=DEVICE), last].float()


def token_groups(node_ids, budget):
    """Positions in node_ids, longest texts first, in groups of at most `budget` tokens including padding."""
    order = np.argsort(-tokens.lengths[node_ids], kind="stable")
    start = 0
    while start < len(order):
        size = max(1, budget // int(tokens.lengths[node_ids[order[start]]]))
        yield order[start:start + size]
        start += size


@torch.no_grad()
def embed(node_ids):
    node_ids = np.asarray(node_ids)
    result = torch.empty(len(node_ids), features.shape[1], device=DEVICE)
    for rows_ in token_groups(node_ids, ARGS.embed_tokens):
        result[torch.from_numpy(rows_).to(DEVICE)] = run_qwen(node_ids[rows_])
    assert torch.isfinite(result).all(), "Qwen produced invalid numbers"
    return result


def refresh_features(target):
    """Embed all entities (or the first --refresh-limit) with the current Qwen, in place."""
    count = min(NUM_NODES, ARGS.refresh_limit or NUM_NODES)
    started, shown = time.time(), time.time()
    for start in range(0, count, 50000):
        ids = np.arange(start, min(start + 50000, count))
        target[torch.from_numpy(ids).to(DEVICE)] = embed(ids)
        if time.time() - shown > 300:
            shown = time.time()
            rate = (start + len(ids)) / (shown - started)
            log(f"  embedded {start + len(ids):,}/{count:,}, {rate:,.0f} texts/s, {(count - start) / rate / 60:.0f} min left")
    log(f"embedded {count:,} entities in {(time.time() - started) / 60:.1f} min")


if not ARGS.skip_vector_check:
    sample = np.random.default_rng(ARGS.seed).choice(NUM_NODES, min(256, NUM_NODES), replace=False)
    similarity = nn.functional.cosine_similarity(embed(sample), saved_cpu[sample].to(DEVICE))
    log(f"check: new vs saved vectors, cosine similarity min {similarity.min():.5f}, mean {similarity.mean():.5f}")
    assert similarity.min() > 0.99, "Qwen here does not reproduce the saved vectors"


# ---------------------------------------------------------------- stage 2
encoder, decoder = new_gnn()
encoder.load_state_dict(stage1["encoder"])
decoder.load_state_dict(stage1["decoder"])
gnn_parameters = [*encoder.parameters(), *decoder.parameters()]
gnn_optimizer = torch.optim.AdamW(gnn_parameters, lr=ARGS.gnn_lr, weight_decay=ARGS.weight_decay)
qwen_optimizer = torch.optim.AdamW(lora.values(), lr=ARGS.qwen_lr, weight_decay=ARGS.weight_decay)
STEPS_PER_ROUND = 2 if ARGS.smoke else math.ceil(len(candidates) / ARGS.qwen_batch)
TOTAL_STEPS = ARGS.rounds * STEPS_PER_ROUND
schedulers = [schedule(o, ARGS.stage2_warmup, TOTAL_STEPS) for o in (gnn_optimizer, qwen_optimizer)]
scaler = torch.amp.GradScaler("cuda", enabled=QWEN_DTYPE == torch.float16)
stateful = {"encoder": encoder, "decoder": decoder, "gnn_optimizer": gnn_optimizer, "qwen_optimizer": qwen_optimizer,
            "gnn_scheduler": schedulers[0], "qwen_scheduler": schedulers[1], "scaler": scaler}
log(f"stage 2: {ARGS.rounds} rounds x {STEPS_PER_ROUND:,} steps, Qwen {'trained' if ARGS.train_qwen else 'frozen (control)'}")


def lora_state():
    return {name: p.detach().cpu().clone() for name, p in lora.items()}


def load_lora(state):
    with torch.no_grad():
        for name, p in lora.items():
            p.copy_(state[name])


def save_checkpoint():
    save_atomic({"train_qwen": ARGS.train_qwen, "total_steps": TOTAL_STEPS, "step": step, "best_mrr": best_mrr,
                 "history": history, "features_file": features_file, "lora": lora_state(),
                 **{name: item.state_dict() for name, item in stateful.items()}}, OUT / "checkpoint.pt")
    log(f"checkpoint saved at step {step:,}/{TOTAL_STEPS:,}")


def training_step(step):
    """One update. The chosen entities depend only on the step number, so a resumed run continues the same pass."""
    round_number, position = divmod(step, STEPS_PER_ROUND)
    order = candidates[torch.randperm(len(candidates), generator=torch.Generator().manual_seed(ARGS.seed + round_number))]
    batch = order[position * ARGS.qwen_batch:(position + 1) * ARGS.qwen_batch]
    generator = torch.Generator().manual_seed(1_000_003 * (ARGS.seed + 1) + step)
    hidden = torch.zeros(NUM_NODES, dtype=torch.bool)
    hidden[candidates[torch.randperm(len(candidates), generator=generator)[:ARGS.hidden_per_step - len(batch)]]] = True
    hidden[batch] = True
    in_batch = torch.zeros(NUM_NODES, dtype=torch.bool)
    in_batch[batch] = True
    hidden, in_batch = hidden.to(DEVICE), in_batch.to(DEVICE)
    negatives = torch.randint(NUM_NODES, (ARGS.negatives,), generator=generator).to(DEVICE)

    batch_gpu = batch.to(DEVICE)
    node_ids, local, links, queries, negatives = prepare_step(hidden, negatives, batch_gpu)
    inputs, fresh = features[node_ids], None
    if ARGS.train_qwen:
        fresh = embed(batch.numpy()).requires_grad_()
        inputs = inputs.index_copy(0, local[batch_gpu], fresh)
    z = encoder.propagate(inputs, *links)
    mine = in_batch[node_ids[queries[0]]]
    losses = [link_loss(z, decoder, [q[m] for q in queries], negatives) for m in (mine, ~mine) if m.any()]
    gnn_optimizer.zero_grad()
    sum(losses).backward()
    torch.nn.utils.clip_grad_norm_(gnn_parameters, 1.0)
    gnn_optimizer.step()

    if ARGS.train_qwen:
        # Run the same texts again in groups, now with gradients, and pass the error on to LoRA.
        qwen_optimizer.zero_grad()
        batch_np = batch.numpy()
        for rows_ in token_groups(batch_np, ARGS.train_tokens):
            error = fresh.grad[torch.from_numpy(rows_).to(DEVICE)]
            scaler.scale((run_qwen(batch_np[rows_]) * error).sum()).backward()
        scaler.unscale_(qwen_optimizer)
        torch.nn.utils.clip_grad_norm_(lora.values(), 1.0)
        scaler.step(qwen_optimizer)
        scaler.update()
    for scheduler in schedulers:
        scheduler.step()
    return losses[0].item(), len(node_ids), len(links[0])


step, best_mrr, history, features_file = 0, stage1["valid"]["mrr"], [], None
if (OUT / "checkpoint.pt").exists():
    checkpoint = torch.load(OUT / "checkpoint.pt", map_location="cpu", weights_only=True)
    assert checkpoint["total_steps"] == TOTAL_STEPS and checkpoint["train_qwen"] == ARGS.train_qwen, \
        "settings changed since the checkpoint"
    for name, item in stateful.items():
        item.load_state_dict(checkpoint[name])
    load_lora(checkpoint["lora"])
    step, best_mrr, history, features_file = (checkpoint[k] for k in ("step", "best_mrr", "history", "features_file"))
    if features_file:
        features.copy_(torch.from_numpy(np.load(OUT / features_file)))
    log(f"resuming stage 2 at step {step:,}/{TOTAL_STEPS:,} (vectors: {features_file or 'saved'})")

stop_at = min(TOTAL_STEPS, ARGS.max_stage2_steps) if ARGS.max_stage2_steps else TOTAL_STEPS
started, first_step, last_save, recent = time.time(), step, time.time(), []
while step < stop_at:
    if elapsed_hours() > ARGS.max_hours:
        log("time limit reached")
        break
    loss, sub_nodes, sub_links = training_step(step)
    recent.append(loss)
    step += 1
    done = step - first_step
    if done in (1, 5, 20) or step % 100 == 0:
        per_step = (time.time() - started) / done
        log(f"stage 2 step {step:,}/{TOTAL_STEPS:,}  loss {np.mean(recent[-100:]):.4f}  subgraph {sub_nodes:,}/"
            f"{sub_links:,}  {per_step:.2f} s/step, {per_step * STEPS_PER_ROUND / 3600:.1f} h per round, "
            f"about {per_step * (stop_at - step) / 3600:.1f} h of steps left{gpu_memory()}")

    if step % STEPS_PER_ROUND == 0 or step == stop_at:
        round_number = math.ceil(step / STEPS_PER_ROUND)
        if ARGS.train_qwen:
            log(f"round {round_number}: embedding all entities with the updated Qwen")
            refresh_features(features)
            features_file = f"features_round{round_number}.npy"
            save_array_atomic(features, OUT / features_file)
        metrics = evaluate(encoder, decoder, features, "valid")
        history.append({"round": round_number, "step": step, "loss": float(np.mean(recent)), **metrics})
        log(f"round {round_number}/{ARGS.rounds}  valid {short(metrics)}  (best so far {best_mrr:.4f}, "
            f"{metrics['seconds']} s){gpu_memory()}")
        recent = []
        if metrics["mrr"] > best_mrr:
            best_mrr = metrics["mrr"]
            save_atomic({"train_qwen": ARGS.train_qwen, "round": round_number, "valid": metrics,
                         "encoder": encoder.state_dict(), "decoder": decoder.state_dict(), "lora": lora_state(),
                         "features_file": features_file}, OUT / "best_stage2.pt")
        save_checkpoint()
        last_save = time.time()
    elif time.time() - last_save > ARGS.checkpoint_minutes * 60:
        save_checkpoint()
        last_save = time.time()

if step < stop_at:
    save_checkpoint()
    log("NOT FINISHED: submit the same job again to continue")
    sys.exit(0)


# ---------------------------------------------------------------- test results
log("training finished; test evaluation")
del qwen, lora
torch.cuda.empty_cache() if DEVICE.type == "cuda" else None
results = {"settings": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(ARGS).items()},
           "graph": {k: meta[k] for k in ("nodes", "edges", "edges_by_split", "nodes_by_split") if k in meta}}
features.copy_(saved_cpu.to(DEVICE))
encoder.load_state_dict(stage1["encoder"])
decoder.load_state_dict(stage1["decoder"])
results["stage1_frozen_qwen"] = {"best_step": stage1["step"], "valid": stage1["valid"],
                                 "test": evaluate(encoder, decoder, features, "test", details=True),
                                 "history": stage1["history"]}
log(f"test, stage 1: {short(results['stage1_frozen_qwen']['test'])}")
best = torch.load(OUT / "best_stage2.pt", map_location="cpu", weights_only=True) if (OUT / "best_stage2.pt").exists() else None
if best:
    encoder.load_state_dict(best["encoder"])
    decoder.load_state_dict(best["decoder"])
    if best["features_file"]:
        features.copy_(torch.from_numpy(np.load(OUT / best["features_file"])))
    results["stage2"] = {"best_round": best["round"], "train_qwen": ARGS.train_qwen, "valid": best["valid"],
                         "test": evaluate(encoder, decoder, features, "test", details=True), "history": history}
    log(f"test, stage 2: {short(results['stage2']['test'])}")
else:
    results["stage2"] = {"best_round": None, "history": history}
    log("stage 2 never beat stage 1 on validation, so the final vectors come from stage 1")
(OUT / "results.json").write_text(json.dumps(results, indent=2))

if ARGS.final_embeddings:
    log("writing final entity vectors")
    save_array_atomic(encode_full(encoder, features), OUT / "entity_embeddings.npy")
    save_array_atomic(encode_full(encoder, features, splits=("train", "valid", "test")), OUT / "entity_embeddings_all_links.npy")
    if best and best["features_file"]:
        shutil.copy(OUT / best["features_file"], OUT / "qwen_vectors_best.npy")
log(f"done in {elapsed_hours():.1f} h")
