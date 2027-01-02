"""Relation-aware graph transformer encoder, geo-biased Graphormer extensions, and ComplEx decoder.

The attention layer computes the same function as PyG TransformerConv with
edge_dim, concat=True and root_weight=False, as proposed in
docs/proposed_entity_embedding_model.md:

    alpha_ij = softmax_j((W_q x_i) . (W_k x_j + W_e r_ij) / sqrt(d_head) + geo_bias_ij)
    out_i    = sum_j alpha_ij (W_v x_j + W_e r_ij)

TransformerConv materializes several (edges x 1024) tensors per layer, about 1 GB each
on this graph. Here the edge-wise products, including the relation terms, are computed
in chunks by custom autograd functions, so the memory per layer stays close to the
node tensors plus one (edges x heads) tensor.
"""

import math

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from geotextgraph.model.geo_encoding import (
    Sphere2VecEncoder,
    compute_edge_spatial_features,
    compute_uncertainty_aware_flooding,
)

CHUNK = 32768


def sum_dtype(dtype):
    """Sums of many edge terms use at least float32, also when the inputs are bf16/fp16."""
    return torch.promote_types(dtype, torch.float32)
GEO_MODES = ("none", "explicit", "implicit", "hybrid")


class EdgeDot(torch.autograd.Function):
    """out[e, h] = sum_d a[ia[e], h, d] * b[ib[e], h, d], computed in edge chunks."""

    @staticmethod
    def forward(ctx, a, b, ia, ib, chunk_size=CHUNK):
        ctx.save_for_backward(a, b, ia, ib)
        ctx.chunk_size = chunk_size
        out = a.new_empty(len(ia), a.shape[1])
        for start in range(0, len(ia), chunk_size):
            end = start + chunk_size
            out[start:end] = (a[ia[start:end]] * b[ib[start:end]]).sum(-1)
        return out

    @staticmethod
    def backward(ctx, grad):
        a, b, ia, ib = ctx.saved_tensors
        chunk_size = ctx.chunk_size
        grad_a = torch.zeros_like(a, dtype=sum_dtype(a.dtype)) if ctx.needs_input_grad[0] else None
        grad_b = torch.zeros_like(b, dtype=sum_dtype(b.dtype)) if ctx.needs_input_grad[1] else None
        for start in range(0, len(ia), chunk_size):
            end = start + chunk_size
            g = grad[start:end, :, None]
            if grad_a is not None:
                grad_a.index_add_(0, ia[start:end], (g * b[ib[start:end]]).to(grad_a.dtype))
            if grad_b is not None:
                grad_b.index_add_(0, ib[start:end], (g * a[ia[start:end]]).to(grad_b.dtype))
        return (None if grad_a is None else grad_a.to(a.dtype),
                None if grad_b is None else grad_b.to(b.dtype), None, None, None)


class Aggregate(torch.autograd.Function):
    """out[n] = sum over edges e with dst[e] = n of w[e, h] * v[src[e], h, :]."""

    @staticmethod
    def forward(ctx, w, v, src, dst, num_nodes, chunk_size=CHUNK):
        ctx.save_for_backward(w, v, src, dst)
        ctx.chunk_size = chunk_size
        out = v.new_zeros(num_nodes, *v.shape[1:], dtype=sum_dtype(v.dtype))
        for start in range(0, len(src), chunk_size):
            end = start + chunk_size
            out.index_add_(0, dst[start:end], (w[start:end, :, None] * v[src[start:end]]).to(out.dtype))
        return out.to(v.dtype)
        return out

    @staticmethod
    def backward(ctx, grad):
        w, v, src, dst = ctx.saved_tensors
        chunk_size = ctx.chunk_size
        grad_w = EdgeDot.apply(grad, v, dst, src, chunk_size) if ctx.needs_input_grad[0] else None
        # grad_v keeps the shape of v, e.g. the relation table rather than the nodes; many
        # edges add into each of the few relation rows.
        grad_v = None
        if ctx.needs_input_grad[1]:
            grad_v = torch.zeros_like(v, dtype=sum_dtype(v.dtype))
            for start in range(0, len(src), chunk_size):
                end = start + chunk_size
                grad_v.index_add_(0, src[start:end], (w[start:end, :, None] * grad[dst[start:end]]).to(grad_v.dtype))
            grad_v = grad_v.to(v.dtype)
        return grad_w, grad_v, None, None, None, None


def scatter_softmax(logits, index, num_nodes):
    heads = logits.shape[1]
    logits_f32 = logits.to(sum_dtype(logits.dtype))
    expanded = index[:, None].expand(-1, heads)
    maximum = torch.full((num_nodes, heads), -math.inf, dtype=logits_f32.dtype, device=logits.device)
    maximum = maximum.scatter_reduce(0, expanded, logits_f32.detach(), "amax", include_self=True)
    exp = torch.exp(logits_f32 - maximum[index])
    total = torch.zeros(num_nodes, heads, dtype=logits_f32.dtype, device=logits.device).index_add(0, index, exp)
    return (exp / total[index]).to(logits.dtype)


class RelationAttention(nn.Module):
    def __init__(self, dim, heads, dropout, num_relations=None, geo_heads=0, chunk_size=CHUNK):
        super().__init__()
        if geo_heads < 0 or geo_heads > heads:
            raise ValueError(f"geo_heads ({geo_heads}) must be between 0 and heads ({heads})")
        self.heads, self.head_dim = heads, dim // heads
        self.geo_heads = geo_heads
        self.chunk_size = chunk_size
        self.query = nn.Linear(dim, dim)
        self.key = nn.Linear(dim, dim)
        self.value = nn.Linear(dim, dim)
        self.edge = nn.Linear(dim, dim, bias=False)
        self.dropout = dropout
        if geo_heads > 0:
            if num_relations is None:
                raise ValueError("num_relations is required when geo_heads > 0")
            self.rel_spatial_scale = nn.Parameter(torch.zeros(2 * num_relations, geo_heads))
            self.rel_spatial_bias = nn.Parameter(torch.zeros(2 * num_relations, geo_heads))
            self.hop_decay = nn.Parameter(torch.tensor(-1.0))
            self.disp_decay = nn.Parameter(torch.tensor(-1.0))

    def compute_geo_bias(self, edge_type, edge_log_dist, edge_geo_valid, edge_hop_sum, edge_disp_sum):
        g = self.geo_heads
        valid = edge_geo_valid[:, None].to(edge_log_dist.dtype)
        decay = (
            nn.functional.softplus(self.hop_decay) * edge_hop_sum[:, None]
            + nn.functional.softplus(self.disp_decay) * edge_disp_sum[:, None]
        )
        conf = torch.exp(-decay) * valid
        scale = nn.functional.softplus(self.rel_spatial_scale[edge_type])
        offset = self.rel_spatial_bias[edge_type]
        return conf * (-scale * edge_log_dist[:, None] + offset)

    def forward(
        self,
        x,
        src,
        dst,
        edge_type,
        relations,
        edge_log_dist=None,
        edge_geo_valid=None,
        edge_hop_sum=None,
        edge_disp_sum=None,
    ):
        n, h, d = x.shape[0], self.heads, self.head_dim
        q = self.query(x).view(n, h, d)
        k = self.key(x).view(n, h, d)
        v = self.value(x).view(n, h, d)
        r = self.edge(relations.to(q.dtype)).view(-1, h, d)
        # Relation terms are computed per edge in chunks: a (nodes x relations x heads)
        # table would need 19 GB for a 1M-node subgraph with 658 relation directions.
        logits = (EdgeDot.apply(q, k, dst, src, self.chunk_size)
                  + EdgeDot.apply(q, r, dst, edge_type, self.chunk_size)) / math.sqrt(d)
        if self.geo_heads > 0 and edge_log_dist is not None:
            geo_bias = self.compute_geo_bias(edge_type, edge_log_dist, edge_geo_valid, edge_hop_sum, edge_disp_sum)
            g = self.geo_heads
            if g == h:
                logits = logits + geo_bias.to(logits.dtype)
            else:
                logits = torch.cat([logits[:, :g] + geo_bias.to(logits.dtype), logits[:, g:]], dim=1)
        alpha = scatter_softmax(logits, dst, n)
        alpha = nn.functional.dropout(alpha, self.dropout, self.training)
        out = (Aggregate.apply(alpha, v, src, dst, n, self.chunk_size)
               + Aggregate.apply(alpha, r, edge_type, dst, n, self.chunk_size))
        return out.reshape(n, h * d)


class GraphTransformerBlock(nn.Module):
    def __init__(self, dim, heads, dropout, num_relations=None, geo_heads=0, chunk_size=CHUNK):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.attention = RelationAttention(
            dim, heads, dropout, num_relations=num_relations, geo_heads=geo_heads, chunk_size=chunk_size
        )
        self.ffn = nn.Sequential(nn.Linear(dim, 2 * dim), nn.GELU(), nn.Dropout(dropout), nn.Linear(2 * dim, dim))
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        x,
        src,
        dst,
        edge_type,
        relations,
        edge_log_dist=None,
        edge_geo_valid=None,
        edge_hop_sum=None,
        edge_disp_sum=None,
    ):
        if len(src):
            attn_out = self.attention(
                self.norm1(x),
                src,
                dst,
                edge_type,
                relations,
                edge_log_dist=edge_log_dist,
                edge_geo_valid=edge_geo_valid,
                edge_hop_sum=edge_hop_sum,
                edge_disp_sum=edge_disp_sum,
            )
            x = x + self.dropout(attn_out)
        return x + self.dropout(self.ffn(self.norm2(x)))


class EntityGraphEncoder(nn.Module):
    """Frozen Qwen vectors -> graph-aware entity vectors. Inverse edges get their own relation IDs."""

    def __init__(
        self,
        num_relations,
        dim=1024,
        layers=2,
        heads=8,
        dropout=0.1,
        use_checkpoint=True,
        geo_mode="none",
        geo_heads=4,
        flood_hops=2,
        flood_degree_penalty=0.0,
        flood_text_temp=0.0,
        use_centrality=False,
        max_degree=128,
        chunk_size=CHUNK,
    ):
        super().__init__()
        if geo_mode not in GEO_MODES:
            raise ValueError(f"Unknown geo_mode {geo_mode!r}; expected one of {GEO_MODES}")
        self.num_relations = num_relations
        self.geo_mode = geo_mode
        self.flood_hops = flood_hops
        self.flood_degree_penalty = flood_degree_penalty
        self.flood_text_temp = flood_text_temp
        self.use_centrality = use_centrality
        self.max_degree = max_degree
        effective_geo_heads = geo_heads if geo_mode in ("explicit", "hybrid") else 0
        self.geo_heads = effective_geo_heads

        self.input_norm = nn.LayerNorm(dim)
        self.relation_embeddings = nn.Embedding(2 * num_relations, dim)
        if geo_mode in ("implicit", "hybrid"):
            self.geo_encoder = Sphere2VecEncoder(dim=dim, use_uncertainty=(geo_mode == "hybrid"))
        if use_centrality:
            self.in_degree_embedding = nn.Embedding(max_degree + 1, dim)
            self.out_degree_embedding = nn.Embedding(max_degree + 1, dim)
            self.centrality_gate = nn.Parameter(torch.zeros(1))
        self.blocks = nn.ModuleList(
            GraphTransformerBlock(
                dim,
                heads,
                dropout,
                num_relations=num_relations,
                geo_heads=effective_geo_heads,
                chunk_size=chunk_size,
            )
            for _ in range(layers)
        )
        self.output_norm = nn.LayerNorm(dim)
        self.use_checkpoint = use_checkpoint

    def forward(self, features, edge_index, edge_type, coords_deg=None, has_geo=None):
        src = torch.cat([edge_index[0], edge_index[1]])
        dst = torch.cat([edge_index[1], edge_index[0]])
        types = torch.cat([edge_type, edge_type + self.num_relations])
        num_nodes = features.shape[0]
        extra = None
        if self.use_centrality:
            # Degrees from the original direction: src/dst above hold both directions.
            in_deg = torch.bincount(edge_index[1], minlength=num_nodes).clamp(max=self.max_degree)
            out_deg = torch.bincount(edge_index[0], minlength=num_nodes).clamp(max=self.max_degree)
            extra = torch.tanh(self.centrality_gate) * (self.in_degree_embedding(in_deg) + self.out_degree_embedding(out_deg))

        edge_geo = None
        if self.geo_mode != "none" and coords_deg is not None and has_geo is not None:
            geo_input = None
            if self.geo_mode in ("explicit", "hybrid"):
                flooded = compute_uncertainty_aware_flooding(
                    edge_index,
                    coords_deg,
                    has_geo,
                    num_nodes,
                    max_hops=self.flood_hops,
                    node_features=features,
                    degree_penalty=self.flood_degree_penalty,
                    text_temp=self.flood_text_temp,
                )
                spatial = compute_edge_spatial_features(
                    src,
                    dst,
                    flooded["coords_deg"],
                    flooded["has_geo"],
                    flooded["hop_distance"],
                    flooded["spatial_dispersion"],
                )
                edge_geo = (spatial["edge_log_dist"], spatial["edge_geo_valid"], spatial["edge_hop_sum"],
                            spatial["edge_disp_sum"])
                if self.geo_mode == "hybrid":
                    geo_input = self.geo_encoder(
                        flooded["coords_deg"],
                        flooded["has_geo"],
                        flooded["hop_distance"],
                        flooded["spatial_dispersion"],
                    )
            elif self.geo_mode == "implicit":
                geo_input = self.geo_encoder(coords_deg, has_geo)
            if geo_input is not None:
                extra = geo_input if extra is None else extra + geo_input
        return self.propagate(features, src, dst, types, extra=extra, edge_geo=edge_geo)

    def propagate(self, features, src, dst, types, extra=None, edge_geo=None):
        """The same with explicit directed messages, e.g. from a sampled part of the graph.

        extra is added to the normalized input (centrality, location encoding); edge_geo is
        (edge_log_dist, edge_geo_valid, edge_hop_sum, edge_disp_sum) for the geo attention bias.
        """
        relations = self.relation_embeddings.weight
        x = self.input_norm(features)
        if extra is not None:
            x = x + extra.to(x.dtype)
        edge_log_dist, edge_geo_valid, edge_hop_sum, edge_disp_sum = edge_geo or (None, None, None, None)
        for block in self.blocks:
            if self.use_checkpoint and self.training:
                x = checkpoint(
                    block,
                    x,
                    src,
                    dst,
                    types,
                    relations,
                    edge_log_dist,
                    edge_geo_valid,
                    edge_hop_sum,
                    edge_disp_sum,
                    use_reentrant=False,
                )
            else:
                x = block(
                    x,
                    src,
                    dst,
                    types,
                    relations,
                    edge_log_dist=edge_log_dist,
                    edge_geo_valid=edge_geo_valid,
                    edge_hop_sum=edge_hop_sum,
                    edge_disp_sum=edge_disp_sum,
                )
        return self.output_norm(x)


class GeoLocationHead(nn.Module):
    """Auxiliary head predicting unit-sphere (x, y, z) coordinates from entity embeddings."""

    def __init__(self, dim=1024, hidden_dim=512):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 3),
        )

    def forward(self, x):
        xyz = self.net(x)
        return xyz / xyz.norm(dim=-1, keepdim=True).clamp_min(1e-8)


class ComplExDecoder(nn.Module):
    """score(h, r, t) = Re(<h, r, conj(t)>) with the 1024-d vectors read as 512 complex numbers."""

    def __init__(self, num_relations, dim=1024):
        super().__init__()
        self.relations = nn.Embedding(num_relations, dim)
        nn.init.normal_(self.relations.weight, std=1 / math.sqrt(dim // 2))

    def query(self, anchor, relation, predict_tail):
        """Vector u with score = u . [Re(c), Im(c)] for each candidate c on the missing side."""
        a_re, a_im = anchor.chunk(2, dim=-1)
        r_re, r_im = self.relations(relation).chunk(2, dim=-1)
        tail = torch.cat([a_re * r_re - a_im * r_im, a_re * r_im + a_im * r_re], dim=-1)
        head = torch.cat([r_re * a_re + r_im * a_im, r_re * a_im - r_im * a_re], dim=-1)
        return torch.where(predict_tail[:, None], tail, head)
