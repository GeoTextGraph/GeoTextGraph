"""Relation-aware graph transformer encoder and ComplEx decoder.

The attention layer computes the same function as PyG TransformerConv with
edge_dim, concat=True and root_weight=False, as proposed in
docs/proposed_entity_embedding_model.md:

    alpha_ij = softmax_j((W_q x_i) . (W_k x_j + W_e r_ij) / sqrt(d_head))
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

CHUNK = 32768


class EdgeDot(torch.autograd.Function):
    """out[e, h] = sum_d a[ia[e], h, d] * b[ib[e], h, d], computed in edge chunks."""

    @staticmethod
    def forward(ctx, a, b, ia, ib):
        ctx.save_for_backward(a, b, ia, ib)
        out = a.new_empty(len(ia), a.shape[1])
        for start in range(0, len(ia), CHUNK):
            end = start + CHUNK
            out[start:end] = (a[ia[start:end]] * b[ib[start:end]]).sum(-1)
        return out

    @staticmethod
    def backward(ctx, grad):
        a, b, ia, ib = ctx.saved_tensors
        grad_a = torch.zeros_like(a) if ctx.needs_input_grad[0] else None
        grad_b = torch.zeros_like(b) if ctx.needs_input_grad[1] else None
        for start in range(0, len(ia), CHUNK):
            end = start + CHUNK
            g = grad[start:end, :, None]
            if grad_a is not None:
                grad_a.index_add_(0, ia[start:end], g * b[ib[start:end]])
            if grad_b is not None:
                grad_b.index_add_(0, ib[start:end], g * a[ia[start:end]])
        return grad_a, grad_b, None, None


class Aggregate(torch.autograd.Function):
    """out[n] = sum over edges e with dst[e] = n of w[e, h] * v[src[e], h, :]."""

    @staticmethod
    def forward(ctx, w, v, src, dst, num_nodes):
        ctx.save_for_backward(w, v, src, dst)
        out = v.new_zeros(num_nodes, *v.shape[1:])
        for start in range(0, len(src), CHUNK):
            end = start + CHUNK
            out.index_add_(0, dst[start:end], w[start:end, :, None] * v[src[start:end]])
        return out

    @staticmethod
    def backward(ctx, grad):
        w, v, src, dst = ctx.saved_tensors
        grad_w = EdgeDot.apply(grad, v, dst, src) if ctx.needs_input_grad[0] else None
        # grad_v keeps the shape of v, e.g. the relation table rather than the nodes.
        grad_v = None
        if ctx.needs_input_grad[1]:
            grad_v = torch.zeros_like(v)
            for start in range(0, len(src), CHUNK):
                end = start + CHUNK
                grad_v.index_add_(0, src[start:end], w[start:end, :, None] * grad[dst[start:end]])
        return grad_w, grad_v, None, None, None


def scatter_softmax(logits, index, num_nodes):
    heads = logits.shape[1]
    expanded = index[:, None].expand(-1, heads)
    maximum = torch.full((num_nodes, heads), -math.inf, dtype=logits.dtype, device=logits.device)
    maximum = maximum.scatter_reduce(0, expanded, logits.detach(), "amax", include_self=True)
    exp = torch.exp(logits - maximum[index])
    total = torch.zeros(num_nodes, heads, dtype=logits.dtype, device=logits.device).index_add(0, index, exp)
    return exp / total[index]


class RelationAttention(nn.Module):
    def __init__(self, dim, heads, dropout):
        super().__init__()
        self.heads, self.head_dim = heads, dim // heads
        self.query = nn.Linear(dim, dim)
        self.key = nn.Linear(dim, dim)
        self.value = nn.Linear(dim, dim)
        self.edge = nn.Linear(dim, dim, bias=False)
        self.dropout = dropout

    def forward(self, x, src, dst, edge_type, relations):
        n, h, d = x.shape[0], self.heads, self.head_dim
        q = self.query(x).view(n, h, d)
        k = self.key(x).view(n, h, d)
        v = self.value(x).view(n, h, d)
        r = self.edge(relations).view(-1, h, d)
        # Relation terms are computed per edge in chunks: a (nodes x relations x heads)
        # table would need 19 GB for a 1M-node subgraph with 658 relation directions.
        logits = EdgeDot.apply(q, k, dst, src) + EdgeDot.apply(q, r, dst, edge_type)
        alpha = scatter_softmax(logits / math.sqrt(d), dst, n)
        alpha = nn.functional.dropout(alpha, self.dropout, self.training)
        out = Aggregate.apply(alpha, v, src, dst, n) + Aggregate.apply(alpha, r, edge_type, dst, n)
        return out.reshape(n, h * d)


class GraphTransformerBlock(nn.Module):
    def __init__(self, dim, heads, dropout):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.attention = RelationAttention(dim, heads, dropout)
        self.ffn = nn.Sequential(nn.Linear(dim, 2 * dim), nn.GELU(), nn.Dropout(dropout), nn.Linear(2 * dim, dim))
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, src, dst, edge_type, relations):
        if len(src):
            x = x + self.dropout(self.attention(self.norm1(x), src, dst, edge_type, relations))
        return x + self.dropout(self.ffn(self.norm2(x)))


class EntityGraphEncoder(nn.Module):
    """Frozen Qwen vectors -> graph-aware entity vectors. Inverse edges get their own relation IDs."""

    def __init__(self, num_relations, dim=1024, layers=2, heads=8, dropout=0.1, use_checkpoint=True):
        super().__init__()
        self.num_relations = num_relations
        self.input_norm = nn.LayerNorm(dim)
        self.relation_embeddings = nn.Embedding(2 * num_relations, dim)
        self.blocks = nn.ModuleList(GraphTransformerBlock(dim, heads, dropout) for _ in range(layers))
        self.output_norm = nn.LayerNorm(dim)
        self.use_checkpoint = use_checkpoint

    def forward(self, features, edge_index, edge_type):
        src = torch.cat([edge_index[0], edge_index[1]])
        dst = torch.cat([edge_index[1], edge_index[0]])
        types = torch.cat([edge_type, edge_type + self.num_relations])
        return self.propagate(features, src, dst, types)

    def propagate(self, features, src, dst, types):
        """The same with explicit directed messages, e.g. from a sampled part of the graph."""
        relations = self.relation_embeddings.weight
        x = self.input_norm(features)
        for block in self.blocks:
            if self.use_checkpoint and self.training:
                x = checkpoint(block, x, src, dst, types, relations, use_reentrant=False)
            else:
                x = block(x, src, dst, types, relations)
        return self.output_norm(x)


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
