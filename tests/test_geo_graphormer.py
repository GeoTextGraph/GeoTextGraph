"""Tests for Geo-Biased Graphormer, Sphere2VecEncoder, and uncertainty-aware flooding."""

import sys
from pathlib import Path

import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from geo_encoding import (
    Sphere2VecEncoder,
    compute_edge_spatial_features,
    compute_uncertainty_aware_flooding,
    latlon_to_unit_xyz,
)
from models import GEO_MODES, ComplExDecoder, EntityGraphEncoder, GeoLocationHead, RelationAttention


def test_backwards_compatibility():
    torch.manual_seed(0)
    enc = EntityGraphEncoder(num_relations=3, dim=64, layers=2, heads=8, use_checkpoint=False)
    x = torch.randn(10, 64)
    edge_index = torch.tensor([[0, 1, 2], [1, 2, 3]], dtype=torch.long)
    edge_type = torch.tensor([0, 1, 2], dtype=torch.long)

    out = enc(x, edge_index, edge_type)
    assert out.shape == (10, 64)
    assert torch.isfinite(out).all()

    empty_index = torch.empty(2, 0, dtype=torch.long)
    empty_type = torch.empty(0, dtype=torch.long)
    out_empty = enc(x, empty_index, empty_type)
    assert out_empty.shape == (10, 64)
    assert torch.isfinite(out_empty).all()


def test_uncertainty_aware_flooding():
    # Graph: 0 -> 1 -> 2, 3 -> 1 (antimeridian test), 4 -> 5 <- 6 (multi-location), 7 disconnected
    edge_index = torch.tensor(
        [
            [0, 1, 3, 4, 6],
            [1, 2, 1, 5, 5],
        ],
        dtype=torch.long,
    )
    coords_deg = torch.tensor(
        [
            [0.0, 179.0],   # 0: native
            [0.0, 0.0],     # 1: ungrounded (neighbors at +179 and -179 -> mean lon near +/-180)
            [0.0, 0.0],     # 2: ungrounded (2 hops from 0 & 3)
            [0.0, -179.0],  # 3: native
            [52.2, 21.0],   # 4: Warsaw
            [0.0, 0.0],     # 5: ungrounded (neighbors Warsaw & NYC -> high dispersion)
            [40.7, -74.0],  # 6: New York
            [0.0, 0.0],     # 7: disconnected
        ],
        dtype=torch.float32,
    )
    has_geo = torch.tensor([True, False, False, True, True, False, True, False])

    res = compute_uncertainty_aware_flooding(edge_index, coords_deg, has_geo, num_nodes=8, max_hops=2)
    assert res["hop_distance"][0] == 0
    assert res["hop_distance"][1] == 1
    assert res["hop_distance"][2] == 2
    assert res["hop_distance"][5] == 1
    assert res["hop_distance"][7] == -1
    assert not res["has_geo"][7]
    assert abs(res["coords_deg"][1, 1].item()) > 170.0, "Antimeridian spherical mean should stay near +/-180"
    assert res["spatial_dispersion"][5].item() > 0.1, "Multi-location node should have high spatial dispersion"
    assert res["spatial_dispersion"][0].item() == 0.0


def test_all_geo_modes_forward_backward():
    torch.manual_seed(42)
    num_nodes, num_relations, dim = 16, 4, 64
    x = torch.randn(num_nodes, dim)
    edge_index = torch.tensor([[0, 1, 2, 3, 4, 5], [1, 2, 3, 4, 5, 6]], dtype=torch.long)
    edge_type = torch.tensor([0, 1, 2, 3, 0, 1], dtype=torch.long)
    coords_deg = torch.randn(num_nodes, 2) * 30.0
    has_geo = torch.tensor([True, False, True, False, True, False, True, False] * 2)

    for mode in GEO_MODES:
        enc = EntityGraphEncoder(
            num_relations=num_relations,
            dim=dim,
            layers=2,
            heads=8,
            use_checkpoint=False,
            geo_mode=mode,
            geo_heads=4,
            flood_hops=2,
            use_centrality=True,
        )
        dec = ComplExDecoder(num_relations=num_relations, dim=dim)
        z = enc(x, edge_index, edge_type, coords_deg=coords_deg, has_geo=has_geo)
        assert z.shape == (num_nodes, dim)
        assert torch.isfinite(z).all()

        q = dec.query(z[:4], edge_type[:4], torch.tensor([True, False, True, False]))
        loss = (q * z[1:5]).sum(-1).square().mean()
        loss.backward()
        for name, param in list(enc.named_parameters()) + list(dec.named_parameters()):
            assert param.grad is not None, f"Missing gradient for {name} in mode={mode}"
            assert torch.isfinite(param.grad).all(), f"Non-finite gradient for {name} in mode={mode}"


def test_head_disentanglement():
    torch.manual_seed(7)
    attn = RelationAttention(dim=64, heads=8, dropout=0.0, num_relations=2, geo_heads=4)
    attn.eval()
    with torch.no_grad():
        attn.rel_spatial_scale.fill_(1.0)
        attn.rel_spatial_bias.fill_(0.5)

    x = torch.randn(4, 64)
    src = torch.tensor([0, 2], dtype=torch.long)
    dst = torch.tensor([1, 1], dtype=torch.long)
    edge_type = torch.tensor([0, 0], dtype=torch.long)
    relations = torch.randn(4, 64)

    spatial_a = {
        "edge_log_dist": torch.tensor([0.1, 8.0]),
        "edge_geo_valid": torch.tensor([True, True]),
        "edge_hop_sum": torch.tensor([0.0, 0.0]),
        "edge_disp_sum": torch.tensor([0.0, 0.0]),
    }
    spatial_b = {
        "edge_log_dist": torch.tensor([8.0, 0.1]),
        "edge_geo_valid": torch.tensor([True, True]),
        "edge_hop_sum": torch.tensor([0.0, 0.0]),
        "edge_disp_sum": torch.tensor([0.0, 0.0]),
    }

    # Isolate head outputs by checking per-head values before output mixing:
    # Run with value=I-like projection and inspect differences on dst=1
    out_a = attn(x, src, dst, edge_type, relations, **spatial_a).view(4, 8, 8)
    out_b = attn(x, src, dst, edge_type, relations, **spatial_b).view(4, 8, 8)

    geo_diff = (out_a[1, :4, :] - out_b[1, :4, :]).abs().max().item()
    sem_diff = (out_a[1, 4:, :] - out_b[1, 4:, :]).abs().max().item()
    assert geo_diff > 1e-3, f"Geo heads (0..3) should respond to edge distance, got {geo_diff}"
    assert sem_diff < 1e-6, f"Semantic heads (4..7) must be invariant to edge distance, got {sem_diff}"


def test_mini_inductive_training_loop():
    torch.manual_seed(123)
    num_nodes, num_relations, dim = 24, 3, 64
    features = torch.randn(num_nodes, dim)
    edge_index = torch.tensor(
        [
            [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11],
            [1, 2, 3, 4, 5, 0, 7, 8, 9, 10, 11, 6],
        ],
        dtype=torch.long,
    )
    edge_type = torch.arange(12) % num_relations
    coords_deg = torch.randn(num_nodes, 2) * 20.0
    has_geo = torch.arange(num_nodes) % 2 == 0

    enc = EntityGraphEncoder(
        num_relations=num_relations,
        dim=dim,
        layers=2,
        heads=8,
        use_checkpoint=False,
        geo_mode="hybrid",
        geo_heads=4,
        flood_hops=2,
        use_centrality=True,
    )
    dec = ComplExDecoder(num_relations=num_relations, dim=dim)
    geo_head = GeoLocationHead(dim=dim, hidden_dim=32)
    params = list(enc.parameters()) + list(dec.parameters()) + list(geo_head.parameters())
    opt = torch.optim.AdamW(params, lr=1e-2)

    losses = []
    for _ in range(6):
        hidden = torch.zeros(num_nodes, dtype=torch.bool)
        hidden[:4] = True
        geo_dropped = has_geo & (~hidden) & (torch.arange(num_nodes) % 4 == 0)
        step_has_geo = has_geo & (~hidden) & (~geo_dropped)
        visible = ~hidden[edge_index[0]] & ~hidden[edge_index[1]]

        z = enc(features, edge_index[:, visible], edge_type[visible], coords_deg=coords_deg, has_geo=step_has_geo)
        q = dec.query(z[edge_index[0]], edge_type, torch.ones(edge_index.shape[1], dtype=torch.bool))
        pos = (q * z[edge_index[1]]).sum(-1, keepdim=True)
        neg = q @ z[12:20].T
        lp_loss = nn.functional.cross_entropy(torch.cat([pos, neg], dim=1), torch.zeros(len(pos), dtype=torch.long))
        pred_xyz = geo_head(z[geo_dropped])
        target_xyz = latlon_to_unit_xyz(coords_deg[geo_dropped])
        aux_loss = (1.0 - (pred_xyz * target_xyz).sum(-1)).mean()
        loss = lp_loss + 0.5 * aux_loss

        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())

    assert losses[-1] < losses[0], f"Expected training loss to decrease: {losses}"


def test_cuda_amp_and_imports():
    import download_dbpedia
    import embed_entities

    assert hasattr(download_dbpedia, "main")
    assert hasattr(embed_entities, "resolve_device_and_dtype")

    if not torch.cuda.is_available():
        return

    device = torch.device("cuda")
    dtypes = [torch.float16]
    if torch.cuda.is_bf16_supported():
        dtypes.append(torch.bfloat16)

    for amp_dtype in dtypes:
        torch.manual_seed(0)
        enc = EntityGraphEncoder(
            num_relations=3,
            dim=64,
            layers=2,
            heads=8,
            use_checkpoint=True,
            geo_mode="hybrid",
            geo_heads=4,
            flood_hops=2,
            use_centrality=True,
            chunk_size=4,
        ).to(device)
        dec = ComplExDecoder(num_relations=3, dim=64).to(device)
        x = torch.randn(12, 64, device=device)
        edge_index = torch.tensor([[0, 1, 2, 3, 4, 5], [1, 2, 3, 4, 5, 6]], dtype=torch.long, device=device)
        edge_type = torch.tensor([0, 1, 2, 0, 1, 2], dtype=torch.long, device=device)
        coords_deg = torch.randn(12, 2, device=device) * 20.0
        has_geo = torch.tensor([True, False] * 6, device=device)

        with torch.amp.autocast("cuda", dtype=amp_dtype):
            z = enc(x, edge_index, edge_type, coords_deg=coords_deg, has_geo=has_geo)
            q = dec.query(z[:4], edge_type[:4], torch.tensor([True, False, True, False], device=device))
            loss = (q * z[1:5]).sum(-1).float().square().mean()

        loss.backward()
        assert torch.isfinite(z).all()
        for name, param in list(enc.named_parameters()) + list(dec.named_parameters()):
            assert param.grad is not None, f"Missing CUDA grad for {name} ({amp_dtype})"
            assert torch.isfinite(param.grad).all(), f"Non-finite CUDA grad for {name} ({amp_dtype})"


def test_text_and_degree_weighted_flooding():
    # 1) Hub suppression: target node 0 connected to hub 1 (deg 9) at (40, -100) and local city 2 (deg 1) at (52.2, 21.0)
    edges_src = [1, 2] + [1] * 8
    edges_dst = [0, 0] + list(range(3, 11))
    edge_index = torch.tensor([edges_src, edges_dst], dtype=torch.long)
    coords_deg = torch.zeros(11, 2)
    coords_deg[1] = torch.tensor([40.0, -100.0])
    coords_deg[2] = torch.tensor([52.2, 21.0])
    has_geo = torch.zeros(11, dtype=torch.bool)
    has_geo[1] = True
    has_geo[2] = True

    res_unif = compute_uncertainty_aware_flooding(edge_index, coords_deg, has_geo, num_nodes=11, max_hops=1)
    res_deg = compute_uncertainty_aware_flooding(
        edge_index, coords_deg, has_geo, num_nodes=11, max_hops=1, degree_penalty=1.5
    )
    dist_unif = (res_unif["coords_deg"][0] - coords_deg[2]).norm().item()
    dist_deg = (res_deg["coords_deg"][0] - coords_deg[2]).norm().item()
    assert dist_deg < dist_unif * 0.5, f"Degree penalty should pull node 0 toward low-deg city: {dist_deg} vs {dist_unif}"

    # 2) Text similarity outlier suppression (Paris vs St. Helena)
    edge_index2 = torch.tensor([[1, 2], [0, 0]], dtype=torch.long)
    coords2 = torch.tensor([[0.0, 0.0], [48.85, 2.35], [-15.96, -5.70]], dtype=torch.float32)
    has_geo2 = torch.tensor([False, True, True])
    feats2 = torch.tensor([[1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]], dtype=torch.float32)

    res2_unif = compute_uncertainty_aware_flooding(edge_index2, coords2, has_geo2, num_nodes=3, max_hops=1)
    res2_txt = compute_uncertainty_aware_flooding(
        edge_index2, coords2, has_geo2, num_nodes=3, max_hops=1, node_features=feats2, text_temp=0.15
    )
    assert (res2_txt["coords_deg"][0] - coords2[1]).norm().item() < 5.0
    assert res2_txt["spatial_dispersion"][0].item() < res2_unif["spatial_dispersion"][0].item()

    # 3) End-to-end EntityGraphEncoder forward/backward with weighted flooding
    torch.manual_seed(0)
    enc = EntityGraphEncoder(
        num_relations=2,
        dim=64,
        layers=2,
        heads=8,
        use_checkpoint=False,
        geo_mode="explicit",
        geo_heads=4,
        flood_hops=2,
        flood_degree_penalty=0.5,
        flood_text_temp=0.15,
    )
    x = torch.randn(11, 64)
    et = torch.zeros(edge_index.shape[1], dtype=torch.long)
    out = enc(x, edge_index, et, coords_deg=coords_deg, has_geo=has_geo)
    assert out.shape == (11, 64) and torch.isfinite(out).all()
    out.sum().backward()


if __name__ == "__main__":
    test_backwards_compatibility()
    test_uncertainty_aware_flooding()
    test_all_geo_modes_forward_backward()
    test_head_disentanglement()
    test_mini_inductive_training_loop()
    test_cuda_amp_and_imports()
    test_text_and_degree_weighted_flooding()
    print("ALL TESTS PASSED")
