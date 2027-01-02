"""Offline ablation of text- and degree-weighted flooding and inspection of trained spatial weights.

Usage:
    python -m geotextgraph.evaluate.flooding
"""

import argparse
import json
from pathlib import Path

import torch
from torch import nn

from geotextgraph.data.graph import load_features
from geotextgraph.model.geo_encoding import EARTH_RADIUS_KM, compute_uncertainty_aware_flooding


def haversine_km(c1, c2):
    """Vectorized great-circle distance in km between [M, 2] degree coordinate tensors."""
    lat1, lon1 = torch.deg2rad(c1[:, 0]), torch.deg2rad(c1[:, 1])
    lat2, lon2 = torch.deg2rad(c2[:, 0]), torch.deg2rad(c2[:, 1])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = torch.sin(dlat * 0.5).square() + torch.cos(lat1) * torch.cos(lat2) * torch.sin(dlon * 0.5).square()
    return 2.0 * EARTH_RADIUS_KM * torch.asin(torch.sqrt(a.clamp(0.0, 1.0)))


def summarize_errors(errs):
    if errs.numel() == 0:
        nan = float("nan")
        return {"count": 0, "median_km": nan, "mean_km": nan, "p90_km": nan, "within_25km": nan, "within_100km": nan}
    errs = errs.double()
    return {
        "count": int(errs.numel()),
        "median_km": round(errs.median().item(), 2),
        "mean_km": round(errs.mean().item(), 2),
        "p90_km": round(errs.quantile(0.9).item(), 2),
        "within_25km": round((errs <= 25.0).double().mean().item(), 4),
        "within_100km": round((errs <= 100.0).double().mean().item(), 4),
    }


def run_flooding_ablation(graph, features, device, mask_fracs=(0.5, 0.8), seed=0, max_hops=2):
    num_nodes = graph["num_nodes"]
    edge_index = graph["train_edge_index"].to(device)
    coords_deg = graph["coords_deg"].to(device)
    has_geo = graph["has_geo"].to(device)
    feat_dev = features.to(device)

    train_mask = torch.zeros(num_nodes, dtype=torch.bool, device=device)
    train_mask[graph["train_nodes"].to(device)] = True
    grounded_train = (train_mask & has_geo).nonzero().squeeze(1)

    src_all = torch.cat([edge_index[0], edge_index[1]])
    dst_all = torch.cat([edge_index[1], edge_index[0]])

    configs = [
        ("uniform", 0.0, 0.0),
        ("degree_0.5", 0.5, 0.0),
        ("degree_1.0", 1.0, 0.0),
        ("text_0.15", 0.0, 0.15),
        ("text_0.05", 0.0, 0.05),
        ("text_0.15+deg_0.5", 0.5, 0.15),
        ("text_0.05+deg_1.0", 1.0, 0.05),
    ]

    gen = torch.Generator(device="cpu").manual_seed(seed)
    all_results = {}
    for frac in mask_fracs:
        perm = torch.randperm(len(grounded_train), generator=gen)
        n_mask = int(len(grounded_train) * frac)
        masked_nodes = grounded_train[perm[:n_mask].to(device)]
        eval_mask = torch.zeros(num_nodes, dtype=torch.bool, device=device)
        eval_mask[masked_nodes] = True
        visible_has_geo = has_geo & (~eval_mask)

        # Identify masked nodes with >= 2 visible grounded 1-hop neighbors.
        vis_geo_nbrs = torch.zeros(num_nodes, dtype=torch.long, device=device)
        vis_geo_nbrs.index_add_(0, dst_all, visible_has_geo[src_all].long())

        frac_key = f"mask_{int(frac * 100)}pct"
        all_results[frac_key] = {}
        print(f"\n=== Flooding Ablation ({frac_key}: masked {n_mask:,}/{len(grounded_train):,} grounded train nodes) ===")
        for name, deg_pen, txt_temp in configs:
            res = compute_uncertainty_aware_flooding(
                edge_index,
                coords_deg,
                visible_has_geo,
                num_nodes,
                max_hops=max_hops,
                node_features=feat_dev if txt_temp > 0 else None,
                degree_penalty=deg_pen,
                text_temp=txt_temp,
            )
            flooded_eval = eval_mask & res["has_geo"]
            multi_nbr_eval = flooded_eval & (vis_geo_nbrs >= 2)

            err_all = haversine_km(res["coords_deg"][flooded_eval], coords_deg[flooded_eval])
            err_multi = haversine_km(res["coords_deg"][multi_nbr_eval], coords_deg[multi_nbr_eval])
            s_all = summarize_errors(err_all)
            s_multi = summarize_errors(err_multi)
            all_results[frac_key][name] = {"all_flooded": s_all, "multi_neighbor": s_multi}
            print(
                f"  {name:18s} | all({s_all['count']:,}): med={s_all['median_km']:6.1f} km, "
                f"mean={s_all['mean_km']:6.1f} | multi>=2({s_multi['count']:,}): "
                f"med={s_multi['median_km']:6.1f} km, mean={s_multi['mean_km']:6.1f}, "
                f"<25km={s_multi['within_25km']:.3f}"
            )
    return all_results


def inspect_trained_models(graph, runs_dir):
    relations = graph["relations"]
    inspected = {}
    for run_name in ("explicit_geo", "hybrid_geo"):
        ckpt_path = runs_dir / run_name / "model.pt"
        if not ckpt_path.exists():
            continue
        state = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        enc = state["encoder"]
        info = {"step": int(state.get("step", -1))}

        if "geo_encoder.gate" in enc:
            info["geo_encoder_gate_tanh"] = round(torch.tanh(enc["geo_encoder.gate"]).item(), 5)
        if "centrality_gate" in enc:
            info["centrality_gate_tanh"] = round(torch.tanh(enc["centrality_gate"]).item(), 5)

        for layer_idx in (0, 1):
            prefix = f"blocks.{layer_idx}.attention."
            if prefix + "hop_decay" in enc:
                info[f"layer{layer_idx}_hop_decay"] = round(nn.functional.softplus(enc[prefix + "hop_decay"]).item(), 4)
                info[f"layer{layer_idx}_disp_decay"] = round(nn.functional.softplus(enc[prefix + "disp_decay"]).item(), 4)
            if prefix + "rel_spatial_scale" in enc:
                scales = nn.functional.softplus(enc[prefix + "rel_spatial_scale"])  # [2R, geo_heads]
                fwd = scales[:len(relations)].mean(dim=-1)
                inv = scales[len(relations):].mean(dim=-1)
                per_rel = {
                    rel: {"fwd": round(fwd[i].item(), 4), "inv": round(inv[i].item(), 4)}
                    for i, rel in enumerate(relations)
                }
                sorted_fwd = sorted(per_rel.items(), key=lambda kv: kv[1]["fwd"], reverse=True)
                info[f"layer{layer_idx}_top_fwd_relations"] = dict(sorted_fwd[:5])
                info[f"layer{layer_idx}_bottom_fwd_relations"] = dict(sorted_fwd[-4:])

        inspected[run_name] = info
        print(f"\n=== Learned Spatial Parameters: {run_name} ===")
        print(json.dumps(info, indent=2))
    return inspected


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--graph", type=Path, default=Path("ignore/graph/usa_geo_place"))
    parser.add_argument("--runs", type=Path, default=Path("ignore/runs"))
    parser.add_argument("--out", type=Path, default=Path("ignore/runs/flooding_study/results.json"))
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    graph = torch.load(args.graph / "graph.pt", weights_only=False)
    features = load_features(graph)

    flooding_results = run_flooding_ablation(graph, features, device, seed=args.seed)
    model_inspection = inspect_trained_models(graph, args.runs)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    payload = {"device": str(device), "flooding_ablation": flooding_results, "model_inspection": model_inspection}
    args.out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved {args.out}")


if __name__ == "__main__":
    main()
