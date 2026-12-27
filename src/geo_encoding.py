"""Spherical location encoding, uncertainty-aware flooding, and edge spatial features."""

import math

import torch
from torch import nn

EARTH_RADIUS_KM = 6371.0


def latlon_to_unit_xyz(coords_deg):
    """Convert (..., 2) [lat, lon] in degrees to (..., 3) unit sphere vectors."""
    lat = torch.deg2rad(coords_deg[..., 0])
    lon = torch.deg2rad(coords_deg[..., 1])
    cos_lat = torch.cos(lat)
    return torch.stack([cos_lat * torch.cos(lon), cos_lat * torch.sin(lon), torch.sin(lat)], dim=-1)


def unit_xyz_to_latlon(xyz):
    """Convert (..., 3) vectors to (..., 2) [lat, lon] in degrees."""
    norm = xyz.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    unit = xyz / norm
    lat = torch.rad2deg(torch.asin(unit[..., 2].clamp(-1.0, 1.0)))
    lon = torch.rad2deg(torch.atan2(unit[..., 1], unit[..., 0]))
    return torch.stack([lat, lon], dim=-1)


class Sphere2VecEncoder(nn.Module):
    """Multi-scale spherical Fourier location encoder with masked embedding for ungrounded nodes."""

    def __init__(
        self,
        dim=1024,
        num_scales=16,
        hidden_dim=512,
        min_scale_km=0.1,
        max_scale_km=10000.0,
        use_uncertainty=True,
    ):
        super().__init__()
        self.dim = dim
        self.num_scales = num_scales
        scales = torch.exp(torch.linspace(math.log(max_scale_km), math.log(min_scale_km), num_scales))
        self.register_buffer("freqs", (EARTH_RADIUS_KM / scales).float())

        in_dim = 3 + 10 * num_scales
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, dim),
        )
        self.missing_geo_embedding = nn.Parameter(torch.randn(dim) * 0.02)
        self.use_uncertainty = use_uncertainty
        if use_uncertainty:
            self.hop_decay = nn.Parameter(torch.tensor(-1.0))
            self.disp_decay = nn.Parameter(torch.tensor(-1.0))
        self.gate = nn.Parameter(torch.zeros(1))

    def _encode_features(self, coords_deg, has_geo):
        coords_f32 = coords_deg.float()
        safe_coords = torch.where(has_geo[:, None], coords_f32, torch.zeros_like(coords_f32))
        xyz = latlon_to_unit_xyz(safe_coords)
        lat_rad = torch.deg2rad(safe_coords[:, 0:1])
        lon_rad = torch.deg2rad(safe_coords[:, 1:2])

        f = self.freqs[None, :]
        angles = torch.cat([
            lat_rad * f,
            lon_rad * f,
            xyz[:, 0:1] * f,
            xyz[:, 1:2] * f,
            xyz[:, 2:3] * f,
        ], dim=-1)
        return torch.cat([xyz, torch.sin(angles), torch.cos(angles)], dim=-1)

    def forward(self, coords_deg, has_geo, hop_distance=None, spatial_dispersion=None):
        feats = self._encode_features(coords_deg, has_geo)
        grounded = self.mlp(feats)

        if self.use_uncertainty and (hop_distance is not None or spatial_dispersion is not None):
            decay = torch.zeros(len(coords_deg), dtype=grounded.dtype, device=grounded.device)
            if hop_distance is not None:
                hop_val = hop_distance.clamp_min(0).to(grounded.dtype)
                decay = decay + nn.functional.softplus(self.hop_decay) * hop_val
            if spatial_dispersion is not None:
                decay = decay + nn.functional.softplus(self.disp_decay) * spatial_dispersion.to(grounded.dtype)
            grounded = grounded * torch.exp(-decay)[:, None]

        missing = self.missing_geo_embedding[None, :].to(grounded.dtype).expand(len(coords_deg), -1)
        out = torch.where(has_geo[:, None], grounded, missing)
        return torch.tanh(self.gate).to(out.dtype) * out


@torch.no_grad()
def compute_uncertainty_aware_flooding(
    edge_index,
    coords_deg,
    has_geo,
    num_nodes,
    max_hops=2,
    node_features=None,
    degree_penalty=0.0,
    text_temp=0.0,
):
    """Propagate coordinates outward from grounded nodes while tracking hop distance and dispersion."""
    device = coords_deg.device
    flood_coords = torch.where(has_geo[:, None], coords_deg.float(), torch.zeros(num_nodes, 2, device=device))
    hop_distance = torch.full((num_nodes,), -1, dtype=torch.long, device=device)
    hop_distance[has_geo] = 0
    spatial_dispersion = torch.zeros(num_nodes, dtype=torch.float32, device=device)
    reached = has_geo.clone()

    if max_hops <= 0 or edge_index.numel() == 0 or not has_geo.any():
        return {
            "coords_deg": flood_coords,
            "hop_distance": hop_distance,
            "spatial_dispersion": spatial_dispersion,
            "has_geo": reached,
        }

    xyz = torch.zeros(num_nodes, 3, dtype=torch.float32, device=device)
    xyz[has_geo] = latlon_to_unit_xyz(flood_coords[has_geo])

    src_all = torch.cat([edge_index[0], edge_index[1]])
    dst_all = torch.cat([edge_index[1], edge_index[0]])

    use_text = text_temp > 0.0 and node_features is not None
    use_degree = degree_penalty > 0.0
    weighted = use_text or use_degree
    log_deg = torch.log1p(torch.bincount(src_all, minlength=num_nodes).float()) if use_degree else None
    norm_feats = nn.functional.normalize(node_features.float(), dim=-1) if use_text else None

    for hop in range(1, max_hops + 1):
        active = reached[src_all] & (~reached[dst_all])
        if not active.any():
            break
        src_act = src_all[active]
        dst_act = dst_all[active]

        if not weighted:
            sum_xyz = torch.zeros(num_nodes, 3, dtype=torch.float32, device=device)
            sum_xyz.index_add_(0, dst_act, xyz[src_act])

            counts = torch.zeros(num_nodes, dtype=torch.float32, device=device)
            counts.index_add_(0, dst_act, torch.ones(len(dst_act), dtype=torch.float32, device=device))

            newly_reached = counts > 0
            if not newly_reached.any():
                break
            mean_xyz = sum_xyz[newly_reached] / counts[newly_reached, None]
        else:
            w_logits = torch.zeros(len(src_act), dtype=torch.float32, device=device)
            if norm_feats is not None:
                cos_sim = torch.empty(len(src_act), dtype=torch.float32, device=device)
                for start in range(0, len(src_act), 32768):
                    end = start + 32768
                    cos_sim[start:end] = (norm_feats[src_act[start:end]] * norm_feats[dst_act[start:end]]).sum(-1)
                w_logits = w_logits + cos_sim / text_temp
            if log_deg is not None:
                w_logits = w_logits - degree_penalty * log_deg[src_act]

            max_per_dst = torch.full((num_nodes,), -math.inf, dtype=torch.float32, device=device)
            max_per_dst = max_per_dst.scatter_reduce(0, dst_act, w_logits, "amax", include_self=True)
            exp_w = torch.exp(w_logits - max_per_dst[dst_act])
            sum_w = torch.zeros(num_nodes, dtype=torch.float32, device=device).index_add(0, dst_act, exp_w)
            newly_reached = sum_w > 0
            if not newly_reached.any():
                break
            weights = exp_w / sum_w[dst_act]

            weighted_xyz = torch.zeros(num_nodes, 3, dtype=torch.float32, device=device)
            weighted_xyz.index_add_(0, dst_act, weights[:, None] * xyz[src_act])
            mean_xyz = weighted_xyz[newly_reached]

        mean_norm = mean_xyz.norm(dim=-1).clamp(max=1.0)
        dispersion = (1.0 - mean_norm).clamp(0.0, 1.0)

        flood_coords[newly_reached] = unit_xyz_to_latlon(mean_xyz)
        xyz[newly_reached] = mean_xyz / mean_norm.clamp_min(1e-8)[:, None]
        hop_distance[newly_reached] = hop
        spatial_dispersion[newly_reached] = dispersion
        reached = reached | newly_reached

    return {
        "coords_deg": flood_coords,
        "hop_distance": hop_distance,
        "spatial_dispersion": spatial_dispersion,
        "has_geo": reached,
    }


@torch.no_grad()
def compute_edge_spatial_features(src, dst, coords_deg, has_geo, hop_distance=None, spatial_dispersion=None):
    """Compute vectorized Haversine log-distance and uncertainty metadata for directed edges."""
    device = coords_deg.device
    num_edges = len(src)
    if num_edges == 0:
        return {
            "edge_log_dist": torch.zeros(0, dtype=torch.float32, device=device),
            "edge_geo_valid": torch.zeros(0, dtype=torch.bool, device=device),
            "edge_hop_sum": torch.zeros(0, dtype=torch.float32, device=device),
            "edge_disp_sum": torch.zeros(0, dtype=torch.float32, device=device),
        }

    edge_geo_valid = has_geo[src] & has_geo[dst]
    c1 = torch.where(has_geo[src, None], coords_deg[src], torch.zeros(num_edges, 2, device=device))
    c2 = torch.where(has_geo[dst, None], coords_deg[dst], torch.zeros(num_edges, 2, device=device))

    lat1 = torch.deg2rad(c1[:, 0])
    lon1 = torch.deg2rad(c1[:, 1])
    lat2 = torch.deg2rad(c2[:, 0])
    lon2 = torch.deg2rad(c2[:, 1])

    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = torch.sin(dlat * 0.5).square() + torch.cos(lat1) * torch.cos(lat2) * torch.sin(dlon * 0.5).square()
    dist_km = 2.0 * EARTH_RADIUS_KM * torch.asin(torch.sqrt(a.clamp(0.0, 1.0)))

    edge_log_dist = torch.where(edge_geo_valid, torch.log1p(dist_km), torch.zeros_like(dist_km))

    if hop_distance is not None:
        hop_s = hop_distance[src].clamp_min(0).float() + hop_distance[dst].clamp_min(0).float()
        edge_hop_sum = torch.where(edge_geo_valid, hop_s, torch.zeros_like(hop_s))
    else:
        edge_hop_sum = torch.zeros(num_edges, dtype=torch.float32, device=device)

    if spatial_dispersion is not None:
        disp_s = spatial_dispersion[src].float() + spatial_dispersion[dst].float()
        edge_disp_sum = torch.where(edge_geo_valid, disp_s, torch.zeros_like(disp_s))
    else:
        edge_disp_sum = torch.zeros(num_edges, dtype=torch.float32, device=device)

    return {
        "edge_log_dist": edge_log_dist,
        "edge_geo_valid": edge_geo_valid,
        "edge_hop_sum": edge_hop_sum,
        "edge_disp_sum": edge_disp_sum,
    }
