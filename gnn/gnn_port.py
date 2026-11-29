"""The KAI-Alpha GNN (graph U-Net, grid mode) as in the uploaded KAI_alpha-main/kai/models/gnn, reduced to what the
tendency-core arms need (3 or 4 levels, k per level; any device). The layer classes (MLP, LocalGraphAttention(Block), MeanMaxPool, ParentUnpoolFuse) and the U-Net loop
(GraphUNetProcessor.forward) are copied from layers.py / pooling.py / processor.py unchanged in their arithmetic.
The graph: the same level shapes, pooling maps (make_parent_index_pool_map), coarse coordinates (coarsen_coords) and
6-D edge features (edge_features) as latlon_graph.py; the neighbours are a plain spherical kNN (k=8) instead of the
hybrid row-aware kNN (only near the poles the two differ).
Not ported: the L0 refine's learnable residual scale of configs/architecture/gnn/1p5_h192.yaml (plain blocks here)."""

import math

import torch
import torch.nn.functional as F
from scipy.spatial import cKDTree
from torch import nn
from torch.utils.checkpoint import checkpoint

CKPT = False  # gnn_cfg.CKPT: the activations of an attention block are recomputed in the backward pass


# ---------------------------------------------------------------- layers.py
class MLP(nn.Module):
    def __init__(self, dim, ratio=4):
        super().__init__()
        hidden = int(dim * ratio)
        self.net = nn.Sequential(nn.Linear(dim, hidden), nn.GELU(), nn.Linear(hidden, dim))

    def forward(self, x):
        return self.net(x)


class LocalGraphAttention(nn.Module):
    def __init__(self, dim, edge_dim=6, heads=4):
        super().__init__()
        self.dim, self.heads, self.head_dim, self.edge_dim = int(dim), int(heads), dim // heads, int(edge_dim)
        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)
        self.edge_k = nn.Linear(edge_dim, dim)
        self.edge_v = nn.Linear(edge_dim, dim)
        self.edge_bias = nn.Linear(edge_dim, heads)
        self.out_proj = nn.Linear(dim, dim)

    def forward(self, h, graph):
        bsz, num_nodes, dim = h.shape
        kn = graph.k
        src = graph.edge_index[0].reshape(num_nodes, kn)
        q = self.q_proj(h).reshape(bsz, num_nodes, self.heads, self.head_dim)
        k = self.k_proj(h).reshape(bsz, num_nodes, self.heads, self.head_dim)
        v = self.v_proj(h).reshape(bsz, num_nodes, self.heads, self.head_dim)
        edge_attr = graph.edge_attr.reshape(num_nodes, kn, -1)
        edge_k = self.edge_k(edge_attr).reshape(num_nodes, kn, self.heads, self.head_dim)
        edge_v = self.edge_v(edge_attr).reshape(num_nodes, kn, self.heads, self.head_dim)
        edge_bias = self.edge_bias(edge_attr).reshape(num_nodes, kn, self.heads)
        k_src = k[:, src]
        scores = (q[:, :, None] * (k_src + edge_k[None])).sum(dim=-1) / math.sqrt(self.head_dim)
        scores = scores + edge_bias[None]
        attn = torch.softmax(scores, dim=2)
        v_src = v[:, src]
        out = (attn[..., None] * (v_src + edge_v[None])).sum(dim=2)
        return self.out_proj(out.reshape(bsz, num_nodes, dim))


class LocalGraphAttentionBlock(nn.Module):
    def __init__(self, dim, edge_dim=6, heads=4, mlp_ratio=4):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = LocalGraphAttention(dim, edge_dim=edge_dim, heads=heads)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = MLP(dim, ratio=mlp_ratio)

    def _fwd(self, h, graph):
        h = h + self.attn(self.norm1(h), graph)
        h = h + self.mlp(self.norm2(h))
        return h

    def forward(self, h, graph):
        if CKPT and torch.is_grad_enabled() and h.requires_grad:
            return checkpoint(self._fwd, h, graph, use_reentrant=False)
        return self._fwd(h, graph)


# ---------------------------------------------------------------- pooling.py
class MeanMaxPool(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.proj = nn.Linear(2 * dim, dim)

    def forward(self, h_fine, pool_map, num_coarse):
        bsz, _, dim = h_fine.shape
        mean = torch.zeros(bsz, num_coarse, dim, dtype=h_fine.dtype, device=h_fine.device)
        mean.index_add_(1, pool_map, h_fine)
        counts = torch.bincount(pool_map, minlength=num_coarse).to(h_fine.dtype)
        mean = mean / counts.clamp_min(1.0).view(1, -1, 1)
        maxv = torch.full((bsz, num_coarse, dim), -torch.inf, dtype=h_fine.dtype, device=h_fine.device)
        index = pool_map.view(1, -1, 1).expand(bsz, -1, dim)
        maxv.scatter_reduce_(1, index, h_fine, reduce="amax", include_self=True)
        maxv = torch.where(torch.isfinite(maxv), maxv, torch.zeros_like(maxv))
        return self.proj(torch.cat([mean, maxv], dim=-1))


class ParentUnpoolFuse(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.fuse = nn.Sequential(nn.Linear(2 * dim, dim), nn.GELU(), nn.Linear(dim, dim))

    def forward(self, h_coarse, parent_map, h_skip):
        return self.fuse(torch.cat([h_skip, h_coarse[:, parent_map, :]], dim=-1))


def mean_pool(x, pool_map, num_coarse):
    """The mean half of MeanMaxPool without its linear: a field (B, N, C) restricted to the parents."""
    out = torch.zeros(x.shape[0], num_coarse, x.shape[2], dtype=x.dtype, device=x.device)
    out.index_add_(1, pool_map, x)
    return out / torch.bincount(pool_map, minlength=num_coarse).to(x.dtype).clamp_min(1.0).view(1, -1, 1)


# ---------------------------------------------------------------- graph (latlon_graph.py)
class Level:
    def __init__(self, lat_lon, k):
        xyz = torch.stack([torch.cos(lat_lon[:, 0]) * torch.cos(lat_lon[:, 1]),
                           torch.cos(lat_lon[:, 0]) * torch.sin(lat_lon[:, 1]), torch.sin(lat_lon[:, 0])], -1)
        _, nb = cKDTree(xyz.numpy()).query(xyz.numpy(), k=k + 1)
        nb = torch.as_tensor(nb[:, 1:], dtype=torch.long)  # without the node itself (include_self_loops false)
        n = len(xyz)
        self.num_nodes, self.k = n, k
        self.edge_index = torch.stack([nb.reshape(-1), torch.arange(n).repeat_interleave(k)])
        self.edge_attr = edge_features(lat_lon, self.edge_index)
        self.lat_lon = lat_lon

    def to(self, dev):
        self.edge_index, self.edge_attr = self.edge_index.to(dev), self.edge_attr.to(dev)
        return self


def edge_features(lat_lon, edge_index):
    src, dst = edge_index
    lat_i, lon_i, lat_j, lon_j = lat_lon[dst, 0], lat_lon[dst, 1], lat_lon[src, 0], lat_lon[src, 1]
    dlon = torch.atan2(torch.sin(lon_j - lon_i), torch.cos(lon_j - lon_i))
    dlat = lat_j - lat_i
    cc = (torch.sin(lat_i) * torch.sin(lat_j) + torch.cos(lat_i) * torch.cos(lat_j) * torch.cos(dlon)).clamp(-1, 1)
    y = torch.sin(dlon) * torch.cos(lat_j)
    x = torch.cos(lat_i) * torch.sin(lat_j) - torch.sin(lat_i) * torch.cos(lat_j) * torch.cos(dlon)
    b = torch.atan2(y, x)
    return torch.stack([torch.acos(cc), torch.sin(b), torch.cos(b), dlat, torch.sin(dlon), torch.cos(dlon)], -1).float()


def parent_map(fh, fw, ch, cw):
    fi = torch.arange(fh).repeat_interleave(fw)
    fj = torch.arange(fw).repeat(fh)
    pi = torch.div(fi * ch, fh, rounding_mode="floor").clamp_max(ch - 1)
    pj = torch.div(fj * cw, fw, rounding_mode="floor").clamp_max(cw - 1)
    return (pi * cw + pj).long()


def build_graph(lat_deg, lon_deg, levels=3, k=(8, 8, 8)):
    """Level 0 = the data grid; each coarser level = ceil(H/2) x ceil(W/2) with the children's mean position."""
    la, lo = torch.meshgrid(torch.deg2rad(torch.as_tensor(lat_deg, dtype=torch.float64)),
                            torch.deg2rad(torch.as_tensor(lon_deg, dtype=torch.float64)), indexing="ij")
    ll = torch.stack([la.reshape(-1), lo.reshape(-1)], -1)
    shapes, lls, pools = [(len(lat_deg), len(lon_deg))], [ll], []
    for _ in range(levels - 1):
        fh, fw = shapes[-1]
        ch, cw = math.ceil(fh / 2), math.ceil(fw / 2)
        pm = parent_map(fh, fw, ch, cw)
        f = lls[-1]
        xyz = torch.stack([torch.cos(f[:, 0]) * torch.cos(f[:, 1]), torch.cos(f[:, 0]) * torch.sin(f[:, 1]),
                           torch.sin(f[:, 0])], -1)
        c = torch.zeros(ch * cw, 3, dtype=xyz.dtype).index_add_(0, pm, xyz)
        c = F.normalize(c / torch.bincount(pm, minlength=ch * cw).to(c.dtype)[:, None], dim=-1)
        lls.append(torch.stack([torch.asin(c[:, 2].clamp(-1, 1)), torch.atan2(c[:, 1], c[:, 0])], -1))
        shapes.append((ch, cw))
        pools.append(pm)
    return [Level(l, kk) for l, kk in zip(lls, k)], pools, shapes


def graph_to(graph, dev):
    """The levels' edges and the pool maps on the model's device (they are plain tensors, not buffers)."""
    levels, pools, shapes = graph
    return [l.to(dev) for l in levels], [p.to(dev) for p in pools], shapes


# ---------------------------------------------------------------- the network (model.py, grid mode) + the core
class GNN(nn.Module):
    """KAIGNN in grid mode: node features [previous | current | data features] -> embed -> encoder block (L0) ->
    graph U-Net (down: blocks per level, mean+max pool; up: unpool + skip fusion + refine) -> decoder block ->
    head = the normalized change; next = current + change * delta_std.

    ``core_at`` (the check): where the tendency core's tau = (c(x) - x) / s enters, restricted to the level's nodes
    by the pool maps' means and lifted to the width by a zero-initialized linear:
        None      not at all (the GNN as it is)
        "bottom"  the coarsest level, before its blocks (the bottom of the U-Net)
        "after"   the coarsest level, after its blocks, just before the first unpooling
    ``sgate``: the learned output mix of our stcg / stxg, o + g (c - o), g per node and channel from the last features
    (zero-initialized head on top of g0)."""

    def __init__(self, graph, pools, n_state, n_aux, dim=96, heads=4, down=(2, 2, 1), up=(1, 1), delta_std=None,
                 core_at=None, sgate=False, g0=0.0):
        super().__init__()
        self.levels, self.pools = graph, pools
        self.n_lev = len(down)
        ed = 6
        self.embed = nn.Linear(2 * n_state + n_aux, dim)
        self.encoder = nn.ModuleList([LocalGraphAttentionBlock(dim, ed, heads)])
        for i, n in enumerate(down):
            if i:
                setattr(self, f"pool{i - 1}{i}", MeanMaxPool(dim))
            setattr(self, f"l{i}_blocks", nn.ModuleList([LocalGraphAttentionBlock(dim, ed, heads) for _ in range(n)]))
        for i in reversed(range(self.n_lev - 1)):
            setattr(self, f"unpool{i + 1}{i}", ParentUnpoolFuse(dim))
            setattr(self, f"refine{i}", nn.ModuleList([LocalGraphAttentionBlock(dim, ed, heads) for _ in range(up[i])]))
        self.decoder = nn.ModuleList([LocalGraphAttentionBlock(dim, ed, heads)])
        self.head = nn.Linear(dim, n_state)
        self.register_buffer("delta_std", torch.ones(n_state) if delta_std is None else torch.as_tensor(delta_std))
        self.core_at = core_at
        if core_at:
            self.core_proj = nn.Linear(n_state, dim)
            nn.init.zeros_(self.core_proj.weight)
            nn.init.zeros_(self.core_proj.bias)
        self.sgate = sgate
        if sgate:
            self.g0 = nn.Parameter(torch.full((n_state,), float(g0)))
            self.gate_head = nn.Linear(dim, n_state)
            nn.init.zeros_(self.gate_head.weight)
            nn.init.zeros_(self.gate_head.bias)
        self.log = None

    def restrict(self, f, to):
        """(B, N0, C) on the data grid -> (B, N_to, C): the means over the children, level by level (MeanMaxPool's
        mean without its linear), i.e. the block mean of the field."""
        for i in range(to):
            f = mean_pool(f, self.pools[i], self.levels[i + 1].num_nodes)
        return f

    def forward(self, prev, cur, aux, tau=None, c=None):
        """prev, cur, tau, c: (B, N0, n_state) node fields; aux (B, N0, n_aux). Returns the next state (B, N0, n_state)."""
        h = self.embed(torch.cat([prev, cur, aux], -1))
        for b in self.encoder:
            h = b(h, self.levels[0])
        skips, bottom = [], self.n_lev - 1
        for i in range(self.n_lev):
            if i:
                h = getattr(self, f"pool{i - 1}{i}")(h, self.pools[i - 1], self.levels[i].num_nodes)
            if self.core_at == "bottom" and i == bottom:
                d = self.core_proj(self.restrict(tau, bottom))
                if self.log is not None:
                    self.log.append(float(d.detach().pow(2).mean().sqrt() / h.detach().pow(2).mean().sqrt()))
                h = h + d
            for b in getattr(self, f"l{i}_blocks"):
                h = b(h, self.levels[i])
            if self.core_at == "after" and i == bottom:
                h = h + self.core_proj(self.restrict(tau, bottom))
            skips.append(h)
        for i in reversed(range(self.n_lev - 1)):
            h = getattr(self, f"unpool{i + 1}{i}")(h, self.pools[i], skips[i])
            for b in getattr(self, f"refine{i}"):
                h = b(h, self.levels[i])
        for b in self.decoder:
            h = b(h, self.levels[0])
        o = cur + self.head(h) * self.delta_std
        if self.sgate:
            g = (self.g0 + self.gate_head(h)).clamp(0, 1)
            return o + g * (c - o)
        return o
