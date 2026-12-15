"""Transformer blender (TFB) on top of the Kalman graph: the blend weights of the three layers (KAI GNN members,
tendency core islands, N-core) chosen per forecast from the state of the day, as a small residual on the Kalman
graph's fixed weights (gnn_kg.py, 2026-12-15).

The Kalman graph (KG) blends K worlds with fixed weights S0[lead, band j, channel, world k] (ridged BLUE on the fit
year). The TFB keeps that form and only tilts the weights per forecast:

    W[i, l, c, z, j, k] = S0[l, j, c, k] exp(delta[i, l, c, z, j, k]) / sum_k (...)      (sum over the worlds = 1)
    blend = sum_j sum_k W[.., z(row), j, k] x band j of world k                           (z = latitude zone of a row)

delta comes from one tiny transformer: the K x J (world, band) pairs of a forecast day are its tokens, read with
the lead, channel and latitude zone; a token's inputs are truth-free (known at forecast time): the world's band
anomaly energy, its distance from the KG blend in that band, the KG weight, and the band energy of the KG blend.
Attention lets every world's weight see how the other worlds agree on that day (e.g. a blocking day where the
GNN members and N-core part ways). The output layer starts at 0 (= the KG exactly), delta is capped (|delta| < cap)
and penalised, the model has a few thousand parameters (the 12-12 ladder: with ~120 fit forecasts larger blends
overfit).

Everything trains on per-forecast Gram matrices, never on fields: with v = W over the (k, j) pairs of a zone,
the area-weighted MSE of a forecast is sum_z v_z' E_z v_z, where E_z = sum over the zone's points of w e e' / (H W)
and e = band j of (world k - truth). The KG fit itself is the mean over forecasts of the band-diagonal blocks of E
summed over zones (= gnn_kg.error_covariance), so cross-fitted KG weights (inner folds) are cheap.

    python gnn_tfb.py grams --worlds d3m=.. d3B=.. m7_16=.. nc2=.. nc6=.. m128=.. m192=.. --years 2016 2017
    python gnn_tfb.py cv    --grid d=8,16 lam=0.01,0.1 steps=300,800      # contiguous 4-fold CV on the fit year
    python gnn_tfb.py fit   --d 16 --lam 0.1 --steps 300                 # train on the fit year -> tfb.pt
    python gnn_tfb.py test                                              # grams score + paired bootstrap vs the KG
    python gnn_tfb.py apply --years 2017                                # fields tfb_<year>.npy (67 channels, KG
                                                                        #   on the channels the TFB was not fit on)
Files go to GNN_OUT (grams_<year>.npz, tfb.pt, tfb_cv.json, tfb_test.json). Years: GNN_VAL_YEAR fit, GNN_TEST_YEAR test.
"""
import argparse
import itertools
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gnn_cfg as C  # noqa: E402
import gnn_kg as KG  # noqa: E402

NAMES, L = KG.NAMES, KG.L
EPS = 1e-6


# ------------------------------------------------------------------------------------------------------ grams
def zone_of(lat, edges):
    return np.digitize(np.asarray(lat), np.asarray(edges, np.float64))


def grams(ctx, worlds, year, cs, vnet, edges, chunk=4):
    """Per forecast i, lead l, channel c, zone z: E (error) and A (anomaly vs climatology) Gram matrices over the
    (world k, band j) pairs, index k * J + j. Returns a dict of numpy arrays."""
    W = KG.Worlds(ctx, worlds, year)
    names = W.names + ["clim"]
    lev, w = KG.WorldLevels(ctx.lat, vnet), KG.area_w(ctx.lat)
    zr = zone_of(ctx.lat, edges)
    Z, J, K, H, Wd = len(edges) + 1, vnet + 1, len(names), ctx.H, ctx.W
    M = torch.stack([torch.tensor(zr == q, dtype=torch.float32)[:, None] * w for q in range(Z)]).expand(Z, H, Wd)
    X = {n: W.world(n, cs) for n in names}
    T = W.truth(cs)
    N, Cc, KJ = len(W.ics), len(cs), K * J
    E = np.zeros((N, L, Cc, Z, KJ, KJ), np.float32)
    A = np.zeros((N, L, Cc, Z, KJ, KJ), np.float32)

    def gram(b):  # b (K, n, L, J, C, H, W) -> (n, L, C, Z, KJ, KJ)
        n = b.shape[1]
        b = b.permute(1, 2, 4, 0, 3, 5, 6).reshape(n, L, Cc, KJ, H, Wd)
        return torch.einsum("nlcahw,zhw,nlcbhw->nlczab", b, M, b).numpy() / (H * Wd)

    t0 = time.time()
    for i in range(0, N, chunk):
        x = torch.stack([torch.from_numpy(X[n][i:i + chunk]) for n in names])
        E[i:i + chunk] = gram(lev.bands(x - torch.from_numpy(T[i:i + chunk])[None]))
        A[i:i + chunk] = gram(lev.bands(x - torch.from_numpy(X["clim"][i:i + chunk])[None]))
    print(json.dumps(dict(grams=year, ics=N, sec=round(time.time() - t0))), flush=True)
    return dict(E=E, A=A, ics=W.ics, names=np.array(names), channels=np.array(cs), edges=np.array(edges, np.float64),
                vnet=np.array(vnet), lat=ctx.lat, std=ctx.std[cs])


def load_grams(y):
    g = np.load(os.path.join(C.OUT, f"grams_{y}.npz"))
    return {k: g[k] for k in g.files}


def fit_grams(a):
    """The grams of the fit years (--fit-years, default GNN_VAL_YEAR), forecasts of all of them in order: more fit
    years = more forecasts for the blender (the + version can run its worlds on 2012-2016, outside 1980-2011)."""
    ys = a.fit_years or [C.VAL_YEAR]
    gs = [load_grams(y) for y in ys]
    G = dict(gs[0])
    for k in ("E", "A", "ics"):
        G[k] = np.concatenate([g[k] for g in gs])
    for g in gs[1:]:
        assert list(g["names"]) == list(G["names"]) and list(g["channels"]) == list(G["channels"])
    G["years"] = ys
    return G


# ------------------------------------------------------------------------------------------- KG from the grams
def band_blocks(E, K, J):
    """(..., Z, KJ, KJ) -> (..., J, K, K): the band-diagonal blocks summed over the zones (= KG error covariance)."""
    e = E.sum(-3).reshape(*E.shape[:-3], K, J, K, J)
    return np.einsum("...kjqj->...jkq", e)


def kg_weights(E, idx, K, J, ridge=0.05):
    """S0 (L, J, C, K) fitted on the forecasts idx (gnn_kg.fit arithmetic)."""
    P = band_blocks(E[idx].astype(np.float64).mean(0), K, J)  # (L, C, J, K, K)
    S = KG.blue_weights(torch.from_numpy(P), ridge).numpy()   # (L, C, J, K)
    return S.transpose(0, 2, 1, 3)


def crossfit_S0(E, idx, K, J, folds=4, ridge=0.05):
    """Per forecast in idx: KG weights fitted on idx without its own contiguous fold. (len(idx), L, J, C, K)."""
    out = np.zeros((len(idx), L, J, E.shape[2], K), np.float32)
    for part in np.array_split(np.arange(len(idx)), folds):
        rest = np.setdiff1d(np.arange(len(idx)), part)
        out[part] = kg_weights(E, idx[rest], K, J, ridge)[None]
    return out


def mse_of(Wt, E):
    """Wt (N, L, C, Z, J, K) weights, E (N, L, C, Z, KJ, KJ) -> (N, L, C) MSE in z-units."""
    v = np.swapaxes(Wt, -1, -2).reshape(*Wt.shape[:-2], -1)  # index k * J + j
    return np.einsum("nlcza,nlczab,nlczb->nlc", v, E, v)


def bcast(S0, Z):
    """(N, L, J, C, K) -> (N, L, C, Z, J, K)."""
    return np.broadcast_to(S0.transpose(0, 1, 3, 2, 4)[:, :, :, None], (S0.shape[0], S0.shape[1], S0.shape[3], Z,
                                                                        S0.shape[2], S0.shape[4])).copy()


# ------------------------------------------------------------------------------------------------------ model
def features(A, W0, K, J):
    """Truth-free token inputs (N, L, C, Z, KJ, 4) from the anomaly Grams and the KG weights W0 (N, L, C, Z, J, K)."""
    a = A.reshape(*A.shape[:-2], K, J, K, J)
    Ab = np.einsum("...kjqj->...jkq", a)                       # (..., J, K, K) band blocks
    dg = np.einsum("...jkk->...jk", Ab)                        # world band anomaly energy
    s = W0
    As = np.einsum("...jkq,...jq->...jk", Ab, s)
    sAs = np.einsum("...jk,...jk->...j", As, s)                # KG blend band energy
    dev = np.maximum(dg - 2 * As + sAs[..., None], 0)          # distance of the world from the blend
    f = np.stack([np.log(dg + EPS), np.log(dev + EPS), np.log(s + 1e-3), np.broadcast_to(np.log(sAs + EPS)[..., None],
                                                                                        dg.shape)], -1)
    return np.swapaxes(f, -2, -3).reshape(*f.shape[:-3], K * J, 4)  # tokens k * J + j


class TFB(nn.Module):
    def __init__(self, K, J, C, Z, d=16, heads=2, layers=1, cap=1.0):
        super().__init__()
        self.K, self.J, self.cap = K, J, cap
        self.inp = nn.Linear(4, d)
        self.ek, self.ej, self.el, self.ec, self.ez = (nn.Embedding(n, d) for n in (K, J, L, C, Z))
        self.blocks = nn.ModuleList([nn.TransformerEncoderLayer(d, heads, 2 * d, dropout=0.0, batch_first=True,
                                                                norm_first=True) for _ in range(layers)])
        self.out = nn.Linear(d, 1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)
        self.register_buffer("kk", torch.arange(K).repeat_interleave(J))
        self.register_buffer("jj", torch.arange(J).repeat(K))
        self.register_buffer("fmu", torch.zeros(4))
        self.register_buffer("fsd", torch.ones(4))

    def forward(self, f, l, c, z):
        """f (B, KJ, 4), l c z (B,) -> delta (B, KJ)."""
        h = self.inp((f - self.fmu) / self.fsd) + (self.ek(self.kk) + self.ej(self.jj))[None] \
            + (self.el(l) + self.ec(c) + self.ez(z))[:, None]
        for b in self.blocks:
            h = b(h)
        return self.cap * torch.tanh(self.out(h)[..., 0] / self.cap)


def tilt(W0, delta, K, J):
    """W0 (B, J, K), delta (B, KJ) -> (B, J, K): S0 exp(delta), normalized over the worlds."""
    w = W0 * torch.exp(delta.reshape(-1, K, J).transpose(1, 2))
    return w / w.sum(-1, keepdim=True).clamp_min(1e-12)


def flat(x, Z):
    """(N, L, C, Z, ...) samples -> (N L C Z, ...), and the lead / channel / zone index of each."""
    N, Ld, Cc = x.shape[:3]
    ix = np.indices((N, Ld, Cc, Z)).reshape(4, -1)
    return x.reshape(-1, *x.shape[4:]), ix


def train(F, W0, E, norm, K, J, Cc, Z, d=16, layers=1, lam=0.1, steps=500, lr=3e-3, seed=0, cap=1.0, wd=1e-4):
    """F (N, L, C, Z, KJ, 4), W0 (N, L, C, Z, J, K), E (.., KJ, KJ), norm (L, C) base MSE: loss = mean relative MSE."""
    torch.manual_seed(seed)
    m = TFB(K, J, Cc, Z, d=d, layers=layers, cap=cap)
    f, ix = flat(F, Z)
    f = torch.tensor(f, dtype=torch.float32)
    m.fmu.copy_(f.mean((0, 1)))
    m.fsd.copy_(f.std((0, 1)) + 1e-6)
    w0 = torch.tensor(flat(W0, Z)[0], dtype=torch.float32)
    e = torch.tensor(flat(E, Z)[0], dtype=torch.float32)
    l, c, z = (torch.tensor(ix[q]) for q in (1, 2, 3))
    nrm = torch.tensor(norm, dtype=torch.float32)[l, c] / Z
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=wd)
    for _ in range(steps):
        dl = m(f, l, c, z)
        w = tilt(w0, dl, K, J)
        v = w.transpose(1, 2).reshape(len(w), -1)
        loss = (torch.einsum("ba,bac,bc->b", v, e, v) / nrm).mean() / Z + lam * (dl ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return m


@torch.no_grad()
def predict(models, F, W0, K, J, Z):
    """Mean of the members' tilted weights, (N, L, C, Z, J, K)."""
    f, ix = flat(F, Z)
    f = torch.tensor(f, dtype=torch.float32)
    w0 = torch.tensor(flat(W0, Z)[0], dtype=torch.float32)
    l, c, z = (torch.tensor(ix[q]) for q in (1, 2, 3))
    w = torch.stack([tilt(w0, m(f, l, c, z), K, J) for m in models]).mean(0)
    return w.numpy().reshape(W0.shape)


def fit_models(G, idx, cfg, seeds, folds=4, ridge=0.05):
    """Train cfg on the forecasts idx (KG weights cross-fitted inside idx as the base). Returns models, S0(idx)."""
    E, A = G["E"], G["A"]
    K, J, Z = len(G["names"]), int(G["vnet"]) + 1, E.shape[3]
    W0 = bcast(crossfit_S0(E, idx, K, J, folds, ridge), Z)
    F = features(A[idx], W0, K, J)
    norm = mse_of(W0, E[idx]).mean(0)
    ms = [train(F, W0, E[idx], norm, K, J, E.shape[2], Z, seed=s, **cfg) for s in seeds]
    return ms


def eval_models(G, ms, S0, idx):
    """Weights and MSE (N, L, C) of the models on forecasts idx with base KG weights S0 (L, J, C, K)."""
    E, A = G["E"], G["A"]
    K, J, Z = len(G["names"]), int(G["vnet"]) + 1, E.shape[3]
    W0 = bcast(np.broadcast_to(S0[None], (len(idx),) + S0.shape), Z)
    Wt = predict(ms, features(A[idx], W0, K, J), W0, K, J, Z)
    return Wt, mse_of(Wt, E[idx]), mse_of(W0, E[idx])


def zone_kg(G, idx, ridge=0.05):
    """Ablation: static KG weights per latitude zone (BLUE on each zone's band blocks), (Z, L, J, C, K)."""
    E = G["E"]
    K, J, Z = len(G["names"]), int(G["vnet"]) + 1, E.shape[3]
    out = []
    for q in range(Z):
        e = E[idx][:, :, :, q:q + 1].astype(np.float64).mean(0)
        P = band_blocks(e, K, J)
        out.append(KG.blue_weights(torch.from_numpy(P), ridge).numpy().transpose(0, 2, 1, 3))
    return np.stack(out)


def zone_W(Sz, n):
    """(Z, L, J, C, K) -> (n, L, C, Z, J, K)."""
    return np.broadcast_to(Sz.transpose(1, 3, 0, 2, 4)[None], (n,) + Sz.transpose(1, 3, 0, 2, 4).shape).copy()


def rm(mse, std):
    """(N, L, C) z-units -> RMSE (L, C) physical."""
    return np.sqrt(mse.mean(0)) * std[None]


LEADS = [0, 2, 4, 6, 9]


def show(name, r, G):
    cs = list(G["channels"])
    zi = cs.index(NAMES.index("z500")) if NAMES.index("z500") in cs else 0
    return f"{name:28s} z500 {r[LEADS, zi].round(1).tolist()}"


# --------------------------------------------------------------------------------------------------- commands
def cfg_of(a):
    return dict(d=a.d, layers=a.layers, lam=a.lam, steps=a.steps, lr=a.lr, cap=a.cap)


def cmd_grams(a):
    torch.set_num_threads(a.threads)
    ctx = KG.Ctx()
    ws = KG.parse_worlds(a.worlds)
    cs = KG.channel_list(a.channels)
    for y in a.years or [C.VAL_YEAR, C.TEST_YEAR]:
        p = os.path.join(C.OUT, f"grams_{y}.npz")
        if os.path.exists(p) and not a.force:
            print(f"{p} exists, skipped")
            continue
        g = grams(ctx, ws, y, cs, a.vnet, a.edges)
        np.savez(p + ".tmp.npz", worlds=np.array([f"{k}={v}" for k, v in ws.items()]), **g)
        os.replace(p + ".tmp.npz", p)


def cmd_cv(a):
    """Contiguous k-fold CV on the fit year: for every config, train on k-1 folds (KG cross-fitted inside them),
    score the held-out fold with the KG fitted on the k-1 folds as base. Also the static per-zone KG."""
    torch.set_num_threads(a.threads)
    G = fit_grams(a)
    N = len(G["ics"])
    K, J = len(G["names"]), int(G["vnet"]) + 1
    parts = np.array_split(np.arange(N), a.folds)
    grid = {k: v for k, v in (g.split("=") for g in a.grid)}
    keys = list(grid)
    base = cfg_of(a)
    res = []
    se_base = np.zeros((N, L, len(G["channels"])))
    se_zone = np.zeros_like(se_base)
    for f, te in enumerate(parts):
        tr = np.setdiff1d(np.arange(N), te)
        S0 = kg_weights(G["E"], tr, K, J, a.ridge)
        se_base[te] = mse_of(bcast(np.broadcast_to(S0[None], (len(te),) + S0.shape), G["E"].shape[3]), G["E"][te])
        se_zone[te] = mse_of(zone_W(zone_kg(G, tr, a.ridge), len(te)), G["E"][te])
    rb, rz = rm(se_base, G["std"]), rm(se_zone, G["std"])
    print(show("KG (CV)", rb, G), flush=True)
    print(show("zone KG (CV)", rz, G), flush=True)
    for vals in itertools.product(*[grid[k].split(",") for k in keys]):
        cfg = dict(base)
        for k, v in zip(keys, vals):
            cfg[k] = type(base[k])(float(v)) if k in base else v
        se = np.zeros_like(se_base)
        t0 = time.time()
        for f, te in enumerate(parts):
            tr = np.setdiff1d(np.arange(N), te)
            ms = fit_models(G, tr, cfg, range(a.seeds), a.folds - 1, a.ridge)
            _, se[te], _ = eval_models(G, ms, kg_weights(G["E"], tr, K, J, a.ridge), te)
        r = rm(se, G["std"])
        d = rb - r  # positive = better than the KG
        row = dict(cfg=cfg, rmse=r[LEADS].round(2).tolist(), gain=d[LEADS].round(2).tolist(),
                   mean_rel=round(float((se.mean(0) / se_base.mean(0)).mean()), 5), sec=round(time.time() - t0))
        res.append(row)
        print(show(json.dumps(cfg), r, G), "gain", d[LEADS, 0].round(2).tolist(), "rel", row["mean_rel"], flush=True)
    out = dict(years=G["years"], ics=N, folds=a.folds, channels=[NAMES[c] for c in G["channels"]],
               kg=rb[LEADS].round(2).tolist(), zone_kg=rz[LEADS].round(2).tolist(), runs=res)
    json.dump(out, open(os.path.join(C.OUT, f"{a.name or 'tfb_cv'}.json"), "w"), indent=1)


def cmd_fit(a):
    torch.set_num_threads(a.threads)
    G = fit_grams(a)
    N = len(G["ics"])
    K, J = len(G["names"]), int(G["vnet"]) + 1
    cfg = cfg_of(a)
    ms = fit_models(G, np.arange(N), cfg, range(a.seeds), a.folds, a.ridge)
    S0 = kg_weights(G["E"], np.arange(N), K, J, a.ridge)
    nparam = sum(p.numel() for p in ms[0].parameters())
    torch.save(dict(states=[m.state_dict() for m in ms], cfg=cfg, K=K, J=J, Z=G["E"].shape[3], C=G["E"].shape[2],
                    S0=S0, names=list(G["names"]), channels=list(G["channels"]), edges=list(G["edges"]),
                    vnet=int(G["vnet"]), ridge=a.ridge, fit_years=G["years"],
                    worlds=dict(str(w).split("=", 1) for w in G["worlds"]), nparam=nparam),
               os.path.join(C.OUT, f"{a.name or 'tfb'}.pt"))
    print(json.dumps(dict(saved=f"{a.name or 'tfb'}.pt", nparam=nparam, members=len(ms))), flush=True)


def load_tfb(path):
    d = torch.load(path, weights_only=False)
    ms = []
    for s in d["states"]:
        m = TFB(d["K"], d["J"], d["C"], d["Z"], d=d["cfg"]["d"], layers=d["cfg"]["layers"], cap=d["cfg"]["cap"])
        m.load_state_dict(s)
        m.eval()
        ms.append(m)
    return d, ms


def check(G, d):
    """The grams must hold the checkpoint's worlds and channels in its order (the weights are positional)."""
    assert list(G["names"]) == list(d["names"]), (G["names"], d["names"])
    assert [int(c) for c in G["channels"]] == [int(c) for c in d["channels"]], (G["channels"], d["channels"])
    assert int(G["vnet"]) == d["vnet"] and list(G["edges"]) == list(d["edges"]), "grams of other bands / zones"


def cmd_test(a):
    """On the test year's grams: KG vs TFB, RMSE per lead, paired bootstrap of the per-forecast MSE."""
    torch.set_num_threads(a.threads)
    d, ms = load_tfb(os.path.join(C.OUT, f"{a.name or 'tfb'}.pt"))
    G = load_grams(a.year or C.TEST_YEAR)
    check(G, d)
    idx = np.arange(len(G["ics"]))
    Wt, se, se0 = eval_models(G, ms, d["S0"], idx)
    std = G["std"]
    out = dict(year=int(a.year or C.TEST_YEAR), ics=len(idx), channels=[NAMES[c] for c in G["channels"]],
               kg=rm(se0, std)[LEADS].round(2).tolist(), tfb=rm(se, std)[LEADS].round(2).tolist(), paired={})
    rng = np.random.default_rng(0)
    for ci, c in enumerate(G["channels"]):
        for dd in LEADS:
            x, y = se[:, dd, ci], se0[:, dd, ci]
            bs = [np.sqrt(x[i].mean()) - np.sqrt(y[i].mean()) for i in rng.integers(0, len(x), (2000, len(x)))]
            out["paired"][f"{NAMES[c]}_d{dd + 1}"] = [round(float((np.sqrt(x.mean()) - np.sqrt(y.mean())) * std[ci]), 2),
                                                     round(float(np.percentile(bs, 2.5) * std[ci]), 2),
                                                     round(float(np.percentile(bs, 97.5) * std[ci]), 2)]
    # how far the weights move from the KG: mean |W - S0| over the worlds, z500 day 10
    W0 = bcast(np.broadcast_to(d["S0"][None], (len(idx),) + d["S0"].shape), d["Z"])
    out["mean_abs_tilt"] = round(float(np.abs(Wt - W0).sum(-1).mean() / 2), 4)
    out["day10_weights_mean"] = {n: round(float(Wt[:, 9, 0, :, :, k].mean()), 3) for k, n in enumerate(d["names"])}
    out["day10_weights_kg"] = {n: round(float(d["S0"][9, :, 0, k].mean()), 3) for k, n in enumerate(d["names"])}
    print(json.dumps(out, indent=1))
    json.dump(out, open(os.path.join(C.OUT, f"{a.name or 'tfb'}_test_{out['year']}.json"), "w"), indent=1)


def cmd_apply(a):
    """Fields of the TFB blend, (N, L, 67, H, W) float16 z-scores: channels the TFB was fit on use its weights per
    forecast and zone; the others the KG (gnn_kg.py fit arithmetic, fitted here on the fit year)."""
    torch.set_num_threads(a.threads)
    d, ms = load_tfb(os.path.join(C.OUT, f"{a.name or 'tfb'}.pt"))
    ctx = KG.Ctx()
    worlds = dict(w.split("=", 1) for w in a.worlds) if a.worlds else d["worlds"]
    # the other channels: the KG of gnn_kg.py (fitted on GNN_VAL_YEAR)
    kg = KG.fit(ctx, worlds, C.VAL_YEAR, list(range(len(NAMES))), d["ridge"], d["vnet"], a.chunk, log=False) \
        if a.all_channels else None
    lev = KG.WorldLevels(ctx.lat, d["vnet"])
    zr = torch.tensor(zone_of(ctx.lat, d["edges"]))
    for y in a.years or [C.TEST_YEAR]:
        G = load_grams(y)
        check(G, d)
        idx = np.arange(len(G["ics"]))
        Wt, _, _ = eval_models(G, ms, d["S0"], idx)              # (N, L, C, Z, J, K)
        W = KG.Worlds(ctx, worlds, y)
        assert np.array_equal(W.ics, G["ics"])
        out = np.zeros((len(W.ics), L, len(NAMES), ctx.H, ctx.W), np.float32)
        if kg is not None:
            f, _ = KG.apply(ctx, kg, y, kg["channels"], a.chunk)
            out[:] = f
        for ci, c in enumerate(d["channels"]):
            xs = torch.stack([torch.from_numpy(W.world(n, [c])) for n in d["names"]])  # (K, N, L, 1, H, W)
            for i in range(0, len(W.ics), 4):
                b = lev.bands(xs[:, i:i + 4])                                       # (K, n, L, J, 1, H, W)
                wz = torch.from_numpy(Wt[i:i + 4, :, ci])[:, :, zr]                  # (n, L, H, J, K)
                out[i:i + 4, :, c] = torch.einsum("nlhjk,knljhw->nlhw", wz, b[:, :, :, :, 0]).numpy()
        p = os.path.join(C.OUT, f"{a.name or 'tfb'}_{y}.npy")
        np.save(p + ".tmp.npy", out.astype(np.float16))
        os.replace(p + ".tmp.npy", p)
        np.save(os.path.join(C.OUT, f"{a.name or 'tfb'}_{y}_ics.npy"), W.ics)
        print(json.dumps(dict(year=y, out=p)), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    for n in ("grams", "cv", "fit", "test", "apply"):
        q = sub.add_parser(n)
        q.add_argument("--name", default="")
        q.add_argument("--worlds", nargs="+", default=[])
        q.add_argument("--channels", nargs="+", default=["z500", "t850"])
        q.add_argument("--edges", type=float, nargs="+", default=[-30.0, 30.0], help="latitude zone edges (deg)")
        q.add_argument("--vnet", type=int, default=3)
        q.add_argument("--ridge", type=float, default=0.05)
        q.add_argument("--years", type=int, nargs="+", default=[])
        q.add_argument("--year", type=int, default=0)
        q.add_argument("--fit-years", type=int, nargs="+", default=[], help="cv / fit: default GNN_VAL_YEAR")
        q.add_argument("--force", action="store_true")
        q.add_argument("--folds", type=int, default=4)
        q.add_argument("--seeds", type=int, default=4)
        q.add_argument("--d", type=int, default=16)
        q.add_argument("--layers", type=int, default=1)
        q.add_argument("--lam", type=float, default=0.1)
        q.add_argument("--steps", type=int, default=400)
        q.add_argument("--lr", type=float, default=3e-3)
        q.add_argument("--cap", type=float, default=1.0)
        q.add_argument("--grid", nargs="+", default=["lam=0.01,0.1,1", "steps=200,600"])
        q.add_argument("--all-channels", action="store_true", help="apply: KG on the other channels (else 0)")
        q.add_argument("--chunk", type=int, default=4)
        q.add_argument("--threads", type=int, default=4)
    a = p.parse_args()
    dict(grams=cmd_grams, cv=cmd_cv, fit=cmd_fit, test=cmd_test, apply=cmd_apply)[a.cmd](a)


if __name__ == "__main__":
    main()
