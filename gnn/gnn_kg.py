"""The Kalman graph of the best combination (2026-12-10 .. 12-14, 5.625 deg: 702.4 -> 693.3 -> 687.7) on every
channel and on any grid: the final step of the + version (run_kg_plus.sh).

The worlds are stored 10-day forecasts of the same initial days (z-scores, (n_ics, 10, 67, H, W) float16 with an
_ics file, the format of gnn_fms / gnn_d3 / gnn_fmk), plus climatology. The blend is N-core's KalmanBlend
(N-core ncore/assimilation/kalman_graph.py + ncore/forecast.py KalmanBlend, commit efc8d40), vendored here unchanged
in its arithmetic so that the + version does not depend on a moving N-core checkout:

    every world's field is split into the levels of the V (WorldLevels: the grid's detail, then the spherical-
    harmonic truncations T = (2H - 1)//3 >> j, j = 1..vnet; 32 rows: T 10/5/2, 121 rows: 40/20/10), and per lead d,
    level j, channel c the weights over the worlds are the ridged BLUE of their error covariance on the fit years
    (default the validation year; --fit-years: the covariance of all those years' forecasts together),
        s = (P + r I)^-1 1, clipped at 0, normalized to sum 1,   r = ridge x mean(diag P)
    blend = sum_j sum_k s[d, j, c, k] x level j of world k.

The weights are invariant to a channel's scale, so the fit runs on z-scores, channel by channel (a chunk of channels
at a time: at 1.5 deg a year of one world is 4.6 GB in float16).

    python gnn_kg.py fit   --name kgp --worlds d3m d3B m192 m384=/path/w384/m7_16 nc2 nc6   # fit on GNN_VAL_YEAR
    python gnn_kg.py fit   --name kgp --worlds ... --fit-years 2012 2013 2014 2015 2016    # or on several years
    python gnn_kg.py apply --name kgp                                                     # GNN_OUT/kgp_<test>.npy
    python gnn_kg.py score --name score_kgp --worlds kgp m384 d3m ... --pairs kgp:m384     # tables, bootstrap
    python gnn_kg.py sets  --worlds d3m d3B m192 m384 nc2 nc6 --sets d3m+d3B+m384 m192+m384 --channels z500 t850

A world is NAME (files GNN_OUT/NAME_<year>.npy) or NAME=PREFIX (files PREFIX_<year>.npy); "clim" is always added
(the climatology of GNN_BASE/stats.npz). Only the initial days every world has are used.
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gnn_cfg as C  # noqa: E402

sys.path.insert(0, C.REPO)
from pgcfm import contract  # noqa: E402

NAMES = list(contract.CHANNEL_NAMES)
FORCING = [NAMES.index("tisr"), NAMES.index("orog")]
S65 = [i for i in range(len(NAMES)) if i not in FORCING]
L = 10


# ------------------------------------------------------------- N-core's Kalman graph (vendored, arithmetic unchanged)
def cell_area(sin_lat: np.ndarray, cos_lat: np.ndarray) -> np.ndarray:
    """(H,) the area of every latitude row's cells (edges halfway to the next row and at most the pole): cos(lat) x a
    constant without pole rows; a small positive weight at a pole row."""
    lat = np.arctan2(sin_lat, cos_lat)
    half = 0.5 * np.median(np.abs(np.diff(lat)))
    return np.sin(np.minimum(lat + half, np.pi / 2)) - np.sin(np.maximum(lat - half, -np.pi / 2))


class WorldLevels(torch.nn.Module):
    """The levels of the V on a latitude-longitude grid (N-core ncore.assimilation.kalman_graph.WorldLevels)."""

    def __init__(self, lat_deg, levels: int):
        super().__init__()
        mu, c = np.sin(np.deg2rad(np.asarray(lat_deg, np.float64))), np.cos(np.deg2rad(np.asarray(lat_deg, np.float64)))
        H = len(mu)
        wgt = cell_area(mu, c)
        wgt = wgt / wgt.sum()
        self.T = [((2 * H - 1) // 3) >> j for j in range(1, levels + 1)]
        self.P = []
        for T in self.T:
            P = np.zeros((T + 1, H, H))
            for m in range(T + 1):
                q = np.linalg.qr(np.sqrt(wgt)[:, None] * c[:, None] ** m * np.polynomial.legendre.legvander(mu, T - m))[0]
                P[m] = (q / np.sqrt(wgt)[:, None]) @ (q * np.sqrt(wgt)[:, None]).T
            self.P.append(torch.as_tensor(P, dtype=torch.float32))

    def lowpass(self, x: torch.Tensor, j: int) -> torch.Tensor:
        P = self.P[j]
        X = torch.fft.rfft(x, dim=-1)[..., :P.shape[0]]
        X = torch.einsum("mij,...jm->...im", P.to(X.dtype), X)
        return torch.fft.irfft(X, n=x.shape[-1], dim=-1)

    def bands(self, x: torch.Tensor) -> torch.Tensor:
        """(..., C, H, W) -> (..., levels + 1, C, H, W): the grid's detail first, the low-resolution world last."""
        lo = [x] + [self.lowpass(x, j) for j in range(len(self.T))]
        return torch.stack([a - b for a, b in zip(lo, lo[1:])] + [lo[-1]], -4)


def area_w(lat):
    w = torch.tensor(np.cos(np.deg2rad(np.asarray(lat, np.float64))), dtype=torch.float32)[:, None]
    return w / w.mean()


def error_covariance(worlds, truth, levels: WorldLevels, w: torch.Tensor, chunk: int = 1) -> torch.Tensor:
    """(L, J, C, K, K) area-weighted error covariance per lead, level and channel (ncore error_covariance)."""
    N, Ld, Cc, H, W = truth.shape
    K, J = len(worlds), len(levels.T) + 1
    P = torch.zeros(Ld, J, Cc, K, K, dtype=torch.float64)
    for i in range(0, N, chunk):
        tr = torch.from_numpy(np.array(truth[i:i + chunk]))
        b = levels.bands(torch.stack([torch.from_numpy(np.array(f[i:i + chunk])) - tr for f in worlds]))
        P += torch.einsum("kaljchw,qaljchw->ljckq", b * w, b).double()
    return P / (N * H * W)


def blue_weights(P: torch.Tensor, ridge: float = 0.05) -> torch.Tensor:
    """(..., K) ridged, non-negative BLUE weights, sum 1 (ncore blue_weights / NoiseKalman.weights); a channel
    without error (a forcing) gets equal weights."""
    K = P.shape[-1]
    dead = torch.diagonal(P, dim1=-2, dim2=-1).sum(-1) <= 0
    P = torch.where(dead[..., None, None], torch.eye(K, dtype=P.dtype), P)
    r = ridge * torch.diagonal(P, dim1=-2, dim2=-1).mean(-1)[..., None, None]
    z = torch.linalg.solve(P + r * torch.eye(K, dtype=P.dtype), torch.ones_like(P[..., :1]))[..., 0]
    z = z.clamp_min(0.0)
    return (z / z.sum(-1, keepdim=True)).float()


def blend(worlds, S: torch.Tensor, levels: WorldLevels) -> torch.Tensor:
    """(n, L, C, H, W) = sum_j sum_k S[l, j, c, k] x level j of world k (ncore blend)."""
    b = levels.bands(torch.stack(list(worlds)))
    return torch.einsum("ljck,knljchw->nlchw", S.to(b.dtype), b)


# ------------------------------------------------------------------------------------------------ data access
class Ctx:
    def __init__(self):
        st = np.load(os.path.join(C.BASE, "stats.npz"))
        self.mean, self.std = st["mean"].astype(np.float32), st["std"].astype(np.float32)
        self.clim = st["clim"]  # (366, 67, H, W) physical
        self.H, self.W = self.clim.shape[-2:]
        self.lat = lat_of(self.H)

    def truth(self, y):
        return np.load(os.path.join(C.DATA, "kaiday", f"{y}.npy"), mmap_mode="r")


def lat_of(H):
    """The rows of the data (south to north, as pgcfm.contract): with the poles at 121 rows (1.5 deg), without at 32
    (5.625 deg, WeatherBench's equiangular grid)."""
    if H % 2 == 1:
        return np.linspace(-90.0, 90.0, H)
    return -90.0 + (np.arange(H) + 0.5) * 180.0 / H


def parse_worlds(items):
    out = {}
    for it in items:
        n, _, p = it.partition("=")
        out[n] = p or os.path.join(C.OUT, n)
    return out


NAN_TO_CLIM = os.environ.get("GNN_KG_NAN_TO_CLIM", "0") == "1"


class Worlds:
    """The worlds of a year on their common initial days: z-score arrays [ics, L, c, H, W] read channel by channel."""

    def __init__(self, ctx, worlds, year):
        self.ctx, self.y, self.names = ctx, year, list(worlds)
        self.f, ix = {}, {}
        for n, p in worlds.items():
            ics = np.load(f"{p}_{year}_ics.npy")
            self.f[n] = np.load(f"{p}_{year}.npy", mmap_mode="r")
            assert self.f[n].shape[1] >= L and self.f[n].shape[-2:] == (ctx.H, ctx.W), (n, self.f[n].shape)
            ix[n] = {int(v): r for r, v in enumerate(ics)}
        common = sorted(set.intersection(*[set(d) for d in ix.values()])) if ix else []
        self.ics = np.asarray(common, np.int64)
        self.rows = {n: np.asarray([ix[n][i] for i in common]) for n in worlds}
        tr = ctx.truth(year)
        self.ics = self.ics[self.ics + L < len(tr)]
        self.rows = {n: r[:len(self.ics)] for n, r in self.rows.items()}
        self.days = self.ics[:, None] + np.arange(1, L + 1)[None]

    def world(self, n, cs):
        """(N, L, len(cs), H, W) float32 z-scores; "clim" = the climatology of the valid days."""
        if n == "clim":
            d = np.minimum(self.days, len(self.ctx.clim) - 1)[:, :, None]  # days and channels together: (N, L, c, H, W)
            c = self.ctx.clim[d, np.asarray(cs)[None, None, :]].astype(np.float32)
            return (c - self.ctx.mean[cs][None, None, :, None, None]) / self.ctx.std[cs][None, None, :, None, None]
        f, r = self.f[n], self.rows[n]
        x = np.stack([np.asarray(f[i, :L][:, cs], np.float32) for i in r])
        bad = ~np.isfinite(x)
        if bad.any():  # a diverged forecast: stop, unless a smoke run (barely trained nets) asks to go on
            if not NAN_TO_CLIM:
                raise ValueError(f"world {n} ({self.y}): {int(bad.sum())} non-finite values in "
                                 f"{[NAMES[c] for c in cs]}; set GNN_KG_NAN_TO_CLIM=1 to replace them by climatology")
            x[bad] = self.world("clim", cs)[bad]
        return x

    def truth(self, cs):
        tr = self.ctx.truth(self.y)
        t = np.stack([np.asarray(tr[d][:, cs], np.float32) for d in self.days])
        return (t - self.ctx.mean[cs][None, None, :, None, None]) / self.ctx.std[cs][None, None, :, None, None]


def channel_list(spec):
    if spec in (None, "all"):
        return list(range(len(NAMES)))
    return [NAMES.index(s) if s in NAMES else int(s) for s in spec]


def chunks(cs, n):
    return [cs[i:i + n] for i in range(0, len(cs), n)]


# ------------------------------------------------------------------------------------------------------- fit / apply
def fit(ctx, worlds, years, cs_all, ridge, vnet, chunk, log=True):
    """BLUE weights from the error covariance of the fit years: each year's covariance (a mean over its ICs) weighted
    by its number of ICs, i.e. the covariance of all the years' forecasts together, one year in memory at a time."""
    years = [years] if np.isscalar(years) else list(years)
    Ws = [Worlds(ctx, worlds, y) for y in years]
    n = [len(W.ics) for W in Ws]
    names = Ws[0].names + ["clim"]
    lev, w = WorldLevels(ctx.lat, vnet), area_w(ctx.lat)
    S = torch.zeros(L, vnet + 1, len(NAMES), len(names))
    t0 = time.time()
    for cs in chunks(cs_all, chunk):
        P = sum(k * error_covariance([W.world(m, cs) for m in names], W.truth(cs), lev, w) for W, k in zip(Ws, n))
        S[:, :, cs] = blue_weights(P / sum(n), ridge)
        if log:
            print(json.dumps(dict(fit=[NAMES[c] for c in cs], ics=sum(n), sec=round(time.time() - t0))), flush=True)
    return dict(S=S, names=names, worlds=dict(worlds), lat=ctx.lat, vnet=vnet, ridge=ridge, fit_year=years[-1],
                fit_years=years, channels=cs_all, fit_ics=sum(n))


def apply(ctx, kg, year, cs_all, chunk):
    """(N, L, 67, H, W) float32 z-scores of the blend (channels outside cs_all: the first world's), and the ICs."""
    W = Worlds(ctx, {n: p for n, p in kg["worlds"].items()}, year)
    lev = WorldLevels(kg["lat"], kg["vnet"])
    out = np.zeros((len(W.ics), L, len(NAMES), ctx.H, ctx.W), np.float32)
    for cs in chunks(list(range(len(NAMES))), chunk):
        fit_c = [c for c in cs if c in kg["channels"]]
        if len(fit_c) < len(cs):
            out[:, :, [c for c in cs if c not in fit_c]] = W.world(kg["names"][0], [c for c in cs if c not in fit_c])
        if not fit_c:
            continue
        ws = [torch.from_numpy(W.world(n, fit_c)) for n in kg["names"]]
        S = kg["S"][:, :, fit_c]
        for i in range(0, len(W.ics), 2):
            out[i:i + 2, :, fit_c] = blend([x[i:i + 2] for x in ws], S, lev).numpy()
    return out, W.ics


def cmd_fit(a):
    torch.set_num_threads(a.threads)
    ctx = Ctx()
    kg = fit(ctx, parse_worlds(a.worlds), a.fit_years or [a.year or C.VAL_YEAR], channel_list(a.channels), a.ridge,
             a.vnet, a.chunk)
    torch.save(kg, os.path.join(C.OUT, f"{a.name}.pt"))
    wd = {n: round(float(kg["S"][9, :, NAMES.index("z500"), k].mean()), 3) for k, n in enumerate(kg["names"])}
    print(json.dumps(dict(saved=os.path.join(C.OUT, f"{a.name}.pt"), z500_day10_weights=wd)), flush=True)


def cmd_apply(a):
    torch.set_num_threads(a.threads)
    ctx = Ctx()
    kg = torch.load(os.path.join(C.OUT, f"{a.name}.pt"), weights_only=False)
    for y in a.years or [C.TEST_YEAR]:
        out, ics = apply(ctx, kg, y, kg["channels"], a.chunk)
        p = os.path.join(C.OUT, f"{a.name}_{y}.npy")
        np.save(p + ".tmp.npy", out.astype(np.float16))
        os.replace(p + ".tmp.npy", p)
        np.save(os.path.join(C.OUT, f"{a.name}_{y}_ics.npy"), ics)
        print(json.dumps(dict(year=y, ics=len(ics), out=p)), flush=True)


# ----------------------------------------------------------------------------------------------------------- scores
def score(ctx, worlds, year, chunk, threads):
    """Per world: per-IC squared errors (N, L, 67) in z-units (area-weighted means), per-IC ACC terms, on the ICs
    all worlds share."""
    W = Worlds(ctx, worlds, year)
    w = area_w(ctx.lat).numpy()[None, None, None]
    res = {n: dict(se=np.zeros((len(W.ics), L, len(NAMES))), acc=np.zeros((len(W.ics), L, len(NAMES))))
           for n in W.names}
    for cs in chunks(list(range(len(NAMES))), chunk):
        t = W.truth(cs)
        cl = W.world("clim", cs)
        ta = t - cl
        tt = (ta * ta * w).sum((-2, -1))
        for n in W.names:
            f = W.world(n, cs)
            res[n]["se"][:, :, cs] = ((f - t) ** 2 * w).mean((-2, -1))
            fa = f - cl
            res[n]["acc"][:, :, cs] = (fa * ta * w).sum((-2, -1)) / np.sqrt((fa * fa * w).sum((-2, -1)) * tt + 1e-30)
    return W, res


def boot(a_se, b_se, n=2000, seed=0):
    """Paired bootstrap of RMSE(a) - RMSE(b) over the ICs: (diff, lo, hi)."""
    rng = np.random.default_rng(seed)
    d = np.sqrt(a_se.mean()) - np.sqrt(b_se.mean())
    bs = [np.sqrt(a_se[i].mean()) - np.sqrt(b_se[i].mean()) for i in rng.integers(0, len(a_se), (n, len(a_se)))]
    return float(d), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


SHOW = ["z500", "t850", "t2m", "u850", "msl", "q700"]
LEADS = [0, 2, 4, 6, 9]


def table(ctx, res):
    rows = {}
    for n, r in res.items():
        rm = np.sqrt(r["se"].mean(0)) * ctx.std[None]  # (L, 67) physical
        row = {v: [round(float(rm[d, NAMES.index(v)]), 3) for d in LEADS] for v in SHOW if v in NAMES}
        row["z500_acc"] = [round(float(r["acc"][:, d, NAMES.index("z500")].mean()), 3) for d in LEADS]
        row["nrmse65"] = [round(float(np.sqrt(r["se"][:, d, S65].mean(0)).mean()), 4) for d in LEADS]
        rows[n] = row
    return rows


def cmd_score(a):
    torch.set_num_threads(a.threads)
    ctx = Ctx()
    y = a.year or C.TEST_YEAR
    W, res = score(ctx, parse_worlds(a.worlds), y, a.chunk, a.threads)
    rows = table(ctx, res)
    z = NAMES.index("z500")
    pairs = {}
    for p in a.pairs:
        x, _, b = p.partition(":")
        pairs[p] = {f"d{d + 1}": [round(v * float(ctx.std[z]), 2)  # m, like the table
                                  for v in boot(res[x]["se"][:, d, z], res[b]["se"][:, d, z])] for d in LEADS}
        pairs[p]["nrmse65_d10_gain_%"] = round(float(100 * (1 - np.sqrt(res[x]["se"][:, 9, S65].mean(0)).mean()
                                                             / np.sqrt(res[b]["se"][:, 9, S65].mean(0)).mean())), 2)
    out = dict(year=y, ics=len(W.ics), leads=[d + 1 for d in LEADS], rows=rows, pairs_z500_rmse_diff=pairs)
    json.dump(out, open(os.path.join(C.OUT, f"{a.name}.json"), "w"), indent=1)
    np.savez_compressed(os.path.join(C.OUT, f"{a.name}_raw.npz"), ics=W.ics,
                        **{f"se_{n}": r["se"].astype(np.float32) for n, r in res.items()},
                        **{f"acc_{n}": r["acc"].astype(np.float32) for n, r in res.items()})
    w = max(len(n) for n in rows)
    print(f"{y}, {len(W.ics)} ICs, leads {out['leads']}")
    for n, r in rows.items():
        print(f"{n:{w}s}  z500 {r['z500']}  acc {r['z500_acc']}  t850 {r['t850']}  nRMSE65 {r['nrmse65']}")
    for p, v in pairs.items():
        print(f"{p}: z500 RMSE diff [95%] {v}")


def cmd_sets(a):
    """Quick comparisons: the Kalman graph of several subsets of the worlds on a few channels (fit on the validation
    year or --fit-years, scored on the test year), z500 RMSE at 1/3/5/7/10 days and ACC at day 10."""
    torch.set_num_threads(a.threads)
    ctx = Ctx()
    allw = parse_worlds(a.worlds)
    cs = channel_list(a.channels)
    z = NAMES.index("z500")
    out = {}
    for s in a.sets:
        ws = {n: allw[n] for n in s.split("+")}
        kg = fit(ctx, ws, a.fit_years or [C.VAL_YEAR], cs, a.ridge, a.vnet, a.chunk, log=False)
        f, ics = apply(ctx, kg, C.TEST_YEAR, cs, a.chunk)
        W = Worlds(ctx, ws, C.TEST_YEAR)
        t, cl = W.truth([z])[:, :, 0], W.world("clim", [z])[:, :, 0]
        wt = area_w(ctx.lat).numpy()[None, None]
        p = f[:, :, z]
        rm = np.sqrt(((p - t) ** 2 * wt).mean((0, -2, -1))) * ctx.std[z]
        pa, ta = p - cl, t - cl
        acc = ((pa * ta * wt).sum((-2, -1)) / np.sqrt((pa ** 2 * wt).sum((-2, -1)) * (ta ** 2 * wt).sum((-2, -1)))).mean(0)
        out[s] = dict(z500=[round(float(rm[d]), 1) for d in LEADS], acc10=round(float(acc[9]), 3))
        print(f"{s:50s} z500 {out[s]['z500']} acc10 {out[s]['acc10']}", flush=True)
    if a.name:
        json.dump(out, open(os.path.join(C.OUT, f"{a.name}.json"), "w"), indent=1)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    for n in ("fit", "apply", "score", "sets"):
        q = sub.add_parser(n)
        q.add_argument("--name", default="kgp" if n in ("fit", "apply") else "")
        q.add_argument("--worlds", nargs="+", default=[])
        q.add_argument("--channels", nargs="+", default=None, help="names or indices; default all 67")
        q.add_argument("--ridge", type=float, default=0.05)
        q.add_argument("--vnet", type=int, default=3)
        q.add_argument("--chunk", type=int, default=4, help="channels at a time")
        q.add_argument("--year", type=int, default=0)
        q.add_argument("--years", type=int, nargs="+", default=[])
        q.add_argument("--fit-years", type=int, nargs="+", default=[],
                       help="fit / sets: the years the weights are fitted on (default --year or GNN_VAL_YEAR)")
        q.add_argument("--pairs", nargs="+", default=[])
        q.add_argument("--sets", nargs="+", default=[])
        q.add_argument("--threads", type=int, default=4)
    a = p.parse_args()
    if a.cmd == "sets" and a.channels is None:
        a.channels = ["z500"]
    dict(fit=cmd_fit, apply=cmd_apply, score=cmd_score, sets=cmd_sets)[a.cmd](a)


if __name__ == "__main__":
    main()
