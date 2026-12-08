"""gnp + the FPK kernel core, blended scale by scale toward climatology (gnp_kmsf_sb; 2026-12-07).

gnn_msf.py blends two finished 10-day forecasts (the model g and the core alone c) per lead x channel x latitude
band x zonal wavenumber group, least squares on the validation year, weights not summing to 1 = the damping toward
climatology. Here the second family of ingredients is the tendency core read as a KERNEL, as in the 711 stack of
flow_p_kenel_model (core_measure_kernel_711_explainer: "core -> invariant-measure condition -> the record's transfer
kernel"):

    record      the training years' anomalies (z-units minus the daily climatology), 65 state channels, as real
                spherical-harmonic coefficients l < --lt (fpk.measure.MeasureCoords), their --npc leading EOFs P(.)
    kernel      K_rec^tau(p, .) = N(A_tau p, Q_tau): a linear Markov kernel of the record (LIM form),
                P(x_{t+tau}) ~ A_tau [P(x_t), P(x_{t-1}), 1] (ridge; the last --hold years choose the ridge)
    k0_d        A_0 P(f_d)                       the forecast's projection on the record's patterns (tau = 0)
    kT_d        A_tau P(f_{d-tau}, f_{d-tau-1})  tau = min(--tau, d): the forecast of day d - tau carried the last
                                                  tau days by the record's kernel (Chapman-Kolmogorov: K_rec o delta_Phi)
                f = the mean the kernel reads (--kernel-on: gnp g, the core c, or their average m); f_0 = the IC,
                f_-1 = the day before it (data)
    condition   the invariant-measure condition (mu K = mu: error orthogonal to the forecast, per band) is the least
                squares of the blend itself: per lead x channel x band x group, the weights of every ingredient,
                climatology as the zero point (sum of weights < 1 = toward climatology)

Ingredients and arms (all fitted on the validation year, scored on the test year, nothing fed back):
    <tag>_msf_sb      g, c                       (= gnn_msf.py's gnp_msf_sb, the reference)
    <tag>_kmsf_sb     g, c, k0, kT                the kernel core added (the arm of this file)
    <tag>_kmsf_nc     g, k0, kT                   without the core's own rollout
    <tag>_kmsf_k0     g, c, k0                    only the projection (no record dynamics)
    <tag>_kmsf_uni    g, c, k0, kT  one weight set per lead x channel (no bands, no groups)
    <tag>_kcore_sb    c, k0(c), kT(c)  the kernel core alone (the 711 reading of the core), blended the same way

More ingredients and arms (the combination of the experiments, 2026-12-07):
    --extra d3=d3g gro=gro cB=cB     finished 10-day forecasts from files GNN_OUT/<prefix>_<year>.npy of gnn_d3.py
                                     (the D3 Kalman island chain, a GNN alone, a second core alone); each is also
                                     scored unblended as the row <prefix>
    --arm mix_sb=g,c,k0,kT,d3,cB     a blend of any of the ingredients, per band x group (row <tag>_mix_sb), paired
                                     with <tag>_kmsf_sb, <tag>_msf_sb and <tag>

    python gnn_kmsf.py --tag gnp --name score_kmsf_gnp
"""
import argparse
import json
import os
import sys
import time
from types import SimpleNamespace

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gnn_hot as gh  # noqa: E402  (every arm: gnif, gnp, gnph; the arm's own core)

gt = gh.gt
R, C = gt.R, gt.C
from gnn_tend import OUT, S65, TISR, days, hist_of  # noqa: E402
from gnn_msf import groups_of, gname, maps  # noqa: E402

FPK = os.environ.get("FPK_REPO", os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(
    __file__)))), "flow_p_kenel_model"))
sys.path.insert(0, FPK)
from fpk.measure import MeasureCoords  # noqa: E402

L = 10


# ------------------------------------------------------------------------------------------- the record's kernel
class RecordKernel:
    """The linear transfer kernels of the record in EOF coordinates of the spherical-harmonic coefficients."""

    def __init__(self, lat, lt, npc, taus, lags, hold):
        self.MC = MeasureCoords(lat, lt)
        self.npc, self.taus, self.lags, self.hold = npc, sorted(set(taus) | {0}), lags, hold
        self.E, self.A, self.info, self.days = None, {}, {}, None

    def vec(self, f):
        """(N, 65, H, W) z-anomaly -> (N, 65 * NV)."""
        return self.MC.to_vec(f).flatten(1)

    def field(self, v):
        """(N, 65 * NV) -> (N, 65, H, W)."""
        n = len(v)
        return self.MC.to_field(v.reshape(n * 65, self.MC.nv)).reshape(n, 65, self.MC.H, self.MC.W)

    def fit(self, rec, years):
        """rec: year -> (D, 65, H, W) z-anomalies of the record (training years)."""
        t0 = time.time()
        Vy = {y: self.vec(torch.as_tensor(rec[y])) for y in years}
        V = torch.cat([Vy[y] for y in years])
        n = [len(Vy[y]) for y in years]
        starts = np.cumsum([0] + n)
        YR = np.concatenate([np.full(k, y) for y, k in zip(years, n)])
        ev, U = torch.linalg.eigh((V @ V.T).double())
        npc = min(self.npc, len(V) - 1)
        self.E = ((U[:, -npc:].T.float() @ V) / ev[-npc:].float().sqrt()[:, None]).flip(0)  # (npc, DIM)
        self.info["explained"] = float(ev[-npc:].sum() / ev.sum())
        P = V @ self.E.T
        for tau in self.taus:
            lags = 0 if tau == 0 else self.lags
            rows = np.concatenate([np.arange(s + lags, e - tau) for s, e in zip(starts[:-1], starts[1:])])
            hold = np.isin(YR[rows], years[-self.hold:])
            X = torch.cat([P[rows - j] for j in range(lags + 1)] + [torch.ones(len(rows), 1)], 1)
            Y = V[rows + tau]
            Gt, Bt = X[~hold].T @ X[~hold], X[~hold].T @ Y[~hold]
            eye, vh, val = torch.eye(len(Gt)), Y[hold].pow(2).mean(), {}
            for lam in (1e-3, 1e-2, 1e-1, 1.0):
                Wv = torch.linalg.solve(Gt + lam * torch.trace(Gt) / len(Gt) * eye, Bt)
                val[lam] = float((X[hold] @ Wv - Y[hold]).pow(2).mean() / vh)
            lam = min(val, key=val.get)
            G = X.T @ X
            self.A[tau] = torch.linalg.solve(G + lam * torch.trace(G) / len(G) * eye, X.T @ Y)
            self.info[f"tau{tau}"] = dict(ridge=lam, holdout_mse_over_var=round(val[lam], 4))
        self.info["sec"] = round(time.time() - t0)
        self.days = len(P)
        return self

    def apply(self, tau, fk, fk1=None):
        """A_tau [P(f_k), P(f_{k-1}), 1] as fields; fk, fk1: (N, 65, H, W) z-anomalies."""
        X = [self.vec(fk) @ self.E.T]
        if tau and self.lags:
            X.append(self.vec(fk1) @ self.E.T)
        X.append(torch.ones(len(fk), 1))
        return self.field(torch.cat(X, 1) @ self.A[tau])

    def state(self):
        return dict(E=self.E, A=self.A, info=self.info, npc=self.npc, taus=self.taus, lags=self.lags, lt=self.MC.lt,
                    hold=self.hold, days=self.days)

    def load(self, d):
        self.E, self.A, self.info, self.taus, self.lags = d["E"], d["A"], d["info"], d["taus"], d["lags"]
        self.days = d.get("days")
        return self


def kernel_features(K, f, x0, xm1, T):
    """f: (n, L, 65, H, W) the mean the kernel reads (z-anomalies, CPU float); x0, xm1: the IC and the day before.
    -> k0, kT: (n, L, 65, H, W)."""
    seq = torch.cat([xm1[:, None], x0[:, None], f], 1)  # index d + 1 = day d (d = -1 .. L)
    k0 = torch.stack([K.apply(0, f[:, d]) for d in range(f.shape[1])], 1)
    kT = []
    for d in range(1, f.shape[1] + 1):
        tau = min(T, d)
        k = d - tau
        kT.append(K.apply(tau, seq[:, k + 1], seq[:, k]))
    return k0, torch.stack(kT, 1)


# ------------------------------------------------------------------------------------------------------- blend
def solve_k(Sd, names, Rb, Kg, Wrk, ridge=1e-6):
    """Least squares weights of the ingredients `names` against the truth y, per lead x channel x band x group:
    (L, C, B, G, K)."""
    agg = lambda X: torch.einsum("lcrk,rk,rb,kg->lcbg", X, Wrk, Rb, Kg)  # noqa: E731
    k = len(names)
    G = torch.stack([torch.stack([agg(Sd[key(a, b)]) for b in names], -1) for a in names], -2)  # (L,C,B,G,K,K)
    r = torch.stack([agg(Sd[key(a, "y")]) for a in names], -1)
    tr = torch.diagonal(G, dim1=-2, dim2=-1).sum(-1, keepdim=True)[..., None]  # as gnn_msf.fit: 1e-6 (gg + cc)
    eye = torch.eye(k, dtype=G.dtype, device=G.device)
    return torch.linalg.solve(G + (ridge * tr + 1e-12) * eye, r[..., None])[..., 0]


def solve_kal(Sd, names, Rb, Kg, Wrk):
    """The Kalman combination of a forecast f and a measurement m (names = [f, m]): x_a = x_f + K (m - x_f),
    K = (S - c) / (S + R - 2c) in [0, 1] from the error moments S = <e_f^2>, R = <e_m^2>, c = <e_f e_m> of the cell
    (lead x channel x band x group). Weights (1 - K, K): they sum to 1, nothing is damped toward climatology."""
    agg = lambda a, b: torch.einsum("lcrk,rk,rb,kg->lcbg", Sd[key(a, b)], Wrk, Rb, Kg)  # noqa: E731
    f, m = names
    yy = agg("y", "y")
    Sf = agg(f, f) - 2 * agg(f, "y") + yy
    Rm = agg(m, m) - 2 * agg(m, "y") + yy
    c = agg(f, m) - agg(f, "y") - agg(m, "y") + yy
    K = ((Sf - c) / (Sf + Rm - 2 * c).clamp_min(1e-30)).clamp(0, 1)
    return torch.stack([1 - K, K], -1)


def maps2(nlat, nk, grp, by_band, by_group):
    """gnn_msf.maps, and by_band = "row": every latitude row its own band (a table per channel x latitude)."""
    Rb, Kg = maps(nlat, nk, grp, bool(by_band), by_group)
    if by_band == "row":
        Rb = torch.eye(nlat, dtype=torch.float64, device=Rb.device)
    return Rb, Kg


def key(a, b):
    return (a, b) if a <= b else (b, a)


ARMS = {  # name: (ingredients, by band, by group)
    "msf_sb": (["g", "c"], True, True),
    "kmsf_sb": (["g", "c", "k0", "kT"], True, True),
    "kmsf_nc": (["g", "k0", "kT"], True, True),
    "kmsf_k0": (["g", "c", "k0"], True, True),
    "kmsf_uni": (["g", "c", "k0", "kT"], False, False),
    "kcore_sb": (["c", "ck0", "ckT"], True, True),
}


def core_name():
    """The row name of the physical track's core alone: GNN_CORE, or both cores of the mixed track (GNN_CORE2)."""
    return gt.CORE if not C.CORE2 else f"{gt.CORE}+{C.CORE2}"


def blend_score(a, S, spectra, NAMES, ARMS, single, grp):
    """The validation year's cross spectra -> the weights of every arm of ARMS (name: (ingredients, by band, by
    group)) -> the test year blended and scored batch by batch (gnn_tend.score's metrics on the raw fields).
    spectra(year, ICs) -> ({name: zonal rfft of the z-anomaly (n, L, 67, H, nk)}, raw climatology); single:
    suffix -> ingredient scored unblended. Returns res (arm -> metrics), W (arm -> names, field weights, weights),
    the test ICs."""
    t0 = time.time()
    VY, TY = C.VAL_YEAR, C.TEST_YEAR
    std, clim = S.std, S.clim
    nlat, nlon = len(S.lat), len(S.lon)
    nk = nlon // 2 + 1
    w = np.cos(np.deg2rad(S.lat))
    w = (w / w.mean())[:, None].astype(np.float32)
    mk = torch.full((nk,), 2.0, dtype=torch.float64)
    mk[0] = 1.0
    if nlon % 2 == 0:
        mk[-1] = 1.0
    Wrk = (torch.as_tensor(w[:, 0]).double()[:, None] * mk[None]).to(gt.DEV)
    sd = (std + R.EPS).astype(np.float32)[None, None, :, None, None]

    def add_sums(SS, P):
        for i_, x_ in enumerate(NAMES):
            for y_ in NAMES[i_:]:
                v = (P[x_] * P[y_].conj()).real.sum(0).double()
                kk = key(x_, y_)
                SS[kk] = v if kk not in SS else SS[kk] + v

    def ics_of(y):
        n = len(S.z[y])
        ics = np.arange(0, n - L, a.ic_stride)
        if y == VY:
            ics = ics[ics >= 1]
        return ics[:a.smoke] if a.smoke else ics

    # 1-3. the validation year: sums of the cross spectra, then the weights of every arm
    SS = {}
    iv = ics_of(VY)
    for i in range(0, len(iv), a.batch):
        P, _ = spectra(VY, iv[i:i + a.batch])
        add_sums(SS, P)
        del P
    print(json.dumps(dict(year=VY, ics=len(iv), sec=round(time.time() - t0))), flush=True)

    W = {}
    for arm, (names, bb, bg, *mode) in ARMS.items():  # mode "kal": the two-ingredient Kalman gain (sum 1)
        Rb, Kg = maps2(nlat, nk, grp, bb, bg)
        wt = (solve_kal if mode == ["kal"] else solve_k)(SS, names, Rb, Kg, Wrk)  # (L, C, B, G, K)
        W[arm] = (names, torch.einsum("lcbgm,rb,kg->lcrkm", wt, Rb, Kg), wt)

    # 4. the test year: blended and scored batch by batch (gnn_tend.score's metrics on the raw fields)
    te = S.raw[TY]
    regions = [np.abs(S.lat) < 20, S.lat >= 20, S.lat <= -20]
    MEAN = ("gbias",)

    def metrics(pred, j, cl):
        truth = np.stack([np.asarray(te[int(i) + 1:int(i) + 1 + L], dtype=np.float32) for i in j])
        err = pred - truth
        out = dict(mse=(err ** 2 * w).mean((-2, -1)).astype(np.float32))
        out["gbias"] = (err * w).mean((-2, -1)).sum(0) / (std + R.EPS)
        pa, ta = pred - cl, truth - cl
        out["acc"] = ((pa * ta * w).sum((-2, -1))
                      / np.sqrt((pa ** 2 * w).sum((-2, -1)) * (ta ** 2 * w).sum((-2, -1)) + 1e-30)).astype(np.float32)
        mf, mo = (pa * w).mean((-2, -1), dtype=np.float64), (ta * w).mean((-2, -1), dtype=np.float64)
        vf = (pa ** 2 * w).mean((-2, -1), dtype=np.float64) - mf ** 2
        vo = (ta ** 2 * w).mean((-2, -1), dtype=np.float64) - mo ** 2
        cov = (pa * ta * w).mean((-2, -1), dtype=np.float64) - mf * mo
        sf, so = np.sqrt(np.maximum(vf, 0)), np.sqrt(np.maximum(vo, 0))
        out["dec"] = np.stack([(mf - mo) ** 2, (sf - so) ** 2, 2 * (sf * so - cov)], -1).astype(np.float32)
        out["act"] = (sf / (so + 1e-30)).astype(np.float32)
        out["mse_reg"] = np.stack([(err[:, :, :, r] ** 2 * w[r]).mean((-2, -1)) / w[r].mean() for r in regions],
                                  -1).astype(np.float32)
        return out

    acc_ = {}
    it_ = ics_of(TY)
    for i in range(0, len(it_), a.batch):
        j = it_[i:i + a.batch]
        P, cl = spectra(TY, j)
        preds = {sfx: P[nm] for sfx, nm in single.items()}
        for arm, (names, wf, _) in W.items():
            B = sum(P[nm] * wf[..., q].to(torch.complex64) for q, nm in enumerate(names))
            preds[f"_{arm}"] = B
        for sfx, B in preds.items():
            an = torch.fft.irfft(B, n=nlon, dim=-1).cpu().numpy()
            for q, v in metrics(an * sd + cl, j, cl).items():
                acc_.setdefault(sfx, {}).setdefault(q, []).append(v)
        for q, v in metrics(cl.copy(), j, cl).items():  # the climatology itself: the zero point of every blend and
            acc_.setdefault("@clim", {}).setdefault(q, []).append(v)  # the truth's variance of the information split
        del P, preds
    res = {"climatology" if sfx == "@clim" else sfx[1:] if sfx[:1] == "@" else f"{a.tag}{sfx}" if sfx != "_core"
           else f"{core_name()}_alone":
           {q: (sum(v) / len(it_)).astype(np.float32) if q in MEAN else np.concatenate(v) for q, v in d.items()}
           for sfx, d in acc_.items()}
    print(json.dumps(dict(year=TY, ics=len(it_), sec=round(time.time() - t0))), flush=True)

    return res, W, it_


def add_refs(a, res, it_):
    """Arms of earlier raw score files in GNN_OUT with the same ICs and leads join the table."""
    for f in a.refs:
        q = f if os.path.isabs(f) else os.path.join(OUT, f)
        if not os.path.exists(q):
            print("reference missing:", q, flush=True)
            continue
        zr = np.load(q)
        for k in sorted({x.split("__", 1)[0] for x in zr.files}):
            if k in res or "~" in k:
                continue
            d = {x.split("__", 1)[1]: zr[x] for x in zr.files if x.split("__", 1)[0] == k}
            if "mse" in d and d["mse"].shape[:2] == (len(it_), L):
                res[k] = {x: v for x, v in d.items() if x in ("mse", "gbias", "acc", "dec", "act", "mse_reg")}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--name", default=None)  # default score_kmsf_<tag>
    p.add_argument("--tag", default="gnp")
    p.add_argument("--refs", nargs="*", default=[])
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--ic-stride", type=int, default=3)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--smoke", type=int, default=0)  # > 0: that many ICs per year, the record's first `smoke * 8` days
    p.add_argument("--lt", type=int, default=32, help="spherical-harmonic degrees l < lt of the record's coordinates")
    p.add_argument("--npc", type=int, default=200)
    p.add_argument("--tau", type=int, default=3, help="days the record's kernel carries the forecast (711: 3)")
    p.add_argument("--lags", type=int, default=1, choices=(0, 1))  # apply() carries f_k and f_{k-1} only
    p.add_argument("--hold", type=int, default=1, help="last N training years choose the kernel's ridge")
    p.add_argument("--kernel-on", default="g", choices=["g", "m"], help="the mean the kernel reads: gnp, or (gnp+core)/2")
    p.add_argument("--extra", nargs="*", default=[], metavar="NAME=PREFIX",
                   help="more ingredients: 10-day forecasts GNN_OUT/<PREFIX>_<year>.npy (+ _ics.npy) of gnn_d3.py "
                        "fore / roll, e.g. d3=d3g c2=c2; each is also scored alone as the row <PREFIX>")
    p.add_argument("--arm", nargs="*", default=[], metavar="NAME=ING,ING,...",
                   help="more arms of the band x group blend, e.g. mix_sb=g,c,k0,kT,d3 (row <tag>_mix_sb)")
    p.add_argument("--pairs", nargs="*", default=[], help="more pairs of rows A:B for the paired comparison")
    a = p.parse_args()
    name = a.name or f"score_kmsf_{a.tag}"
    torch.set_num_threads(a.threads)
    t0 = time.time()
    VY, TY, TR = C.VAL_YEAR, C.TEST_YEAR, list(C.TRAIN_YEARS)
    S = gt.setup(sorted(set(TR + [VY, TY])), raw=True)
    std, mean, clim = S.std, S.mean, S.clim
    nlat, nlon = len(S.lat), len(S.lon)
    nc_ = len(clim) - 1
    zclim = torch.from_numpy(R.zscore(clim, mean, std))  # (366, 67, H, W) z-units

    # 0. the record's kernel (training years only), cached
    kpath = os.path.join(OUT, f"kernel_rec_lt{a.lt}_pc{a.npc}_t{a.tau}_l{a.lags}{'_smoke' if a.smoke else ''}.pt")
    K = RecordKernel(S.lat, a.lt, a.npc, range(1, a.tau + 1), a.lags, a.hold)
    nday = {y: len(S.z[y]) if not a.smoke else a.smoke * 8 for y in TR}
    d = torch.load(kpath, weights_only=False) if os.path.exists(kpath) else None
    # a cached kernel counts only with the same ridge selection and the same record (a cache from before these
    # two were stored was fitted with --hold 1 on the whole record)
    if d is not None and (d.get("hold", 1), d.get("days", sum(len(S.z[y]) for y in TR))) == (a.hold, sum(nday.values())):
        K.load(d)
    else:
        rec = {}
        for y in TR:
            n = nday[y]
            zz = S.z[y].z[:n] if torch.is_tensor(S.z[y].z) else torch.stack([S.z[y].z[i] for i in range(n)])
            rec[y] = (zz - zclim[np.minimum(np.arange(n), nc_)])[:, S65].float()
        K.fit(rec, TR)
        del rec
        torch.save(K.state(), kpath)
    print(json.dumps(dict(kernel=K.info, sec=round(time.time() - t0))), flush=True)

    ck = torch.load(os.path.join(OUT, f"{a.tag}.pt"), map_location="cpu", weights_only=False)
    m = gt.make_model(S, ck["arm"])
    m.load_state_dict(ck["state"], strict=True)
    m.eval()
    core = gt._graph["core"]
    nk = nlon // 2 + 1
    grp = groups_of(nk)
    gn = [gname(*g) for g in grp]
    i65 = torch.tensor(S65)

    def clim_of(j):
        return np.stack([clim[[min(int(i) + k, nc_) for k in range(1, L + 1)]] for i in j]).astype(np.float32)

    extra = dict(q.split("=", 1) for q in a.extra)  # ingredient name -> file prefix
    assert not set(extra) & {"g", "c", "k0", "kT", "ck0", "ckT", "y"}, "--extra: the name of a built-in ingredient"
    xf, xrow = {}, {}
    for nm, pre in extra.items():
        for y in (VY, TY):
            xf[nm, y] = np.load(os.path.join(OUT, f"{pre}_{y}.npy"), mmap_mode="r")
            ics = np.load(os.path.join(OUT, f"{pre}_{y}_ics.npy"))
            assert xf[nm, y].shape[:2] == (len(ics), L), f"{pre}_{y}: {xf[nm, y].shape} for {len(ics)} ICs"
            xrow[nm, y] = {int(i): r for r, i in enumerate(ics)}

    def spectra(y, j):
        """All ingredients of the ICs j of year y as zonal rfft of z-anomalies (n, L, 67, H, nk); the kernel's
        fields only on the 65 state channels (tisr, orog: zero)."""
        z = S.z[y]
        doy = days(j)
        tis = torch.stack([z[int(k) + 1:int(k) + 1 + L][:, TISR] for k in j])
        with torch.no_grad():
            fm = m.rollout(z[j], doy, L, tis, z[np.maximum(j - 1, 0)], hist_of(z, j, m.mem) if m.mem else None)
            x = z[j]
            core.start(hist_of(z, j, core.mem) if core.mem else None, doy, x)
            out = []
            for k in range(L):
                x = core(x, doy + k, tis[:, k])
                out.append(x)
            fc = torch.stack(out, 1)
            yt = torch.stack([z[int(i) + 1:int(i) + 1 + L] for i in j])
            cl = clim_of(j)
            zc = torch.from_numpy(np.stack([R.zscore(c, mean, std) for c in cl])).to(gt.DEV)
            ga, ca = (fm.float() - zc).cpu(), (fc.float() - zc).cpu()
            jj = np.asarray(j)
            x0 = (z[jj].cpu() - zclim[np.minimum(jj, nc_)])[:, S65]
            xm1 = (z[np.maximum(jj - 1, 0)].cpu() - zclim[np.maximum(jj - 1, 0)])[:, S65]
            f = ga if a.kernel_on == "g" else 0.5 * (ga + ca)
            k0, kT = kernel_features(K, f[:, :, S65], x0, xm1, a.tau)
            ck0, ckT = kernel_features(K, ca[:, :, S65], x0, xm1, a.tau)

            def full(v):
                o = torch.zeros_like(ga)
                o[:, :, i65] = v
                return o

            fields = {"g": ga, "c": ca, "k0": full(k0), "kT": full(kT), "ck0": full(ck0), "ckT": full(ckT),
                      "y": (yt.float() - zc).cpu()}
            for nm in extra:  # z-unit states of the same ICs -> anomalies
                rows = [xrow[nm, y][int(i)] for i in j]
                fields[nm] = torch.from_numpy(np.asarray(xf[nm, y][rows], np.float32)) - zc.cpu()
            P = {k_: torch.fft.rfft(v.to(gt.DEV), dim=-1) for k_, v in fields.items()}
        return P, cl

    NAMES = ["g", "c", "k0", "kT", "ck0", "ckT", *extra, "y"]
    single = {"": "g", "_core": "c", "_k0": "k0"}  # the raw ingredients, unblended
    single.update({f"@{pre}": nm for nm, pre in extra.items()})
    arms = dict(ARMS)
    for q in a.arm:
        nm, ing = q.split("=", 1)
        ing = ing.split(",")
        assert nm not in arms and all(i_ in NAMES[:-1] for i_ in ing), f"--arm {q}: ingredients are {NAMES[:-1]}"
        arms[nm] = (ing, True, True)
    res, W, it_ = blend_score(a, S, spectra, NAMES, arms, single, grp)
    iz = list(gt.contract.CHANNEL_NAMES).index("z500")
    add_refs(a, res, it_)
    T = f"{a.tag}_kmsf_sb"
    pairs = [f"{T}:{a.tag}_msf_sb", f"{T}:{a.tag}", f"{T}:{a.tag}_kmsf_nc", f"{T}:{a.tag}_kmsf_k0",
             f"{T}:{a.tag}_kmsf_uni", f"{a.tag}_msf_sb:{a.tag}", f"{a.tag}_kcore_sb:{core_name()}_alone",
             f"{T}:gnn", f"{a.tag}_msf_sb:gnn", f"{a.tag}:gnn", f"{T}:gnn_ro"]
    for q in a.arm:  # every added arm against the kernel blend, the reference blend and the model alone
        nm = f"{a.tag}_{q.split('=', 1)[0]}"
        pairs += [f"{nm}:{T}", f"{nm}:{a.tag}_msf_sb", f"{nm}:{a.tag}"]
    pairs += a.pairs
    pairs = [q for q in dict.fromkeys(pairs) if all(x in res for x in q.split(":"))]
    np.savez_compressed(os.path.join(OUT, f"{name}_raw.npz"),
                        **{f"{k}__{q}": v for k, d in res.items() for q, v in d.items() if isinstance(v, np.ndarray)})
    R.summarize(SimpleNamespace(out=OUT, leads=L, pairs=pairs), res, std, it_)
    os.replace(os.path.join(OUT, "score.json"), os.path.join(OUT, f"{name}.json"))
    with open(os.path.join(OUT, f"{name}.json")) as f:
        js = json.load(f)
    js["kernel"] = K.info
    js["weights_z500"] = {arm: {"names": nm, "groups": gn, "w": wt[:, iz].mean(1).tolist()}
                          for arm, (nm, _, wt) in W.items() if wt.shape[3] == len(gn)}
    js["setup"] = dict(arch=C.ARCH_NAME, core=gt.CORE, tag=a.tag, val_year=VY, test_year=TY, train_years=TR,
                       ics=len(it_), leads=L, groups=gn, lt=a.lt, npc=a.npc, tau=a.tau, lags=a.lags,
                       kernel_on=a.kernel_on, refs=a.refs, extra=extra, arms=a.arm)
    with open(os.path.join(OUT, f"{name}.json"), "w") as f:
        json.dump(js, f)
    for k in res:
        r = np.sqrt(res[k]["mse"][:, :, iz].mean(0))
        print(f"{k:28s} z500", [round(float(r[q])) for q in (0, 2, 4, 6, 9) if q < L],
              "acc", [round(float(res[k]["acc"][:, q, iz].mean()), 3) for q in (0, 4, 9) if q < L], flush=True)
    print(json.dumps(dict(done=name, pairs=pairs, sec=round(time.time() - t0))), flush=True)


if __name__ == "__main__":
    main()
