"""The flow-matching adapter of the large scales on the D3 chain (owner, 2026-12-08 11:28 KST).

The diagnosis of the same day: at day 10 the zonal wavenumbers 0-3 of z500 (64 % of its variance) are lost almost as
fast as the synoptic waves (coherence with the truth 0.42 against 0.29), on a training year too. The owner's idea: "a
flow matching adapter: a correction of the large scales day by day, small enough that the error stays linear; first
learn the flow matching of the vector field that follows the correction, then apply it", and "a fluid's variance
grows; so, the other way round, we make the forecast and learn a transport map along that vector field".

    coordinates   q = P(x): the anomaly (z-units minus the daily climatology) of the 65 state channels, its zonal
                  wavenumbers 0..K0 (K0 = 3) per latitude row, area weighted, on the N leading EOFs of the training
                  years' truth. Global patterns: one coordinate sees a teleconnection at once.
    pairs         the D3 chain (frozen core -> Kalman island at day 5 -> trained second stage) from the days of the
                  training years: at every day d after the island the forecast's q_f(d) and the truth's q_t(d)
    flow matching the path q_s = (1 - s) q_f + s q_t (+ sigma sqrt(s (1 - s)) eps), the network regresses what is
                  left of the way, r(q_s, s | day d, season, the IC's q) ~ E[q_t - q_s]; the velocity is r / (1 - s)
                  (for sigma = 0 the rectified flow between the forecasts' and the truth's large scales, torchcfm's
                  ConditionalFlowMatcher target). Three readings of the same network:
                  T  the field does NOT read q_f: the flow is the transport map of the forecasts' distribution onto
                     the truth's, which keeps the truth's variance (the owner's transport map; deterministic)
                  R  q_f in the context (--q0): the flow collapses to the regression of the correction, the
                     conditional mean (damped): the control
                  S  --sigma > 0: the Schroedinger-bridge reading (the owner's reference, De Bortoli et al. 2021,
                     arXiv 2106.01357: the path measure closest to a reference diffusion with both end
                     distributions given, here the forecasts' and the truth's large scales; the pairs are the
                     coupling, the reference a Brownian motion of size sigma, so the path between a pair is a
                     Brownian bridge). Sampled as the bridge itself (the diffusion term = the fluid's growing
                     variance, put back into the large scales every day): --members members, whose mean after
                     the core's steps is the forecast.
                  --gauss: the same three maps in closed form for Gaussian large scales (the bridge of two
                  Gaussians is linear: regression B, the optimal transport map A, the conditional sample
                  B q + L eps), the baseline the network has to beat with ~1400 pairs per day.
    application   inside the rollout, every day after the island: the second stage steps, the large-scale part of
                  its state is replaced by the flow's end point (Euler, --steps), the rest of the state is untouched,
                  and the corrected state is both the forecast of the day and what the core steps from next.
    day by day    an adapter changes the states the later days will see (fitted on the uncorrected chain for all
                  days at once, the large scales' variance ran away in the rollout). So the fit goes along the days:
                  day 6's map from the chain's pairs, then every trajectory is corrected and stepped to day 7, whose
                  pairs give day 7's map, ... (one map per day; a day's field is trained on the pairs of the days
                  up to it and chosen on the validation year's pairs of the day itself). The start distribution of
                  each fit = the one of the application: the alternation of the bridge's iterative proportional
                  fitting, done once along the days.

    python gnn_fma.py basis                                  # GNN_OUT/fma_basis.pt
    python gnn_fma.py fit  --name fmaT                       # T; --q0: R; --q0 --sigma 0.5: S; --gauss T|R|S
    python gnn_fma.py fore --adapter fmaT --name d3F         # GNN_OUT/d3F_<year>.npy, the format of gnn_d3.py fore
    python gnn_fma.py fore --adapter fmaS --name d3S --members 8
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gnn_cfg as C  # noqa: E402
import gnn_tend as gt  # noqa: E402
import gnn_d3 as D3  # noqa: E402
from gnn_tend import OUT, R, S65, days  # noqa: E402
from pgcfm.kai_tend import DYN, TISR, CoreBase  # noqa: E402

L = 10


# ------------------------------------------------------------------------------------- large-scale coordinates
class LargeScale:
    """q = P(anomaly): the zonal wavenumbers <= k0 of the 65 state channels on the leading EOFs of the record."""

    def __init__(self, S, k0=3):
        self.k0, self.H, self.W = k0, len(S.lat), len(S.lon)
        w = np.cos(np.deg2rad(S.lat))
        self.sw = torch.as_tensor(np.sqrt(w / w.mean()), dtype=torch.float32).view(1, 1, -1, 1)
        self.zclim = torch.from_numpy(R.zscore(np.asarray(S.clim, np.float32), S.mean, S.std)[:, S65])
        self.nc = len(self.zclim) - 1
        self.E = self.sig = None

    def anom(self, x, day):
        """x: (n, 67, H, W) z-units on any device, day: the day of the year of each (index) -> (n, 65, H, W) CPU."""
        d = np.minimum(np.asarray(day, dtype=np.int64), self.nc)
        return x[:, S65].float().cpu() - self.zclim[d]

    def vec(self, a):
        """(n, 65, H, W) -> (n, 65 H (2 k0 + 1)); its squared norm = the area-mean square of the low-pass field."""
        c = torch.fft.rfft(a, dim=-1)[..., :self.k0 + 1] / self.W
        v = torch.cat([c[..., :1].real, (2 ** 0.5) * torch.view_as_real(c[..., 1:]).flatten(-2)], -1)
        return (v * self.sw).flatten(1)

    def field(self, v):
        """The inverse of vec on the low-pass fields: (n, DIM) -> (n, 65, H, W)."""
        v = v.reshape(len(v), 65, self.H, 2 * self.k0 + 1) / self.sw
        c = torch.zeros(len(v), 65, self.H, self.W // 2 + 1, dtype=torch.complex64)
        c[..., 0] = v[..., 0] * self.W
        c[..., 1:self.k0 + 1] = torch.view_as_complex(
            v[..., 1:].reshape(len(v), 65, self.H, self.k0, 2).contiguous()) * (self.W / 2 ** 0.5)
        return torch.fft.irfft(c, n=self.W, dim=-1)

    def fit(self, S, years, npc):
        V = []
        for y in years:
            raw = S.raw[y]
            a = torch.from_numpy(R.zscore(np.asarray(raw, np.float32), S.mean, S.std)[:, S65]) \
                - self.zclim[np.minimum(np.arange(len(raw)), self.nc)]
            V.append(self.vec(a))
        V = torch.cat(V)
        ev, U = torch.linalg.eigh((V @ V.T).double())
        ev, U = ev.flip(0).clamp_min(0), U.flip(1)
        self.E = ((U[:, :npc].T.float() @ V) / ev[:npc].float().sqrt()[:, None]).contiguous()  # (npc, DIM)
        self.sig = (ev[:npc] / len(V)).sqrt().float()
        cum = (ev.cumsum(0) / ev.sum()).numpy()
        return dict(days=len(V), dim=V.shape[1], npc=npc, lowpass_share_of_all=None,
                    explained={n: round(float(cum[n - 1]), 4) for n in (8, 16, 32, 64, 96, 128, 192, 256) if n <= len(cum)})

    def q(self, a):
        return self.vec(a) @ self.E.T

    def back(self, dq):
        """An increment of the coordinates as a field increment (n, 65, H, W)."""
        return self.field(dq @ self.E)

    def state(self):
        return dict(E=self.E, sig=self.sig, k0=self.k0)

    def load(self, d):
        assert d["k0"] == self.k0
        self.E, self.sig = d["E"], d["sig"]
        return self


def basis_of(S, a, fit=False):
    ls = LargeScale(S, a.k0)
    p = os.path.join(OUT, f"fma_basis_k{a.k0}_n{a.npc}.pt")
    if os.path.exists(p) and not fit:
        return ls.load(torch.load(p, weights_only=False))
    info = ls.fit(S, C.TRAIN_YEARS, a.npc)
    torch.save(ls.state(), p)
    print(json.dumps(dict(basis=p, **info)), flush=True)
    return ls


# ------------------------------------------------------------------------------------------------- the field
NLEAD = 5  # the days after the island (6 .. 10)


class Field(nn.Module):
    """v(q_s, s | lead, season, the IC's q [, q_f]) in whitened coordinates (q / sig): a linear map + a small MLP."""

    def __init__(self, n, q0_ctx, ic_ctx, hid=256, depth=2):
        super().__init__()
        self.n, self.q0_ctx, self.ic_ctx = n, q0_ctx, ic_ctx
        din = n + 7 + NLEAD + 2 + n * (int(q0_ctx) + int(ic_ctx))
        self.lin = nn.Linear(din, n)
        layers, d = [], din
        for _ in range(depth):
            layers += [nn.Linear(d, hid), nn.SiLU()]
            d = hid
        self.mlp = nn.Sequential(*layers, nn.Linear(d, n))
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)
        nn.init.zeros_(self.lin.weight)
        nn.init.zeros_(self.lin.bias)

    def forward(self, qs, s, lead, doy, q0, qic):
        s = s.view(-1, 1)
        sf = torch.cat([s] + [f(np.pi * k * s) for k in (1, 2, 3) for f in (torch.sin, torch.cos)], 1)
        th = 2 * np.pi * doy.float().view(-1, 1) / 365.25
        x = [qs, sf, nn.functional.one_hot(lead, NLEAD).float(), torch.sin(th), torch.cos(th)]
        if self.q0_ctx:
            x.append(q0)
        if self.ic_ctx:
            x.append(qic)
        x = torch.cat(x, 1)
        return self.lin(x) + self.mlp(x)


def transport(net, q0, lead, doy, qic, steps, sigma=0.0, gen=None):
    """From q0 (whitened) along the learned bridge: at s_k the network gives what is left of the way, r = E[q_1 -
    q_s]; the step to s_k+1 is the Brownian bridge from the present point to q_s + r (its mean for sigma = 0: the
    Euler step of the rectified flow; the last step lands on q_s + r)."""
    q = q0
    for k in range(steps):
        s0, s1 = k / steps, (k + 1) / steps
        r = net(q, torch.full((len(q),), s0), lead, doy, q0, qic)
        q = q + (s1 - s0) / (1 - s0) * r
        if sigma > 0 and k < steps - 1:
            q = q + sigma * ((s1 - s0) * (1 - s1) / (1 - s0)) ** 0.5 * torch.randn(q.shape, generator=gen)
    return q


class GaussMap:
    """The closed forms for Gaussian large scales, per day after the island (whitened coordinates), all anchored at
    no correction: R the regression of the correction, q' = q + (m1 - m0) + B (q - m0), B = C_d0 (C0 + ridge)^-1
    (d = q1 - q0; a large ridge leaves only the mean correction); T the optimal transport map of the forecasts'
    Gaussian onto the truth's, q' = m1 + A (q - m0), A = C0^-1/2 (C0^1/2 C1 C0^1/2)^1/2 C0^-1/2 (the bridge of two
    Gaussians as its noise goes to 0), the covariances shrunk to their diagonals by rho = min(ridge, 1) (rho 1: every
    EOF rescaled to the truth's variance); S the regression's mean + a draw of its residual, L L' = the residuals'
    covariance (the bridge with the pairs as the coupling)."""

    def __init__(self, mode, ridge=1e-2):
        self.mode, self.ridge, self.P = mode, ridge, {}

    @staticmethod
    def _sqrt(M):
        ev, U = torch.linalg.eigh(0.5 * (M + M.T))
        return (U * ev.clamp_min(0).sqrt()) @ U.T

    def fit(self, q0, q1):
        q0, q1 = q0.double(), q1.double()
        m0, m1 = q0.mean(0), q1.mean(0)
        a, b = q0 - m0, q1 - m1
        n, eye = len(a), torch.eye(a.shape[1], dtype=torch.float64)
        C0, C1 = a.T @ a / n, b.T @ b / n
        Lc = None
        if self.mode == "T":
            rho = min(float(self.ridge), 1.0)
            C0s = (1 - rho) * C0 + rho * torch.diag(torch.diag(C0)) + 1e-6 * eye
            C1s = (1 - rho) * C1 + rho * torch.diag(torch.diag(C1))
            h = self._sqrt(C0s)
            hi = torch.linalg.inv(h)
            M = hi @ self._sqrt(h @ C1s @ h) @ hi
        else:
            C0r = C0 + self.ridge * torch.trace(C0) / len(C0) * eye
            M = eye + ((b - a).T @ a / n) @ torch.linalg.inv(C0r)
            if self.mode == "S":
                r = b - a @ M.T
                Lc = self._sqrt(r.T @ r / n)
        self.P = dict(m0=m0.float(), m1=m1.float(), M=M.float(), L=None if Lc is None else Lc.float())
        return self

    def mean(self, q):
        return self.P["m1"] + (q - self.P["m0"]) @ self.P["M"].T

    def __call__(self, q, gen=None):
        out = self.mean(q)
        if self.P["L"] is not None:
            out = out + torch.randn(q.shape, generator=gen) @ self.P["L"].T
        return out


def fold_of(ic, nf, block=45):
    """The cross-validation fold of an IC day of the validation year: blocks of `block` days dealt to nf folds in turn
    (every fold has every season)."""
    return (np.asarray(ic) // block) % nf


class Adapter:
    """The map of the large scales of a state, one per day after the island (the days are fitted in their order,
    each on the rollouts the days before have corrected). maps[lead] = {"all": m} (+ {fold: m} with --cv), m = a
    trained field, a Gaussian closed form, or None (no correction). oof: the validation year's trajectories are
    corrected by the map of their fold (the maps that never saw them)."""

    def __init__(self, ls, maps=None, steps=4, sigma=0.0, mode=None, seed=0, nf=0):
        self.ls, self.maps, self.steps, self.sigma, self.nf = ls, ([] if maps is None else maps), steps, sigma, nf
        self.stochastic = sigma > 0 or mode == "S"
        self.gen = torch.Generator().manual_seed(seed)
        self.oof = False

    def _apply(self, m, qw, lead, doy, qicw):
        if m is None:
            return qw
        if isinstance(m, GaussMap):
            return m(qw, self.gen)
        return transport(m, qw, torch.full((len(qw),), lead), torch.as_tensor(np.asarray(doy)), qicw, self.steps,
                         self.sigma, self.gen)

    def __call__(self, x, day, lead, doy, qic, ic=None):
        """x: (n, 67, H, W) the state of valid day index `day` (lead index 0..4 after the island), ic: the IC days
        -> the corrected state and the coordinates before / after (raw units)."""
        ls, mp = self.ls, self.maps[lead]
        q0 = ls.q(ls.anom(x, day))
        qw, qicw, doy = q0 / ls.sig, qic / ls.sig, np.asarray(doy)
        with torch.no_grad():
            if self.oof and self.nf:
                q1w, fo = qw.clone(), fold_of(ic, self.nf)
                for f in range(self.nf):
                    sel = np.flatnonzero(fo == f)
                    if len(sel):
                        q1w[sel] = self._apply(mp[f], qw[sel], lead, doy[sel], qicw[sel])
            else:
                q1w = self._apply(mp["all"], qw, lead, doy, qicw)
        q1 = q1w * ls.sig
        x = x.clone()
        x[:, S65] = x[:, S65] + ls.back(q1 - q0).to(x.device, x.dtype)
        return x, q0, q1


# ------------------------------------------------------------------------------------------------- the chain
def mem_get(core):
    """A memory core's tensors of the trajectories it is on (gnn_d3.MEM_STATE), to go on from them later."""
    assert not getattr(core, "past", []), "a core with a list of past states is not kept"
    return {k: getattr(core, k) for k in D3.MEM_STATE if torch.is_tensor(getattr(core, k, None))}


def mem_set(core, mem):
    for k in D3.MEM_STATE:
        setattr(core, k, mem.get(k))
    core.past, core.started, core.seq = [], True, None


class Chain:
    """gnn_d3.cmd_fore's chain, with the adapter inside the days after the island."""

    def __init__(self, S, a):
        self.S, self.a = S, a
        self.core, _ = gt.core_of(S, single=True)
        self.s2 = CoreBase(R.build_core(S.ra, S.mean, S.std, S.inc, S.lat, tag=a.stage2), stateful=True)
        tab = np.load(os.path.join(C.BASE, f"kal_tab_d3_{gt.CORE}_{a.meas}_{a.days}_{C.VAL_YEAR}.npz"))
        K = torch.zeros(1, len(gt.contract.CHANNEL_NAMES), len(S.lat), 1)
        keep = torch.tensor([c != TISR for c in DYN], dtype=torch.float32)
        K[0, torch.tensor(DYN), :, 0] = torch.as_tensor(tab["K"], dtype=torch.float32) * keep[:, None]
        self.K, self._meas = K.to(gt.DEV), {}

    def island(self, y, j):
        """Stage 1 and the island from the ICs j of year y: the stage-1 forecasts (n, D, 67, H, W), the analysis,
        the second stage's memory at the island and the forcing of the 10 days."""
        a = self.a
        if y not in self._meas:
            self._meas[y] = np.load(D3.meas_path(a.meas, a.days, y), mmap_mode="r")
        f, tis = D3.stage1(self.core, self.S.z[y], j, a.days)
        xf = f[:, -1]
        yv = torch.from_numpy(np.asarray(self._meas[y][j], np.float32)).to(gt.DEV)
        xa = xf + self.K * (yv - xf)
        D3.hand_memory(self.core.core, self.s2.core)
        return f, xa, mem_get(self.s2.core), tis

    def step(self, x, mem, j, k, tis_k):
        """One day of the second stage (day index k of the forecast, 0-based) from the states x and its memory."""
        mem_set(self.s2.core, mem)
        x = self.s2(x, days(j) + k, tis_k)
        return x, mem_get(self.s2.core)

    def run(self, y, ics, ls, adapter=None, fields=False, members=1):
        """-> a dict: pre (n, 5, N) the chain's coordinates of days 6..10 before the day's correction (the first
        member's), post (after it, the members' mean), spread (n, 5) the members' variance summed over the
        coordinates, ic (n, N), and with fields the forecasts (n, 10, 67, H, W) float16 (the members' mean)."""
        a, z = self.a, self.S.z[y]
        M = members if (adapter is not None and adapter.stochastic) else 1
        n, N, bs = len(ics), len(ls.sig), (a.batch if M == 1 else max(1, 64 // M))
        o = dict(pre=torch.zeros(n, NLEAD, N), post=torch.zeros(n, NLEAD, N), spread=torch.zeros(n, NLEAD),
                 ic=torch.zeros(n, N))
        out = np.zeros((n, L) + tuple(z[0].shape), np.float16) if fields else None
        with torch.no_grad():
            for i in range(0, n, bs):
                j0 = ics[i:i + bs]
                j, b = np.repeat(j0, M), len(j0)
                f, xa, mem, tis = self.island(y, j0)
                qi = ls.q(ls.anom(z[j0], j0))
                o["ic"][i:i + b] = qi
                x = xa
                if M > 1:  # the members part at the island
                    x, tis, qi = (v.repeat_interleave(M, 0) for v in (xa, tis, qi))
                    mem = {m: v.repeat_interleave(M, 0) for m, v in mem.items()}
                rest = []
                for k in range(a.days, L):
                    x, mem = self.step(x, mem, j, k, tis[:, k])
                    if adapter is None:
                        q0 = q1 = ls.q(ls.anom(x, j + k + 1))
                    else:
                        x, q0, q1 = adapter(x, j + k + 1, k - a.days, j + k + 1, qi, ic=j)
                    q1m = q1.view(b, M, N)
                    o["pre"][i:i + b, k - a.days] = q0.view(b, M, N)[:, 0]
                    o["post"][i:i + b, k - a.days] = q1m.mean(1)
                    if M > 1:
                        o["spread"][i:i + b, k - a.days] = q1m.var(1, unbiased=True).sum(-1)
                    rest.append(x)
                if fields:
                    rest = torch.stack(rest, 1)
                    rest = rest.view(b, M, *rest.shape[1:]).mean(1)
                    out[i:i + b] = torch.cat([f[:, :-1], xa[:, None], rest], 1).cpu().numpy().astype(np.float16)
        o["fields"] = out
        return o

    def truth(self, y, ics, ls):
        z, a = self.S.z[y], self.a
        qt = torch.zeros(len(ics), NLEAD, len(ls.sig))
        for i in range(0, len(ics), 64):
            j = ics[i:i + 64]
            for k in range(a.days, L):
                qt[i:i + len(j), k - a.days] = ls.q(ls.anom(z[j + k + 1], j + k + 1))
        return qt

    def island_states(self, y, ics, ls):
        """The island of every IC of a year, kept on the disk (the fit goes on from it day by day, for every
        variant): the analysis x, the second stage's memory, the forcing of the days after, the IC's coordinates,
        and pre0, the coordinates of days 6..10 of the chain without an adapter."""
        a = self.a
        p = os.path.join(OUT, f"fma_isl_{gt.CORE}_{a.meas}_{a.stage2}_{a.days}_k{a.k0}_n{a.npc}_{y}_s{a.stride0}.pt")
        if os.path.exists(p):
            return torch.load(p, weights_only=False)
        z, X, MEM, TIS, QI, PRE = self.S.z[y], [], {}, [], [], []
        with torch.no_grad():
            for i in range(0, len(ics), a.batch):
                j = ics[i:i + a.batch]
                _, x, mem, tis = self.island(y, j)
                X.append(x.cpu().clone())
                for m, v in mem.items():
                    MEM.setdefault(m, []).append(v.cpu().clone())
                TIS.append(tis[:, a.days:].cpu().clone())
                QI.append(ls.q(ls.anom(z[j], j)))
                pre = []
                for k in range(a.days, L):
                    x, mem = self.step(x, mem, j, k, tis[:, k])
                    pre.append(ls.q(ls.anom(x, j + k + 1)))
                PRE.append(torch.stack(pre, 1))
        d = dict(x=torch.cat(X), mem={m: torch.cat(v) for m, v in MEM.items()}, tis=torch.cat(TIS),
                 qi=torch.cat(QI), pre0=torch.cat(PRE), ics=torch.as_tensor(ics))
        torch.save(d, p + ".tmp")
        os.replace(p + ".tmp", p)
        return d


def ics_of(S, y, stride):
    return np.arange(1, len(S.z[y]) - L, stride)


def stats(qf, qt, spread=None):
    """Per day after the island, in field units (the sum over the coordinates = the area-mean square of the large
    scales the basis holds): the correlation with the truth, error / truth variance, variance ratio; with members
    their spread over the error of their mean (1 = calibrated)."""
    out = []
    for l in range(qf.shape[1]):
        f, t = qf[:, l], qt[:, l]
        d = dict(corr=round(float((f * t).sum() / torch.sqrt((f ** 2).sum() * (t ** 2).sum())), 4),
                 mse=round(float(((f - t) ** 2).sum() / (t ** 2).sum()), 4),
                 var=round(float((f ** 2).sum() / (t ** 2).sum()), 4))
        if spread is not None and float(spread.sum()) > 0:
            d["spread_over_err"] = round(float(spread[:, l].sum() / ((f - t) ** 2).sum()), 4)
        out.append(d)
    return out


# ---------------------------------------------------------------------------------------------- the training
def flat(P, years, sig, days_, leads):
    """The years' pairs of the leads (index 0..4) -> whitened (q0, q1, q_ic), the lead index and the valid day."""
    ld_ = torch.as_tensor(leads)
    q0 = torch.cat([P[y]["pre"][:, leads].flatten(0, 1) for y in years]) / sig
    q1 = torch.cat([P[y]["qt"][:, leads].flatten(0, 1) for y in years]) / sig
    qi = torch.cat([P[y]["ic"][:, None].expand(-1, len(leads), -1).flatten(0, 1) for y in years]) / sig
    ld = torch.cat([ld_[None].expand(len(P[y]["pre"]), -1).flatten() for y in years])
    dy = torch.cat([(P[y]["ics"][:, None] + days_ + 1 + ld_[None]).flatten() for y in years])
    return q0, q1, qi, ld, dy


def train_field(a, ls, T, V, lead, log, iters=None):
    """The field of the day `lead` (index 0..4) on the pairs T, the checkpoint with the best loss on the pairs V
    (iteration 0 = the zero field, no correction, is a candidate). V None: `iters` iterations, the last state.
    -> the field (None: no correction is best) and the chosen iteration."""
    torch.manual_seed(a.seed + lead)
    iters = a.iters if iters is None else iters
    if iters == 0:
        return None, 0
    sig, N = ls.sig, len(ls.sig)
    wgt = (sig ** 2 / (sig ** 2).mean())
    net = Field(N, a.q0, a.ic, a.hid, a.depth)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=a.wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, iters)
    g = torch.Generator().manual_seed(a.seed + lead)

    def fm_loss(D_, idx, gen):
        q0, q1, qi, ld, dy = (v[idx] for v in D_)
        s = torch.rand(len(idx), generator=gen) * (1 - 1e-3)
        if a.noise0 > 0:  # the forecasts the adapter will see are not exactly the training ones
            q0 = q0 + a.noise0 * torch.randn(q0.shape, generator=gen)
        qs = (1 - s[:, None]) * q0 + s[:, None] * q1
        if a.sigma > 0:  # the Brownian bridge between the pair
            qs = qs + a.sigma * torch.sqrt(s * (1 - s))[:, None] * torch.randn(qs.shape, generator=gen)
        r = net(qs, s, ld, dy, q0, qi)
        return (((r - (q1 - qs)) ** 2) * wgt).mean()

    def val():
        net.eval()
        with torch.no_grad():
            gv = torch.Generator().manual_seed(1)
            fl = float(np.mean([float(fm_loss(V, torch.arange(len(V[0])), gv)) for _ in range(4)]))
            q1 = transport(net, V[0], V[3], V[4], V[2], a.steps)  # the bridge's mean path
            e0 = (((V[0] - V[1]) ** 2) * wgt).mean()
            e1 = (((q1 - V[1]) ** 2) * wgt).mean()
        net.train()
        crit = float(e1 / e0) if (a.q0 and a.sigma == 0) else fl  # the regression by its end point, a flow by its field
        return crit, fl, float(e1 / e0)

    best, t0 = (1e30, None, 0), time.time()
    if V is not None:
        crit, fl, er = val()
        best = (crit, None, 0)
        log.append(dict(lead=lead, it=0, val_fm=round(fl, 4), val_end_mse_ratio=round(er, 4)))
    for it in range(1, iters + 1):
        idx = torch.randint(len(T[0]), (a.bs,), generator=g)
        loss = fm_loss(T, idx, g)
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        if V is not None and (it % a.val_every == 0 or it == iters):
            crit, fl, er = val()
            if crit < best[0]:
                best = (crit, {k: v.clone() for k, v in net.state_dict().items()}, it)
            log.append(dict(lead=lead, it=it, loss=round(float(loss.detach()), 4), val_fm=round(fl, 4),
                            val_end_mse_ratio=round(er, 4)))
    if V is None:
        net.eval()
        return net, iters
    print(json.dumps(dict(day=a.days + lead + 1, pairs=len(T[0]), val_pairs=len(V[0]), best_it=best[2],
                          best=round(best[0], 4), last=log[-1], sec=round(time.time() - t0))), flush=True)
    if best[1] is None:
        return None, 0
    net.load_state_dict(best[1])
    net.eval()
    return net, best[2]


def gauss_cv(a, ls, Pv, folds, l):
    """The Gaussian map of day l with its ridge (T: its shrinkage) chosen by the held-out end-point error over the
    folds (S: by its mean, the regression). R and S: no correction at all when it is better held out.
    -> the ridge (None: no correction), the fold maps."""
    sig = ls.sig
    q0, q1 = Pv["pre"][:, l] / sig, Pv["qt"][:, l] / sig
    w = sig ** 2
    grid = ([a.rho] if a.rho is not None else [0.0, 0.25, 0.5, 0.75, 1.0]) if a.gauss == "T" else a.ridges
    e_id = sum(float((((q0[va] - q1[va]) ** 2) * w).sum()) for _, va in folds)
    best = (None, e_id, [None] * len(folds)) if a.gauss != "T" else (None, 1e30, None)
    for rg in grid:
        err, maps = 0.0, []
        for tr, va in folds:
            g = GaussMap(a.gauss, rg).fit(q0[tr], q1[tr])
            maps.append(g)
            err += float((((g.mean(q0[va]) - q1[va]) ** 2) * w).sum())
        if err < best[1]:
            best = (rg, err, maps)
    print(json.dumps(dict(day=a.days + l + 1, gauss=a.gauss, ridge=best[0], heldout_mse_over_none=round(best[1] / e_id, 4))),
          flush=True)
    return best[0], best[2]


def entry_of(m):
    if m is None:
        return None
    if isinstance(m, GaussMap):
        return ("gauss", m.P)
    return ("net", {k: v.clone() for k, v in m.state_dict().items()})


def cmd_basis(a):
    S = gt.setup(sorted(set(C.TRAIN_YEARS)), raw=True)
    basis_of(S, a, fit=True)


def cmd_fit(a):
    """Day by day after the island (6 -> 10): the second stage steps every trajectory one day from its (corrected)
    state of the day before, the day's map is fitted on the pairs (state before the correction, truth), and the map
    corrects every trajectory before the next day. So the forecasts a day's map is fitted on are the ones it will
    meet in the rollout (the alternation of the bridge's iterative fitting, done once along the days).

    The pairs: --cv 0, the training years (checkpoint on the validation year). But there the core and the second
    stage are in sample (their error is smaller and of another kind: on 2015 day 6 corr 0.83, on 2016 0.77) and a
    map fitted there made 2016 worse from its first iterations. --cv NF: the validation year only, out of sample
    for every model of the chain, in NF folds of 45-day blocks: the map of fold f is fitted on the other folds'
    pairs (without the ICs within --guard days of fold f) and chosen on fold f's; the validation year's
    trajectories go on corrected by the map of their fold (their forecasts stay out of sample, for the blend's
    weights), the test year's by the map "all" (all the pairs, the folds' median iterations / their ridge)."""
    torch.set_num_threads(a.threads)
    VY, cv = C.VAL_YEAR, a.cv > 0
    years = [VY] if cv else sorted(set(C.TRAIN_YEARS) | {VY})
    S = gt.setup(years)
    ls, ch = basis_of(S, a), Chain(S, a)
    st, P = {}, {}
    for y in years:
        t0 = time.time()
        ics = ics_of(S, y, a.stride0)
        st[y] = ch.island_states(y, ics, ls)
        assert np.array_equal(st[y]["ics"].numpy(), ics), "the kept island states are of other ICs"
        P[y] = dict(pre=torch.zeros_like(st[y]["pre0"]), post=torch.zeros_like(st[y]["pre0"]),
                    qt=ch.truth(y, ics, ls), ic=st[y]["qi"], ics=st[y]["ics"])
        print(json.dumps(dict(year=y, ics=len(ics), chain=stats(st[y]["pre0"], P[y]["qt"]),
                              sec=round(time.time() - t0))), flush=True)
    folds = []
    if cv:
        icv = P[VY]["ics"].numpy()
        fo = fold_of(icv, a.cv)
        near = np.abs(icv[:, None] - icv[None, :]) <= a.guard
        folds = [(np.flatnonzero(~(near & (fo[None, :] == f)).any(1)), np.flatnonzero(fo == f)) for f in range(a.cv)]
        print(json.dumps(dict(folds=[(len(t), len(v)) for t, v in folds])), flush=True)
    ck = dict(q0=a.q0, ic=a.ic, hid=a.hid, depth=a.depth, k0=a.k0, npc=a.npc, steps=a.steps, sigma=a.sigma,
              gauss=a.gauss, cv=a.cv, maps=[], log=[], best_it=[], ridge=[], leads=0, rows=[])
    adapter = Adapter(ls, [], a.steps, a.sigma, a.gauss, a.seed, nf=a.cv)
    for l in range(NLEAD):
        t0, k = time.time(), a.days + l
        with torch.no_grad():
            for y in years:  # the day's step from the states the days before have corrected
                s, j = st[y], st[y]["ics"].numpy()
                for i in range(0, len(j), 64):
                    sl = slice(i, i + 64)
                    x, mem = ch.step(s["x"][sl], {m: v[sl] for m, v in s["mem"].items()}, j[sl], k, s["tis"][sl, l])
                    s["x"][sl] = x
                    for m, v in mem.items():
                        s["mem"][m][sl] = v
                    P[y]["pre"][sl, l] = ls.q(ls.anom(x, j[sl] + k + 1))
        mp, log = {}, []
        if cv:
            Pv = P[VY]
            sub = lambda idx: {VY: {n: v[torch.as_tensor(idx)] for n, v in Pv.items()}}  # noqa: E731
            if a.gauss:
                rg, maps = gauss_cv(a, ls, Pv, folds, l)
                mp.update(enumerate(maps))
                mp["all"] = None if rg is None else GaussMap(a.gauss, rg).fit(Pv["pre"][:, l] / ls.sig,
                                                                               Pv["qt"][:, l] / ls.sig)
                ck["ridge"].append(rg)
                bis = [rg]
            else:
                bis = []
                for f, (tr, va) in enumerate(folds):
                    T = flat(sub(tr), [VY], ls.sig, a.days, list(range(l + 1)))
                    V = flat(sub(va), [VY], ls.sig, a.days, [l])
                    mp[f], bi = train_field(a, ls, T, V, l, log)
                    bis.append(bi)
                it_all = int(np.median(bis))
                T = flat(P, [VY], ls.sig, a.days, list(range(l + 1)))
                mp["all"], _ = train_field(a, ls, T, None, l, log, iters=it_all)
        else:
            if a.gauss:
                q0, q1 = (torch.cat([P[y][n][:, l] for y in C.TRAIN_YEARS]) / ls.sig for n in ("pre", "qt"))
                mp["all"] = GaussMap(a.gauss, a.ridge).fit(q0, q1)
                bis = [a.ridge]
            else:
                T = flat(P, C.TRAIN_YEARS, ls.sig, a.days, list(range(l + 1)))
                V = flat(P, [VY], ls.sig, a.days, [l])
                mp["all"], bi = train_field(a, ls, T, V, l, log)
                bis = [bi]
        adapter.maps.append(mp)
        ck["maps"].append({key: entry_of(m) for key, m in mp.items()})
        ck["log"].append(log)
        ck["best_it"].append(bis)
        for y in years:  # the day's correction of every trajectory (a stochastic map: one draw each)
            adapter.oof = cv and y == VY
            s, j = st[y], st[y]["ics"].numpy()
            for i in range(0, len(j), 256):
                sl = slice(i, i + 256)
                s["x"][sl], _, P[y]["post"][sl, l] = adapter(s["x"][sl], j[sl] + k + 1, l, j[sl] + k + 1, s["qi"][sl],
                                                             ic=j[sl])
        ck["leads"] = l + 1
        row = dict(day=k + 1, best=bis, sec=round(time.time() - t0))
        for y in ((VY,) if cv else (C.TRAIN_YEARS[-1], VY)):
            row[str(y)] = {n: stats(v[:, l:l + 1], P[y]["qt"][:, l:l + 1])[0]
                           for n, v in (("chain", st[y]["pre0"]), ("pre", P[y]["pre"]), ("post", P[y]["post"]))}
        ck["rows"].append(row)
        torch.save(ck, os.path.join(OUT, f"{a.name}.pt"))
        print(json.dumps(row), flush=True)
    print(json.dumps(dict(final=a.name, best=ck["best_it"])), flush=True)


def load_adapter(a, ls):
    ck = torch.load(os.path.join(OUT, f"{a.adapter}.pt"), map_location="cpu", weights_only=False)
    assert (ck["k0"], ck["npc"]) == (a.k0, a.npc), "the adapter's basis"
    assert ck["leads"] == NLEAD, "the adapter's fit has not reached the last day"

    def build(e):
        if e is None:
            return None
        if e[0] == "gauss":
            g = GaussMap(ck["gauss"])
            g.P = e[1]
            return g
        net = Field(len(ls.sig), ck["q0"], ck["ic"], ck["hid"], ck["depth"])
        net.load_state_dict(e[1])
        return net.eval()

    maps = [{key: build(e) for key, e in m.items()} for m in ck["maps"]]
    return Adapter(ls, maps, ck["steps"], ck["sigma"], ck["gauss"], a.seed, nf=ck.get("cv", 0))


def cmd_fore(a):
    torch.set_num_threads(a.threads)
    S = gt.setup(a.years)
    ls, ch = basis_of(S, a), Chain(S, a)
    adapter = load_adapter(a, ls) if a.adapter else None
    if adapter is not None and all(m is None for mp in adapter.maps for m in mp.values()):
        print(json.dumps(dict(adapter=a.adapter, skipped="no correction on any day (the chain itself)")), flush=True)
        return
    for y in a.years:
        t0 = time.time()
        ics = np.arange(0, len(S.z[y]) - L, a.ic_stride)
        if y == C.VAL_YEAR:
            ics = ics[ics >= 1]
        if adapter is not None:  # the validation year out of fold (the blend's weights are fitted there)
            adapter.oof = y == C.VAL_YEAR and adapter.nf > 0
        o = ch.run(y, ics, ls, adapter, fields=True, members=a.members)
        qt = ch.truth(y, ics, ls)
        p = os.path.join(OUT, f"{a.name}_{y}.npy")
        np.save(p + ".tmp.npy", o["fields"])
        os.replace(p + ".tmp.npy", p)
        np.save(os.path.join(OUT, f"{a.name}_{y}_ics.npy"), ics)
        print(json.dumps(dict(year=y, ics=len(ics), oof=bool(adapter is not None and adapter.oof),
                              pre=stats(o["pre"], qt), post=stats(o["post"], qt, o["spread"]),
                              sec=round(time.time() - t0), out=p)), flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["basis", "fit", "fore"])
    p.add_argument("--k0", type=int, default=3, help="the largest zonal wavenumber of the large scales")
    p.add_argument("--npc", type=int, default=96, help="EOFs of the large scales")
    p.add_argument("--name", default="fmaT")
    p.add_argument("--adapter", default=None, help="fore: the adapter's name (none: the chain itself)")
    p.add_argument("--q0", action="store_true", help="the field reads q_f (sigma 0: the regression, the control)")
    p.add_argument("--no-ic", dest="ic", action="store_false", help="without the IC's coordinates in the context")
    p.add_argument("--sigma", type=float, default=0.0, help="the bridge's noise (whitened units); 0: the flow")
    p.add_argument("--gauss", default=None, choices=["R", "T", "S"], help="the closed form for Gaussian large scales")
    p.add_argument("--ridge", type=float, default=1e-2, help="--gauss: ridge of the forecasts' covariance")
    p.add_argument("--ridges", type=float, nargs="+", default=[0.03, 0.1, 0.3, 1.0, 3.0], help="--gauss --cv: the grid")
    p.add_argument("--rho", type=float, default=None, help="--gauss T --cv: this shrinkage, not the held-out choice")
    p.add_argument("--cv", type=int, default=0, help="fit on the validation year in this many folds (0: training years)")
    p.add_argument("--guard", type=int, default=10, help="--cv: days between a fold and the pairs its map is fitted on")
    p.add_argument("--members", type=int, default=1, help="fore: members of a stochastic adapter (their mean is scored)")
    p.add_argument("--stride0", type=int, default=1, help="fit: every n-th day of a year as an IC")
    p.add_argument("--iters", type=int, default=3000, help="per day after the island")
    p.add_argument("--bs", type=int, default=256)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--wd", type=float, default=1e-2)
    p.add_argument("--hid", type=int, default=256)
    p.add_argument("--depth", type=int, default=2)
    p.add_argument("--noise0", type=float, default=0.0, help="noise on the training forecasts (whitened units)")
    p.add_argument("--steps", type=int, default=4, help="steps of the transport")
    p.add_argument("--val-every", type=int, default=100)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--meas", default="gnn_ro")
    p.add_argument("--stage2", default="core_s2g")
    p.add_argument("--days", type=int, default=5)
    p.add_argument("--years", type=int, nargs="+", default=[C.VAL_YEAR, C.TEST_YEAR])
    p.add_argument("--ic-stride", type=int, default=3)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--threads", type=int, default=4)
    a = p.parse_args()
    {"basis": cmd_basis, "fit": cmd_fit, "fore": cmd_fore}[a.cmd](a)


if __name__ == "__main__":
    main()
