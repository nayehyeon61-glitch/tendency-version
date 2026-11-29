"""Connect and judge: the EMFlow form between the latent's forecast and the tendency core's physical forecast
(owner 2026-11-27 19:51 KST, with Ma & Ghosh, "EMFlow: Data Imputation in Latent Space via EM and Deep Flow
Models", arXiv 2106.04804). The output form of arm gnf and of the combinations (gnn_cmb.py), general in the grid.

The paper: an invertible, feature-wise map (a flow) between the data space and a latent in which the dependency
between the features is a Gaussian's covariance Sigma (not the identity); (mu, Sigma) by online EM; what is missing
is filled with the conditional mean mu_m + S_mo S_oo^-1 (z_o - mu_o); the likelihood is exact through the map.

Here the data space is the day's change in the physical variables (units of s, 65 per node), seen three ways: the
truth d, the tendency core's a (the physical track), the latent's own b (the GNN's head). Known: a and b. Missing: d.

At the output the gate o + g (y - o) is replaced by the paper's form. The data vector of a node is [d, a, b] (195
features); a feature-wise flow (sinh-arcsinh per feature) takes it to z; in z a Gaussian (mu, Sigma) per latitude
band (GNN_BANDS bands of equal width in rows), Sigma full over the 195 features. The forecast is the imputation of
the missing block: z_d = mu_d + S_d,ab S_ab,ab^-1 ([z_a, z_b] - mu_ab) (a 65 x 130 matrix gain), back through the
flow. As in the paper's algorithm 1 the two parts are updated in turn: (mu, Sigma) by online EM (the moments of every
batch, step rho_t = t^-gamma; complete data in training, so the E-step is the identity) and never by a gradient; the
flow by the exact joint likelihood (inputs detached); the GNN by the forecast loss alone, through the fixed gain.
The matrix gain's ridge pulls it towards the per-channel gains (channel j from its own a_j, b_j: a static gate),
EMF_LAM in units of the mean variance of the predictors (0.01: the value of the 5.625 deg diagnostic).

    python gnn_emf.py init          # moments of the start (the gnn and the core's own day) -> gnf0.pt
"""

import argparse
import json
import math
import os
import sys

import numpy as np
import torch
from torch import nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gnn_cfg as C  # noqa: E402
import gnn_tend as gt  # noqa: E402
import gnn_em as ge  # noqa: E402
from gnn_tend import OUT, S65, TISR, LpLoss, days, hist_of  # noqa: E402

NB = C.NB  # latitude bands of the Gaussian
NF = 195  # the features of a node: d, a, b
FBUF = ("fl_sig", "em_mu", "em_m2", "em_t", "K", "Kd", "mu_z", "Lc", "Ls")  # the flow's start (gnf0.pt)
ge.EARMS["gnf"] = dict(em=False, lat=False, flow=True)
ge.ENEW = ge.ENEW + FBUF
ge.ECAL = ge.ECAL + ("g.fl_ld", "g.fl_eps")  # the flow: its own rate, no weight decay, only the likelihood


class FlowOut:
    """The EMFlow output of a GNNE: the buffers of the online EM, the flow and the conditional mean (a mix-in:
    ``init_flow`` after the stations are built)."""

    def init_flow(self):
        # the ridge of the matrix gain (towards the per-channel gains) and the decay of the EM step (training only)
        self.lam, self.gamma = float(os.environ.get("EMF_LAM", 0.01)), float(os.environ.get("EMF_GAMMA", 0.8))
        self.flow, self.diagK = True, False
        H, W = self.shapes[0]
        assert H >= NB, (H, NB)
        self.bands = [(i * H // NB * W, (i + 1) * H // NB * W) for i in range(NB)]  # rows -> row-major node ranges
        self.register_buffer("em_mu", torch.zeros(NB, NF, dtype=torch.float64))
        self.register_buffer("em_m2", torch.eye(NF, dtype=torch.float64).repeat(NB, 1, 1))
        self.register_buffer("em_t", torch.zeros((), dtype=torch.float64))
        self.register_buffer("K", torch.cat([torch.zeros(65, 65), torch.eye(65)], 1).repeat(NB, 1, 1))  # [K_a, K_b]
        self.register_buffer("Kd", self.K.clone())  # the per-channel gains alone (the ridge's target; ablation)
        self.register_buffer("mu_z", torch.zeros(NB, NF))
        self.register_buffer("Lc", torch.eye(65, dtype=torch.float64).repeat(NB, 1, 1))  # chol of cov(z_d | z_a, z_b)
        self.register_buffer("Ls", torch.eye(NF, dtype=torch.float64).repeat(NB, 1, 1))  # chol of Sigma
        self.register_buffer("fl_sig", torch.ones(NF))
        self.fl_ld = nn.Parameter(torch.zeros(NF))
        self.fl_eps = nn.Parameter(torch.zeros(NF))

    def _par(self, blk, live):
        sl = slice(65 * blk, 65 * blk + 65)
        ld, eps = self.fl_ld[sl], self.fl_eps[sl]
        return (ld, eps, self.fl_sig[sl]) if live else (ld.detach(), eps.detach(), self.fl_sig[sl])

    def fl(self, u, blk, live=False):
        """(..., 65) of block blk (0 d, 1 a, 2 b) -> z and log |dz/du| per feature. live: with the gradient to the
        flow's parameters (the likelihood); the forecast path uses them detached."""
        ld, eps, sig = self._par(blk, live)
        t = u / sig
        w = ld.exp() * torch.asinh(t) - eps
        return torch.sinh(w), ld + torch.log(torch.cosh(w)) - 0.5 * torch.log1p(t * t) - sig.log()

    def fl_inv(self, z, blk):
        ld, eps, sig = self._par(blk, False)
        return torch.sinh((torch.asinh(z) + eps) / ld.exp()) * sig

    def fuse(self, tr, o, c):
        """Track.finish of a flow arm: the two forecasts of the day -> the conditional mean of the truth's change."""
        m = tr.m
        cur, s = m.nodes(tr.x0[:, S65]), m.s[0, S65, 0, 0]
        a, b = (c - cur) / s, (o - cur) / s
        tr.ab = (a, b)
        return cur + s * self.fl_inv(self.cond(self.fl(a, 1)[0], self.fl(b, 2)[0]), 0)

    def cond(self, za, zb):
        """The imputation of the missing block: mu_d + K ([z_a, z_b] - mu_ab), K per latitude band."""
        K = self.Kd if self.diagK else self.K  # ablation: every channel from its own two forecasts only
        if self.gate_log is not None:  # the track's weight: the diagonal of K_a
            self.gate_log.append(K[:, :, :65].diagonal(dim1=-2, dim2=-1).mean(0))
        x = torch.cat([za, zb], -1)
        return torch.cat([torch.einsum("bnj,ij->bni", x[:, n0:n1] - self.mu_z[g, 65:], K[g]) + self.mu_z[g, :65]
                          for g, (n0, n1) in enumerate(self.bands)], 1)

    def moments(self, z):
        """(B, N, 195) -> the first and second moments per band, float64."""
        S1, S2 = [], []
        for n0, n1 in self.bands:
            v = z[:, n0:n1].detach().double().reshape(-1, NF)
            S1.append(v.mean(0))
            S2.append(v.T @ v / len(v))
        return torch.stack(S1), torch.stack(S2)

    def em_update(self, S1, S2, rho=None):
        """Online EM, the paper's (8) and (10) with C = 1: the statistics of the batch enter with rho_t = t^-gamma
        (t counts on from the batches of init)."""
        self.em_t = self.em_t + 1
        rho = float(self.em_t) ** -self.gamma if rho is None else rho
        self.em_mu = (1 - rho) * self.em_mu + rho * S1  # new tensors: the old ones are in the graph of this call
        self.em_m2 = (1 - rho) * self.em_m2 + rho * S2
        self.refresh()
        return rho

    def refresh(self):
        mu = self.em_mu
        Sig = self.em_m2 - mu[:, :, None] * mu[:, None, :]
        I = torch.eye(NF, dtype=torch.float64, device=mu.device)
        Soo = Sig[:, 65:, 65:]
        # the per-channel gains: channel j from its own a_j, b_j (a 2 x 2 system per band and channel)
        j = torch.arange(65, device=mu.device)
        ia, ib = 65 + j, 130 + j
        A = torch.stack([torch.stack([Sig[:, ia, ia], Sig[:, ia, ib]], -1),
                         torch.stack([Sig[:, ib, ia], Sig[:, ib, ib]], -1)], -2)  # (NB, 65, 2, 2)
        gab = torch.linalg.solve(A + 1e-8 * I[:2, :2], torch.stack([Sig[:, j, ia], Sig[:, j, ib]], -1)[..., None])
        Kd = torch.cat([torch.diag_embed(gab[:, :, 0, 0]), torch.diag_embed(gab[:, :, 1, 0])], -1)  # (NB, 65, 130)
        # the matrix gain, its ridge towards the per-channel gains: (S_d,o + r Kd) (S_oo + r I)^-1
        reg = self.lam * Soo.diagonal(dim1=-2, dim2=-1).mean(-1)[:, None, None] * I[:130, :130]
        K = torch.linalg.solve(Soo + reg, Sig[:, 65:, :65] + reg @ Kd.transpose(1, 2)).transpose(1, 2)
        KS = K @ Sig[:, 65:, :65]  # the error covariance of this gain (any gain: the Joseph form)
        Cv = Sig[:, :65, :65] - KS - KS.transpose(1, 2) + K @ Soo @ K.transpose(1, 2)
        Cv = 0.5 * (Cv + Cv.transpose(1, 2))
        jit = 1e-6 * Sig.diagonal(dim1=-2, dim2=-1).mean(-1)[:, None, None]
        self.K, self.Kd, self.mu_z = K.float(), Kd.float(), mu.float()
        self.Lc = torch.linalg.cholesky(Cv + jit * I[:65, :65])
        self.Ls = torch.linalg.cholesky(Sig + jit * I)

    def kstats(self):
        Ka, Kb = self.K[:, :, :65], self.K[:, :, 65:]
        off = lambda M: float((M - torch.diag_embed(M.diagonal(dim1=-2, dim2=-1))).pow(2).sum((1, 2)).sqrt().mean())  # noqa: E731
        return dict(lam=self.lam, gamma=self.gamma, Kd_a=round(float(self.Kd[:, :, :65].diagonal(dim1=-2, dim2=-1).mean()), 4),
                    Kd_b=round(float(self.Kd[:, :, 65:].diagonal(dim1=-2, dim2=-1).mean()), 4),
                    Ka_diag=round(float(Ka.diagonal(dim1=-2, dim2=-1).mean()), 4),
                    Kb_diag=round(float(Kb.diagonal(dim1=-2, dim2=-1).mean()), 4),
                    Ka_off=round(off(Ka), 4), Kb_off=round(off(Kb), 4),
                    delta=round(float(self.fl_ld.detach().exp().mean()), 4),
                    cond_sd=round(float(self.Lc.pow(2).sum(-1).sqrt().mean()), 4))


class GNNF(FlowOut, ge.GNNE):
    """gnf: gnx's stations (free-form reads and writes) with the EMFlow output."""

    def __init__(self, *args, **kw):
        ge.GNNE.__init__(self, *args, em=False, lat=False, **kw)
        self.init_flow()
        self.extra_ablations = ("nowrite", "diagK")


class ModelF(ge.ModelE):
    def joint(self, d, a, b):
        """z = flow([d, a, b]) with the gradient to the flow, and the joint negative log-likelihood per feature
        under the band's Gaussian (the paper's L1; the inputs are data here)."""
        g = self.g
        zs, ld = zip(*[g.fl(u.detach(), i, live=True) for i, u in enumerate((d, a, b))])
        z, ld = torch.cat(zs, -1), torch.cat(ld, -1)
        B, N = z.shape[:2]
        tot = 0.0
        for i, (n0, n1) in enumerate(g.bands):
            r = (z[:, n0:n1].double() - g.em_mu[i]).transpose(-1, -2)  # (B, 195, n)
            q = torch.linalg.solve_triangular(g.Ls[i], r, upper=False).pow(2).sum(-2)  # (B, n)
            tot = tot + (2 * g.Ls[i].diagonal().log().sum() + q).sum()
        nll = 0.5 * (NF * math.log(2 * math.pi) + tot / (B * N)) - ld.double().sum(-1).mean()
        return z, (nll / NF).float()

    def rollout(self, x0, doy0, steps, tisr, prev, hist=None, tg=None):
        """As gnn_tend.Model.rollout. With tg: the likelihood of the day's data vector in self.nll, and in training
        the online EM step on the moments of the days of this call (used from the next call on)."""
        g = self.g
        if self.mem:
            with torch.no_grad():
                self._core[0].start(hist, doy0, x0)
        p, x, out, nll, S = prev, x0, [], [], []
        for k in range(steps):
            y = self(x, p, doy0 + k, tisr[:, k])
            if tg is not None:
                d = self.nodes(((tg[:, k] - x) / self.s)[:, S65])
                z, n = self.joint(d, *self.last.ab)
                nll.append(n)
                S.append(g.moments(z))
            p, x = x, y
            out.append(y)
        if S and self.training:
            rho = g.em_update(sum(v[0] for v in S) / len(S), sum(v[1] for v in S) / len(S))
            if int(g.em_t) % 50 == 0:
                print(json.dumps(dict(em_t=int(g.em_t), rho=round(rho, 4), **g.kstats())), flush=True)
        self.nll, self.kl = nll, []
        return torch.stack(out, 1)


def make_model_f(S, arm, g0=0.0, seed=0):
    if arm != "gnf":
        return gt.make_model_base(S, arm, g0=g0, seed=seed)
    gnn, shapes = gt.new_gnn(GNNF, S, seed, core_at=None, sgate=True, g0=0.0, shapes=gt.graph_of(S)[2])
    return ModelF(gnn, gt.core_of(S), S.inc, S.lat, S.lon, len(S.lat), len(S.lon)).to(gt.DEV)


def init(a):
    """The start of the flow arms: the gnn's own forecast and the core's own day on training days; the scale of the
    flow = the standard deviation per feature, the moments of z (the plain mean over the batches = online EM with
    rho = 1/n) -> the first gain. Two passes over the same days (a fine grid: the days are not kept in memory).
    Validation loss of the gnn alone and of this start."""
    torch.set_num_threads(a.threads)
    S = gt.setup(C.TRAIN_YEARS + [C.VAL_YEAR])
    vaz = S.z[C.VAL_YEAR]
    m = make_model_f(S, "gnf")
    ge.load_into(m, a.base)
    lp = LpLoss(d=2, p=2, size_average=True, reduction=True)
    info = dict(val_gnn=gt.val_loss(m, vaz, lp))
    m.eval()

    def batches():
        rng = np.random.default_rng(a.seed + 123)
        for _ in range(a.nbatch):
            z = S.z[int(rng.choice(C.TRAIN_YEARS))]
            ds = rng.integers(max(8, m.mem), len(z) - 1, a.batch)
            x, tg = z[ds], z[ds + 1]
            m.rollout(x, days(ds), 1, tg[:, None, TISR], z[ds - 1], hist_of(z, ds, m.mem))
            yield torch.cat([m.nodes(((tg - x) / m.s)[:, S65]), *m.last.ab], -1)  # (batch, N, 195)

    with torch.no_grad():
        s1 = torch.zeros(NF, dtype=torch.float64, device=gt.DEV)
        s2, n = torch.zeros_like(s1), 0
        for u in batches():
            u = u.double()
            s1, s2, n = s1 + u.sum((0, 1)), s2 + (u * u).sum((0, 1)), n + u.shape[0] * u.shape[1]
        m.g.fl_sig.copy_(((s2 - s1 * s1 / n) / (n - 1)).sqrt().float())
        for i, u in enumerate(batches()):
            zz = torch.cat([m.g.fl(u[..., 65 * b:65 * b + 65], b)[0] for b in range(3)], -1)
            m.g.em_update(*m.g.moments(zz), rho=1 / (i + 1))
    info.update(val_start=gt.val_loss(m, vaz, lp), n_days=a.nbatch * a.batch, **m.g.kstats())
    torch.save(dict(state=m.state_dict(), arm="gnf", info=info), os.path.join(OUT, "gnf0.pt"))
    print(json.dumps(info), flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["init"])
    p.add_argument("--base", default="gnn")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--nbatch", type=int, default=64)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    init(p.parse_args())


if __name__ == "__main__":
    main()
