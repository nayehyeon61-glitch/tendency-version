"""gnp + : gnif with the projection write at L0, trained inside rollouts (gnn_prj.py of the 5.625 deg experiments,
2026-12-05; the owner's idea of 12-04: link the tendency core's physical space and the latent space by an
information-geometric structure).

Where the decoder's features h (L0, just before the head) meet the physical track a (its change after gnif's own
writes, units of s), the e-projection of the truth's change d on (a, h), per latitude band:

    E[d | a, h] = a + E[e | a, h],   e = d - a,   E[e | a, h] = [a, h, 1] W   (ridge regression)

replaces the track's change a before the output's EM fusion. W comes from moments of every day of every training
rollout (the rollout's own states, not one-day analyses: gnp0, fitted on analyses, diverged after day 6), kept
online with rho_t = t^-gamma like the output's EM step; from PW_WARM steps on W is their ridge solution (PW_LAM on
the standardized columns), coming in linearly over PW_RAMP steps; a trust per channel pw_g (start 1) lets the
rollout loss take less than the full projection; the forecast's gradient goes through the write into the latent and
the track. Everything else is gnif's training (gnn_cmb.train, from gnn and gnf0, rollouts 2-3).

At 5.625 deg: +0.2 % over gnif on days 1-3, then a tie; stable to day 10; the base of gnph (gnn_hot.py).
The bands are gnn_emf's (rows split into GNN_BANDS ranges); at 5.625 deg (32 rows, 8 bands) this is the old code.

    python gnn_prj.py check --arm gnp                (one batch at full size)
    python gnn_prj.py train --tag gnp --arm gnp      (gnp.pt)
    python gnn_prj.py score --name score_gnp --tags gnn gnn_ro gnif gnp --pairs gnp:gnif gnp:gnn
"""
import argparse
import json
import os
import sys

import torch
from torch import nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gnn_cfg as C  # noqa: E402
import gnn_cmb as gc  # noqa: E402

gf, ge, gt = gc.gf, gc.ge, gc.gt
from gnn_tend import OUT, S65  # noqa: E402

NB = C.NB
NX = 65 + gt.A["dim"] + 1  # [a, h, 1]
PW_LAM, PW_WARM = float(os.environ.get("PW_LAM", 0.1)), int(os.environ.get("PW_WARM", 20))
PW_RAMP = int(os.environ.get("PW_RAMP", 100))  # the write comes in over this many steps after PW_WARM
PBUF = ("pw_W", "pw_XX", "pw_XE", "pw_E2", "pw_t")  # the write and its online moments (float64)
ge.EARMS["gnp"] = dict(em=True, lat=True, inv=True, flow=True)
ge.ENEW = ge.ENEW + PBUF
ge.EGATE = ge.EGATE + ("g.pw_g",)  # the trust per channel: the gate's rate, no weight decay


def pw_solve(XX, XE, lam):
    """The ridge regression of e on [a, h, 1] from the raw second moments (NB, NX, NX), (NB, NX, 65): ridge lam on
    the standardized columns, the constant free; a Cholesky band by band. -> W (NB, NX, 65)."""
    mu, me = XX[:, -1, :-1], XE[:, -1]
    Cv = XX[:, :-1, :-1] - mu[:, :, None] * mu[:, None, :]
    sd = Cv.diagonal(dim1=-2, dim2=-1).clamp_min(1e-12).sqrt()
    Rm = Cv / (sd[:, :, None] * sd[:, None, :])
    Cxe = (XE[:, :-1] - mu[:, :, None] * me[:, None, :]) / sd[:, :, None]
    eye = torch.eye(NX - 1, dtype=torch.float64, device=XX.device)
    Wx = []
    for b in range(XX.shape[0]):
        L = torch.linalg.cholesky((0.5 * (Rm[b] + Rm[b].T) + (lam + 1e-9) * eye).contiguous())
        Wx.append(torch.cholesky_solve(Cxe[b].contiguous(), L))
    Wx = torch.stack(Wx) / sd[:, :, None]
    return torch.cat([Wx, (me - torch.einsum("gi,gij->gj", mu, Wx))[:, None]], 1)


def pw_update(g, XX, XE, E2):
    """The online step of the write: the moments of this call's rollout days enter with rho_t = t^-gamma."""
    g.pw_t = g.pw_t + 1
    rho = float(g.pw_t) ** -g.gamma
    g.pw_XX = (1 - rho) * g.pw_XX + rho * XX
    g.pw_XE = (1 - rho) * g.pw_XE + rho * XE
    g.pw_E2 = (1 - rho) * g.pw_E2 + rho * E2
    if int(g.pw_t) >= PW_WARM:
        g.pw_W = pw_solve(g.pw_XX, g.pw_XE, PW_LAM).float()
    return rho


def pw_ramp(g):
    return min(1.0, max(0.0, (float(g.pw_t) - PW_WARM + 1) / PW_RAMP))


def pw_stats(g):
    """What the write explains of the track's error in its own moments (%), its size, the trust."""
    W = g.pw_W.double()
    res = g.pw_E2.sum(-1) - 2 * (W * g.pw_XE).sum((1, 2)) + torch.einsum("gij,gik,gkj->g", W, g.pw_XX, W)
    return dict(pw_t=int(g.pw_t), pw_ramp=round(pw_ramp(g), 3),
                pw_fit_pct=round(float(100 * (1 - res.sum() / g.pw_E2.sum().clamp_min(1e-30))), 2),
                pw_Wmax=round(float(g.pw_W.abs().max()), 2), pw_g=round(float(g.pw_g.mean()), 4),
                pw_g_min=round(float(g.pw_g.min()), 4), pw_g_max=round(float(g.pw_g.max()), 4))


def by_band(g, X, W):
    """[a, h, 1] (B, N, NX) times the band's W (NB, NX, 65) -> (B, N, 65)."""
    return torch.cat([X[:, n0:n1] @ W[b] for b, (n0, n1) in enumerate(g.bands)], 1)


_fin = ge.Track.finish


def _finish_pw(self, o, h):
    """Before the output's fusion: the projection write at L0 (gnp), or the stash of (a, h) for its moments."""
    m, g = self.m, self.g
    pw = getattr(g, "pw_on", False) and not getattr(g, "nopw", False)
    if pw or getattr(m, "stash", None) is not None:
        cur, s = m.nodes(self.x0[:, S65]), m.s[0, S65, 0, 0]
        a = (m.nodes(self.y[:, S65]) - cur) / s
        if getattr(m, "stash", None) is not None:
            m.stash.append((a.detach(), h.detach()))
        if pw:
            X = torch.cat([a, h, torch.ones_like(a[..., :1])], -1)
            ehat = by_band(g, X, g.pw_W)
            if getattr(g, "pw_g", None) is not None:
                ehat = ehat * (g.pw_g * pw_ramp(g))
            self.y = self.y.index_copy(1, m.i65, self.y[:, S65] + m.grid(ehat * s))
    return _fin(self, o, h)


ge.Track.finish = _finish_pw
_mk = gc.make_model


class ModelP(gc.ModelC):
    """gnp: gnif's rollout; in training (with the truth) the write's moments of every day of the call, then the
    online step. pw_day: what the write as it was BEFORE this call explained of the track's error on this call's
    days (out of sample), by the day of the rollout: sums of [the error^2, the residual^2]."""
    pw_day = None

    def rollout(self, x0, doy0, steps, tisr, prev, hist=None, tg=None):
        g = self.g
        if not (self.training and tg is not None):
            return super().rollout(x0, doy0, steps, tisr, prev, hist, tg=tg)
        self.stash = []
        W0, on = g.pw_W, not g.nopw
        try:
            out = super().rollout(x0, doy0, steps, tisr, prev, hist, tg=tg)
            with torch.no_grad():
                dev = g.pw_XX.device
                XX = torch.zeros(NB, NX, NX, dtype=torch.float64, device=dev)
                XE = torch.zeros(NB, NX, 65, dtype=torch.float64, device=dev)
                E2 = torch.zeros(NB, 65, dtype=torch.float64, device=dev)
                for k, (av, h) in enumerate(self.stash):
                    x = x0 if k == 0 else out[:, k - 1]
                    d = self.nodes(((tg[:, k] - x) / self.s)[:, S65])
                    Xf = torch.cat([av, h, torch.ones_like(av[..., :1])], -1)
                    Ef = d - av
                    for b, (n0, n1) in enumerate(g.bands):
                        X, E = Xf[:, n0:n1].reshape(-1, NX).double(), Ef[:, n0:n1].reshape(-1, 65).double()
                        XX[b] += X.T @ X / len(X)
                        XE[b] += X.T @ E / len(X)
                        E2[b] += (E ** 2).mean(0)
                    if on and self.pw_day is not None:
                        r = Ef - by_band(g, Xf, W0) * g.pw_g
                        self.pw_day.setdefault(k, [0.0, 0.0])
                        self.pw_day[k][0] += float((Ef ** 2).mean())
                        self.pw_day[k][1] += float((r ** 2).mean())
                K = len(self.stash)
                pw_update(g, XX / K, XE / K, E2 / K)
                if int(g.pw_t) % 50 == 0:
                    st = pw_stats(g)
                    if self.pw_day:
                        st["pw_oos_pct_by_day"] = [round(100 * (1 - v[1] / max(v[0], 1e-30)), 2)
                                                   for _, v in sorted(self.pw_day.items())]
                    self.pw_day = {}
                    print(json.dumps(st), flush=True)
        finally:
            self.stash = None
        return out


def make_model(S, arm, g0=0.0, seed=0):
    """Every arm of gnn_cmb, and gnp (gnif's structure + the write's buffers and trust)."""
    if arm != "gnp":
        return _mk(S, arm, g0=g0, seed=seed)
    m = _mk(S, "gnif", g0=g0, seed=seed)
    dev = next(m.parameters()).device
    m.__class__ = ModelP
    m.stash, m.pw_day = None, {}
    m.g.register_buffer("pw_W", torch.zeros(NB, NX, 65, device=dev))
    m.g.register_buffer("pw_XX", torch.zeros(NB, NX, NX, dtype=torch.float64, device=dev))
    m.g.register_buffer("pw_XE", torch.zeros(NB, NX, 65, dtype=torch.float64, device=dev))
    m.g.register_buffer("pw_E2", torch.zeros(NB, 65, dtype=torch.float64, device=dev))
    m.g.register_buffer("pw_t", torch.zeros((), dtype=torch.float64, device=dev))
    m.g.pw_g = nn.Parameter(torch.ones(65, device=dev))
    m.g.pw_on, m.g.nopw = True, False
    m.g.extra_ablations = tuple(m.g.extra_ablations) + ("nopw",)
    return m


gc.make_model = gt.make_model = make_model  # gnn_cmb.train / check and gnn_tend.score build through these names
gt.Model.stash = None


def args(p):
    """gnn_cmb's arguments with gnp's arm (gnif's values)."""
    p.add_argument("--tag")
    p.add_argument("--arm", default="gnp", choices=["gnp"])
    p.add_argument("--init", default="gnn")
    p.add_argument("--flow-init", default="gnf0")
    p.add_argument("--iters", type=int, default=1000)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--new-lr", type=float, default=1e-3)
    p.add_argument("--gate-lr", type=float, default=1e-3)
    p.add_argument("--cal-lr", type=float, default=1e-2)
    p.add_argument("--flow-lr", type=float, default=3e-4)
    p.add_argument("--nll", type=float, default=0.05)
    p.add_argument("--beta", type=float, default=0.01)
    p.add_argument("--trk", type=float, default=0.0)
    p.add_argument("--g0", default=os.path.join(OUT, ge.G0))
    p.add_argument("--rollout", type=int, nargs="+", default=[2, 3])
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--log-every", type=int, default=50)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--threads", type=int, default=4)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["train", "check", "score"])
    args(p)
    gt.score_args(p)
    a = p.parse_args()
    {"train": gc.train, "check": gc.check, "score": gt.score}[a.cmd](a)


if __name__ == "__main__":
    main()
