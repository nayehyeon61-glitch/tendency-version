"""Flow matching of gnpS's one-day error ON THE GRID (a small convolutional U-Net), the ArchesWeatherGen form.

Why the grid. gnn_fms.py / gnn_fmo.py draw the error in EOF coordinates of the training years' errors. Measured on
2026-12-08: those EOFs do not carry over to a year the model never saw: 256 EOFs hold 31 % of the training
years' error but their projection holds 21 % of 2016's (k <= 3 alone) and 11 % (k <= 8); the error is local and
high-dimensional, so a basis of 1,452 days is a basis of those days. A convolution shares its weights over the
sphere and learns the local structure instead (ArchesWeatherGen, arXiv 2412.12971, draws on the grid too).

    target      r = (truth(d+1) - gnpS(truth(d))) / sd_c  (65 state channels, sd_c per channel on 2012-2015)
    condition   the state x(d) (67 channels), the deterministic step's increment gnpS(x) - x (65), the season
    B  (crps)   r = G(x, dx, season, z), z ~ N(0, I_32) modulating every layer (FGN, arXiv 2506.10772), trained by
                the fair CRPS of two draws on every channel and point: one forward pass per draw, no flow
    A  (fm)     rectified flow from Gaussian noise: x_s = (1 - s) e + s r, v = r - e (Arches: Euler steps)
    C  (si)     the bridge from the deterministic prediction (r = 0) to the truth: stochastic interpolant
                I_s = s^2 r + eps (1 - s) sqrt(s) e, b regressed on 2 s r - eps sqrt(s) e,
                dX = b ds + eps (1 - s) dW from X_0 = 0 (Chen et al., arXiv 2403.13724)
    OOD         pre-train on 2012-2015, fine-tune on 2016 (the model never trained on it): 8 cross-validation
                blocks (+-12 days excluded) for the 2016 forecasts, the whole year for 2017 (gnn_fmo.py's folds)

    python gnn_fmg.py fit  --kind fm --name fmgA
    python gnn_fmo.py fore --sampler fmgA ...       (gnn_fmo.Sampler loads either kind of checkpoint)
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gnn_cfg as C  # noqa: E402
import gnn_tend as gt  # noqa: E402
import gnn_fms as FMS  # noqa: E402
from gnn_fmo import NB, block_of, fold_mask  # noqa: E402
from gnn_tend import OUT, S65  # noqa: E402


class Conv(nn.Module):
    """3x3 convolution, periodic in longitude, replicated at the poles' edge rows; GroupNorm, SiLU, FiLM(t)."""

    def __init__(self, ci, co, nt):
        super().__init__()
        self.c, self.n, self.f = nn.Conv2d(ci, co, 3), nn.GroupNorm(8, co), nn.Linear(nt, 2 * co)

    def forward(self, x, t):
        x = F.pad(x, (1, 1, 0, 0), mode="circular")
        x = F.pad(x, (0, 0, 1, 1), mode="replicate")
        h = self.n(self.c(x))
        a, b = self.f(t)[:, :, None, None].chunk(2, 1)
        return F.silu(h * (1 + a) + b)


class Block(nn.Module):
    def __init__(self, ci, co, nt):
        super().__init__()
        self.a, self.b = Conv(ci, co, nt), Conv(co, co, nt)
        self.s = nn.Conv2d(ci, co, 1) if ci != co else nn.Identity()

    def forward(self, x, t):
        return self.s(x) + self.b(self.a(x, t), t)


class UNet(nn.Module):
    def __init__(self, cin, cout, w=64, nt=64, nz=0):
        super().__init__()
        self.nz = nz  # > 0: the embedding reads a latent noise vector instead of the flow's time (the CRPS generator)
        self.t = nn.Sequential(nn.Linear(nz + 3 if nz else 10, nt), nn.SiLU(), nn.Linear(nt, nt))
        self.e1, self.e2, self.e3 = Block(cin, w, nt), Block(w, 2 * w, nt), Block(2 * w, 3 * w, nt)
        self.d2, self.d1 = Block(5 * w, 2 * w, nt), Block(3 * w, w, nt)
        self.o = nn.Conv2d(w, cout, 1)
        nn.init.zeros_(self.o.weight)
        nn.init.zeros_(self.o.bias)

    def forward(self, x, s, doy):
        th = 2 * np.pi * doy.float().view(-1, 1) / 365.25
        if self.nz:  # s = the latent noise (n, nz)
            t = self.t(torch.cat([s, torch.sin(th), torch.cos(th), th * 0 + 1], 1))
        else:
            s = s.view(-1, 1)
            t = self.t(torch.cat([s] + [f(np.pi * k * s) for k in (1, 2, 3) for f in (torch.sin, torch.cos)]
                                 + [torch.sin(th), torch.cos(th), s * 0 + 1], 1))
        h1 = self.e1(x, t)
        h2 = self.e2(F.avg_pool2d(h1, 2), t)
        h3 = self.e3(F.avg_pool2d(h2, 2), t)
        u2 = self.d2(torch.cat([F.interpolate(h3, scale_factor=2), h2], 1), t)
        u1 = self.d1(torch.cat([F.interpolate(u2, scale_factor=2), h1], 1), t)
        return self.o(u1)


class GField(nn.Module):
    """v(r_s, s | x, dx, season) on the grid; r in units of sd_c. nz > 0: the generator r = G(x, dx, season, z) of
    the CRPS kind (FGN, arXiv 2506.10772: a low-dimensional noise vector modulates every layer of the network, so
    one draw is one FUNCTION of the state; trained by the fair CRPS of two draws)."""

    def __init__(self, w=64, nz=0):
        super().__init__()
        self.nz = nz
        self.net = UNet(67 + 65 + (0 if nz else 65), 65, w, nz=nz)
        if nz:  # start from small draws that differ, not from the zero output of the flow's net
            nn.init.normal_(self.net.o.weight, std=1e-2)

    def forward(self, rs, s, cond, doy):
        return self.net(cond if self.nz else torch.cat([rs, cond], 1), s, doy)


def cond_of(x, pred):
    """x: (n, 67, H, W) z-units, pred: gnpS(x) -> the condition (n, 132, H, W)."""
    x = x.float().cpu()
    return torch.cat([x, pred.float().cpu()[:, S65] - x[:, S65]], 1)


def loss_of(kind, net, r, cond, dy, eps, gen):
    n = len(r)
    if kind == "crps":  # fair CRPS of two draws, every channel and point (area weights), in units of sd_c
        d1, d2 = (net(None, torch.randn(n, net.nz, generator=gen), cond, dy) for _ in range(2))
        w = loss_of.w
        return ((0.5 * ((d1 - r).abs() + (d2 - r).abs()) - 0.5 * (d1 - d2).abs()) * w).mean()
    e, s = torch.randn(r.shape, generator=gen), torch.rand(n, generator=gen)
    sv = s.view(-1, 1, 1, 1)
    if kind == "fm":
        rs, tgt = (1 - sv) * e + sv * r, r - e
    else:
        rs, tgt = sv ** 2 * r + eps * (1 - sv) * sv.sqrt() * e, 2 * sv * r - eps * sv.sqrt() * e
    return ((net(rs, s, cond, dy) - tgt) ** 2).mean()


def sample(kind, net, cond, dy, steps, eps, gen):
    n, shp = len(cond), (len(cond), 65) + tuple(cond.shape[-2:])
    with torch.no_grad():
        if kind == "crps":
            return net(None, torch.randn(n, net.nz, generator=gen), cond, dy)
        if kind == "fm":
            r = torch.randn(shp, generator=gen)
            for k in range(steps):
                r = r + net(r, torch.full((n,), k / steps), cond, dy) / steps
            return r
        r, ds = torch.zeros(shp), 1.0 / steps
        for k in range(steps):
            s = k * ds
            r = r + net(r, torch.full((n,), s), cond, dy) * ds
            if k < steps - 1:
                r = r + eps * (1 - s) * np.sqrt(ds) * torch.randn(shp, generator=gen)
        return r


class GSampler:
    """The fold model of the valid day's block on the validation year, the 'all' model otherwise."""

    def __init__(self, ck, seed):
        self.ck, self.sd = ck, ck["sd"].view(1, 65, 1, 1)
        self.nets = []
        for st in ck["folds"]:
            n = GField(ck["width"], ck.get("nz", 0))
            n.load_state_dict(st)
            n.eval()
            self.nets.append(n)
        self.gen = torch.Generator().manual_seed(seed)
        self.year = None

    def __call__(self, x, day, pred):
        day = np.asarray(day)
        cond = cond_of(x, pred)
        r = torch.zeros((len(x), 65) + tuple(x.shape[-2:]))
        fold = block_of(day, self.ck["nv"]) if self.year == C.VAL_YEAR else np.full(len(day), NB)
        for k in np.unique(fold):
            sel = torch.from_numpy(fold == k)
            r[sel] = sample(self.ck["kind"], self.nets[k], cond[sel], torch.as_tensor(day[fold == k]),
                            self.ck["steps"], self.ck["eps"], self.gen)
        return r * self.sd


def cmd_fit(a):
    torch.set_num_threads(a.threads)
    torch.manual_seed(a.seed)
    VY = C.VAL_YEAR
    S = gt.setup(sorted(set(C.TRAIN_YEARS) | {VY}))

    def data(y):
        r, z = np.load(FMS.res_path(a.tag, y), mmap_mode="r"), S.z[y]
        idx = np.arange(1, len(r) - 1)
        rr = torch.from_numpy(np.asarray(r[idx], np.float32))
        x = z[idx].float().cpu()
        pred = z[idx + 1].float().cpu().clone()
        pred[:, S65] -= rr
        return rr, cond_of(x, pred).half(), torch.as_tensor(idx)

    T = [data(y) for y in C.TRAIN_YEARS]
    T = [torch.cat(v) for v in zip(*T)]
    V = list(data(VY))
    sd = T[0].pow(2).mean((0, 2, 3)).sqrt()
    T[0], V[0] = T[0] / sd.view(1, 65, 1, 1), V[0] / sd.view(1, 65, 1, 1)
    print(json.dumps(dict(days_train=len(T[0]), days_val=len(V[0]), rms_val_over_train=round(float(V[0].pow(2).mean().sqrt()), 3))),
          flush=True)
    g = torch.Generator().manual_seed(a.seed)

    def batch(D, b):
        return D[0][b], D[1][b].float(), D[2][b]

    def train(net, D, iters, lr, Dv=None, tag=""):
        opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=a.wd)
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, iters)
        best, t0, run = (1e30, None, 0), time.time(), []
        for it in range(1, iters + 1):
            b = torch.randint(len(D[0]), (a.bs,), generator=g)
            loss = loss_of(a.kind, net, *batch(D, b), a.eps, g)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            sch.step()
            run.append(float(loss))
            if Dv is not None and (it % a.val_every == 0 or it == iters):
                net.eval()
                with torch.no_grad():
                    gv = torch.Generator().manual_seed(1)
                    vb = torch.arange(0, len(Dv[0]), 3)
                    vl = float(np.mean([float(loss_of(a.kind, net, *batch(Dv, vb[i:i + 32]), a.eps, gv))
                                        for i in range(0, len(vb), 32)]))
                net.train()
                if vl < best[0]:
                    best = (vl, {k: v.clone() for k, v in net.state_dict().items()}, it)
                print(json.dumps(dict(stage=tag, it=it, loss=round(float(np.mean(run[-a.val_every:])), 4),
                                      val=round(vl, 4), sec=round(time.time() - t0))), flush=True)
        if best[1] is not None:
            net.load_state_dict(best[1])
        return best

    nz = a.nz if a.kind == "crps" else 0
    w = np.cos(np.deg2rad(S.lat))
    loss_of.w = torch.as_tensor(w / w.mean(), dtype=torch.float32).view(1, 1, -1, 1)
    base = GField(a.width, nz)
    print(json.dumps(dict(params=sum(p.numel() for p in base.parameters()))), flush=True)
    b = train(base, T, a.iters, a.lr, V, "pre")
    print(json.dumps(dict(pretrain_best_it=b[2], val=round(b[0], 4))), flush=True)
    st0 = {k: v.clone() for k, v in base.state_dict().items()}
    nv, folds = len(S.z[VY]), []
    for k in list(range(NB)) + ["all"]:
        net = GField(a.width, nz)
        net.load_state_dict(st0)
        if a.ft_iters > 0:
            m = np.ones(len(V[2]), bool) if k == "all" else fold_mask(nv, k)[V[2].numpy()]
            mt = torch.from_numpy(m)
            train(net, [v[mt] for v in V], a.ft_iters, a.ft_lr, None, f"ft{k}")
        folds.append({kk: v.clone() for kk, v in net.state_dict().items()})
        print(json.dumps(dict(fold=str(k), done=True)), flush=True)
    # the draws against 2016's errors, each block by its own fold model: variance ratio, correlation
    ck = dict(kind=a.kind, folds=folds, sd=sd, width=a.width, steps=a.steps, eps=a.eps, tag=a.tag, nv=nv, nz=nz)
    smp = GSampler(ck, 0)
    smp.year = VY
    with torch.no_grad():
        sel = np.arange(0, len(V[2]), 4)
        num = den_s = den_t = 0.0
        for i in range(0, len(sel), 16):
            j = sel[i:i + 16]
            day = V[2][j].numpy()
            x = S.z[VY][day].float().cpu()
            pred = x.clone()
            pred[:, S65] += V[1][j][:, 67:].float()
            out = smp(x, day, pred) / sd.view(1, 65, 1, 1)
            num += float((out * V[0][j]).sum())
            den_s += float((out ** 2).sum())
            den_t += float((V[0][j] ** 2).sum())
    ck["check"] = dict(var_ratio=den_s / den_t, corr=num / np.sqrt(den_s * den_t))
    torch.save(ck, os.path.join(OUT, f"{a.name}.pt"))
    print(json.dumps(dict(name=a.name, **{k: round(v, 4) for k, v in ck["check"].items()})), flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["fit"])
    p.add_argument("--tag", default="gnpS")
    p.add_argument("--kind", default="fm", choices=["fm", "si", "crps"])
    p.add_argument("--nz", type=int, default=32, help="crps: the latent noise's dimension")
    p.add_argument("--name", default="fmgA")
    p.add_argument("--eps", type=float, default=1.0)
    p.add_argument("--width", type=int, default=64)
    p.add_argument("--iters", type=int, default=4000)
    p.add_argument("--ft-iters", type=int, default=400)
    p.add_argument("--ft-lr", type=float, default=2e-4)
    p.add_argument("--bs", type=int, default=16)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--wd", type=float, default=1e-4)
    p.add_argument("--steps", type=int, default=8)
    p.add_argument("--val-every", type=int, default=250)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--threads", type=int, default=4)
    a = p.parse_args()
    cmd_fit(a)


if __name__ == "__main__":
    main()
