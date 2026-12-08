"""The stochastic daily step: a sampler of the model's one-day error inside the rollout, the forecast = the members'
mean (the answer to the owner's question of 2026-12-08 12:06 KST, "a structure that gets below 700 with flow
matching").

Why. Two gnpS forecasts started one day apart agree with each other at day 10 far more than either agrees with the
truth (z500 2017: 0.56 against 0.31): the truth leaves the model's trajectory by the model's error of every day, and
a deterministic model has no such term, so its members do not part. A correction of the mean cannot lower the
day-10 error (the damped forecast already is the conditional mean of its own information); the mean of members that
are as far from each other as the truth is from them can: for exchangeable members with a signal share s the mean
of M has the correlation s sqrt(M / (1 + (M - 1) s)) (s = 0.31: 0.49 with 8 members).

    step        x(t+1) = model(x(t)) + alpha r,  r ~ p(the model's one-day error | x(t)),  every day 1..10
    r           teacher-forced: truth(t+1) - model(truth(t)) on the training years (`resid`)
    samplers    lib   a true residual field of another training day of the same season (the right size and
                      structure, no dependence on the state): the bound of a sampler that ignores the state
                fm    conditional flow matching in the EOF coordinates of the residual (all scales): from Gaussian
                      noise to the residual, the field reads the large-scale coordinates of the state and the
                      season (rectified flow, independent coupling; `fit`)
    forecast    M members from every IC, the same model, independent draws every day (--anti: in +- pairs, whose
                mean keeps the deterministic run in the linear regime); the stored forecast is the members' mean,
                in the file format of gnn_d3.py fore (a blend ingredient of gnn_kmsf.py)
    the check   per lead: the correlation between two members against the one between a member and the truth
                (equal = exchangeable), the members' spread against the error of their mean, and the mean's skill
                against one member's

    python gnn_fms.py resid --tag gnpS
    python gnn_fms.py fore  --tag gnpS --sampler lib --members 8 --name gE
    python gnn_fms.py fit   --tag gnpS --name fmsF           # the flow-matching sampler
    python gnn_fms.py fore  --tag gnpS --sampler fmsF --members 8 --name gF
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
import gnn_fma as FA  # noqa: E402
from gnn_tend import OUT, R, S65, days, hist_of  # noqa: E402
from pgcfm.kai_tend import TISR  # noqa: E402

L = 10


def res_path(tag, y):
    return os.path.join(OUT, f"fms_res_{tag}_{y}.npy")


def one_day(m, z, j):
    """The model's day from the true states of the days j (its memory warmed up on the days before)."""
    tis = torch.stack([z[int(k) + 1:int(k) + 2][:, TISR] for k in j])
    return m.rollout(z[j], days(j), 1, tis, z[np.maximum(j - 1, 0)], hist_of(z, j, m.mem) if m.mem else None)[:, 0]


def cmd_resid(a):
    """res[d] = truth(d + 1) - model(truth(d)), the 65 state channels in z-units, d = 1 .. len - 2 (else 0)."""
    torch.set_num_threads(a.threads)
    years = sorted(set(C.TRAIN_YEARS) | {C.VAL_YEAR})
    S = gt.setup(years)
    m = D3.gnn_model(S, a.tag, core_ok=True)
    for y in years:
        z, t0 = S.z[y], time.time()
        res = np.zeros((len(z), 65) + tuple(z[0].shape[-2:]), np.float16)
        idx = np.arange(1, len(z) - 1)
        with torch.no_grad():
            for i in range(0, len(idx), a.batch):
                j = idx[i:i + a.batch]
                res[j] = (z[j + 1][:, S65] - one_day(m, z, j)[:, S65]).cpu().numpy().astype(np.float16)
        np.save(res_path(a.tag, y) + ".tmp.npy", res)
        os.replace(res_path(a.tag, y) + ".tmp.npy", res_path(a.tag, y))
        r = res[idx].astype(np.float32)
        print(json.dumps(dict(year=y, days=len(idx), rms=round(float(np.sqrt((r ** 2).mean())), 4),
                              sec=round(time.time() - t0))), flush=True)


# ------------------------------------------------------------------------------------------------ the samplers
class Lib:
    """A true one-day error of another training day within --window days of the season."""

    def __init__(self, tag, window, seed):
        self.res = [np.load(res_path(tag, y), mmap_mode="r") for y in C.TRAIN_YEARS]
        self.w, self.rng = window, np.random.default_rng(seed)

    def __call__(self, x, day):
        out = []
        for d in np.asarray(day):
            r = self.res[self.rng.integers(len(self.res))]
            k = int(np.clip(d + self.rng.integers(-self.w, self.w + 1), 1, len(r) - 2))
            out.append(np.asarray(r[k], np.float32))
        return torch.from_numpy(np.stack(out))


class ResBasis:
    """The EOFs of the one-day error fields (65 channels, area weighted) of the training years."""

    def __init__(self, S):
        w = np.cos(np.deg2rad(S.lat))
        self.sw = torch.as_tensor(np.sqrt(w / w.mean()), dtype=torch.float32).view(1, 1, -1, 1)
        self.shape = (65, len(S.lat), len(S.lon))
        self.E = self.sig = None

    def fit(self, tag, npc):
        V = []
        for y in C.TRAIN_YEARS:
            r = np.load(res_path(tag, y), mmap_mode="r")
            V.append((torch.from_numpy(np.asarray(r[1:len(r) - 1], np.float32)) * self.sw).flatten(1))
        V = torch.cat(V)
        ev, U = torch.linalg.eigh((V @ V.T).double())
        ev, U = ev.flip(0).clamp_min(0), U.flip(1)
        self.E = ((U[:, :npc].T.float() @ V) / ev[:npc].float().sqrt()[:, None]).contiguous()
        self.sig = (ev[:npc] / len(V)).sqrt().float()
        cum = (ev.cumsum(0) / ev.sum()).numpy()
        return {n: round(float(cum[n - 1]), 4) for n in (32, 64, 128, 256, 384, 512, 768) if n <= len(cum)}

    def q(self, r):
        return (r * self.sw).flatten(1) @ self.E.T

    def field(self, q):
        return (q @ self.E).view(len(q), *self.shape) / self.sw


class ResField(nn.Module):
    """v(r_s, s | c): the velocity of the flow from noise to the whitened residual coordinates; c = the state's
    large-scale coordinates (whitened) and the season."""

    def __init__(self, n, nc, hid=512, depth=3):
        super().__init__()
        din = n + 7 + nc + 2
        layers, d = [], din
        for _ in range(depth):
            layers += [nn.Linear(d, hid), nn.SiLU()]
            d = hid
        self.mlp = nn.Sequential(*layers, nn.Linear(d, n))
        self.skip = nn.Linear(din, n)

    def forward(self, rs, s, c, doy):
        s = s.view(-1, 1)
        sf = torch.cat([s] + [f(np.pi * k * s) for k in (1, 2, 3) for f in (torch.sin, torch.cos)], 1)
        th = 2 * np.pi * doy.float().view(-1, 1) / 365.25
        x = torch.cat([rs, sf, c, torch.sin(th), torch.cos(th)], 1)
        return self.skip(x) + self.mlp(x)


class FMSampler:
    """r = the flow's end point from Gaussian noise (Euler, --steps), back on the grid."""

    def __init__(self, ck, S, seed):
        self.rb, self.ls = ResBasis(S), FA.LargeScale(S, ck["k0"]).load(ck["ls"])
        self.rb.E, self.rb.sig = ck["E"], ck["sig"]
        self.net = ResField(len(ck["sig"]), len(self.ls.sig), ck["hid"], ck["depth"])
        self.net.load_state_dict(ck["state"])
        self.net.eval()
        self.steps, self.gen = ck["steps"], torch.Generator().manual_seed(seed)

    def __call__(self, x, day):
        day = np.asarray(day)
        c = self.ls.q(self.ls.anom(x, day)) / self.ls.sig
        r = torch.randn(len(x), len(self.rb.sig), generator=self.gen)
        with torch.no_grad():
            for k in range(self.steps):
                r = r + self.net(r, torch.full((len(x),), k / self.steps), c, torch.as_tensor(day)) / self.steps
        return self.rb.field(r * self.rb.sig)


def cmd_fit(a):
    """The flow-matching sampler of the residual: pairs (state, its one-day error) of the training years, the
    checkpoint by the validation year's flow-matching loss."""
    torch.set_num_threads(a.threads)
    torch.manual_seed(a.seed)
    VY = C.VAL_YEAR
    years = sorted(set(C.TRAIN_YEARS) | {VY})
    S = gt.setup(years)
    ls, rb = FA.basis_of(S, a), ResBasis(S)
    info = rb.fit(a.tag, a.rpc)
    print(json.dumps(dict(residual_eofs=a.rpc, explained=info)), flush=True)

    def data(ys):
        Q, Cc, Dy = [], [], []
        for y in ys:
            r, z = np.load(res_path(a.tag, y), mmap_mode="r"), S.z[y]
            idx = np.arange(1, len(r) - 1)
            for i in range(0, len(idx), 128):
                j = idx[i:i + 128]
                Q.append(rb.q(torch.from_numpy(np.asarray(r[j], np.float32))) / rb.sig)
                Cc.append(ls.q(ls.anom(z[j], j)) / ls.sig)
                Dy.append(torch.as_tensor(j))
        return torch.cat(Q), torch.cat(Cc), torch.cat(Dy)

    T, V = data(C.TRAIN_YEARS), data([VY])
    net = ResField(a.rpc, len(ls.sig), a.hid, a.depth)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=a.wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.iters)
    g = torch.Generator().manual_seed(a.seed)

    def loss_of(D_, idx, gen):
        r, c, dy = (v[idx] for v in D_)
        e, s = torch.randn(r.shape, generator=gen), torch.rand(len(idx), generator=gen)
        rs = (1 - s[:, None]) * e + s[:, None] * r
        return ((net(rs, s, c, dy) - (r - e)) ** 2).mean()

    def val():
        net.eval()
        with torch.no_grad():
            gv = torch.Generator().manual_seed(1)
            fl = float(np.mean([float(loss_of(V, torch.arange(len(V[0])), gv)) for _ in range(8)]))
            r = torch.randn(V[0].shape, generator=gv)
            for k in range(a.steps):
                r = r + net(r, torch.full((len(r),), k / a.steps), V[1], V[2]) / a.steps
        net.train()
        # the samples' variance over the data's (per coordinate, mean) and the largest coordinates' ratio
        return fl, float(r.var(0).mean() / V[0].var(0).mean()), float(r[:, :32].var(0).mean() / V[0][:, :32].var(0).mean())

    best, log, t0 = (1e30, None, 0), [], time.time()
    for it in range(1, a.iters + 1):
        loss = loss_of(T, torch.randint(len(T[0]), (a.bs,), generator=g), g)
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        if it % a.val_every == 0 or it == a.iters:
            fl, vr, vr32 = val()
            if fl < best[0]:
                best = (fl, {k: v.clone() for k, v in net.state_dict().items()}, it)
            log.append(dict(it=it, loss=round(float(loss), 4), val_fm=round(fl, 4), var_ratio=round(vr, 3),
                            var_ratio_32=round(vr32, 3)))
            if it % (10 * a.val_every) == 0 or it == a.iters:
                print(json.dumps(dict(log[-1], sec=round(time.time() - t0))), flush=True)
    torch.save(dict(state=best[1], E=rb.E, sig=rb.sig, ls=ls.state(), k0=a.k0, hid=a.hid, depth=a.depth, steps=a.steps,
                    tag=a.tag, best_it=best[2], log=log, explained=info), os.path.join(OUT, f"{a.name}.pt"))
    print(json.dumps(dict(name=a.name, best_it=best[2], best=round(best[0], 4))), flush=True)


# ------------------------------------------------------------------------------------------------ the forecast
def cmd_fore(a):
    torch.set_num_threads(a.threads)
    S = gt.setup(a.years)
    m = D3.gnn_model(S, a.tag, core_ok=True)
    if a.alpha == 0:  # the deterministic rollout itself (the check against gnn_d3.py roll)
        samp = None
    elif a.sampler == "lib":
        samp = Lib(a.tag, a.window, a.seed)
    else:
        samp = FMSampler(torch.load(os.path.join(OUT, f"{a.sampler}.pt"), map_location="cpu", weights_only=False),
                         S, a.seed)
    M, c = a.members, list(gt.contract.CHANNEL_NAMES).index("z500")
    assert not a.anti or M % 2 == 0, "--anti: an even number of members"
    w = np.cos(np.deg2rad(S.lat))
    w = torch.as_tensor(w / w.mean(), dtype=torch.float32).view(1, 1, -1, 1)
    zclim = torch.from_numpy(R.zscore(np.asarray(S.clim, np.float32), S.mean, S.std)[:, c])
    nc_ = len(zclim) - 1
    for y in a.years:
        z, t0 = S.z[y], time.time()
        ics = np.arange(0, len(z) - L, a.ic_stride)
        if y == C.VAL_YEAR:
            ics = ics[ics >= 1]
        ics = ics[:a.limit] if a.limit else ics
        out = np.zeros((len(ics), L) + tuple(z[0].shape), np.float16)
        acc = {k: torch.zeros(L, dtype=torch.float64) for k in ("mt", "mm", "tt", "m1t", "m1m1", "mem", "pair", "err", "spr")}
        bs = max(1, a.batch // M)
        with torch.no_grad():
            for i in range(0, len(ics), bs):
                j0 = ics[i:i + bs]
                j, b, st = np.repeat(j0, M), len(j0), dict(k=0)

                def hook(mod, inp, outp):
                    k = st["k"]
                    st["k"] += 1
                    if a.anti:  # the pair's second member takes the opposite draw
                        r = samp(inp[0][::2], (j + k)[::2])
                        r = torch.stack([r, -r], 1).flatten(0, 1)
                    else:
                        r = samp(inp[0], j + k)
                    o = outp.clone()
                    o[:, S65] = o[:, S65] + a.alpha * r.to(o.device, o.dtype)
                    return o

                tis = torch.stack([z[int(k) + 1:int(k) + 1 + L][:, TISR] for k in j])
                h = m.register_forward_hook(hook) if a.alpha > 0 else None
                f = m.rollout(z[j], days(j), L, tis, z[np.maximum(j - 1, 0)], hist_of(z, j, m.mem) if m.mem else None)
                if h is not None:
                    h.remove()
                f = f.view(b, M, L, *f.shape[2:]).cpu()
                out[i:i + b] = f.mean(1).numpy().astype(np.float16)
                # z500 anomalies (z-units): the members (b, M, L, H, W), their mean, the truth
                dd = np.minimum(j0[:, None] + 1 + np.arange(L)[None], nc_)
                cl = zclim[dd]
                am = f[:, :, :, c] - cl[:, None]
                at = torch.stack([z[int(k) + 1:int(k) + 1 + L][:, c] for k in j0]).cpu() - cl
                mean = am.mean(1)
                ip = lambda u, v: (u * v * w).sum((-2, -1)).double()  # noqa: E731
                acc["mt"] += ip(mean, at).sum(0)
                acc["mm"] += ip(mean, mean).sum(0)
                acc["tt"] += ip(at, at).sum(0)
                acc["m1t"] += ip(am, at[:, None]).mean(1).sum(0)
                acc["m1m1"] += ip(am, am).mean(1).sum(0)
                if M > 1:
                    if a.anti:  # pairs of members of different +- pairs
                        tot = ip(am.sum(1), am.sum(1)) - ip(am, am).sum(1)
                        same = 2 * ip(am[:, 0::2], am[:, 1::2]).sum(1)
                        acc["pair"] += ((tot - same) / (M * (M - 2))).sum(0) if M > 2 else 0
                    else:
                        acc["pair"] += ((ip(am.sum(1), am.sum(1)) - ip(am, am).sum(1)) / (M * (M - 1))).sum(0)
                    acc["spr"] += ((am - mean[:, None]) ** 2 * w).mean((-2, -1)).double().sum(1).sum(0) / (M - 1)
                acc["err"] += ((mean - at) ** 2 * w).mean((-2, -1)).double().sum(0)
        p = os.path.join(OUT, f"{a.name}_{y}.npy")
        np.save(p + ".tmp.npy", out)
        os.replace(p + ".tmp.npy", p)
        np.save(os.path.join(OUT, f"{a.name}_{y}_ics.npy"), ics)
        n, sd = len(ics), float(S.std[c])
        rows = dict(acc_mean=acc["mt"] / (acc["mm"] * acc["tt"]).sqrt(),
                    acc_member=acc["m1t"] / (acc["m1m1"] * acc["tt"]).sqrt(),
                    member_member=acc["pair"] / acc["m1m1"],
                    var_member=acc["m1m1"] / acc["tt"], var_mean=acc["mm"] / acc["tt"],
                    rmse_mean=(acc["err"] / n).sqrt() * sd, spread=(acc["spr"] / n).sqrt() * sd)
        d = dict(year=y, name=a.name, ics=n, members=M, alpha=a.alpha, sampler=a.sampler, anti=a.anti, var="z500",
                 sec=round(time.time() - t0), **{k: [round(float(x), 3 if "rmse" not in k and k != "spread" else 1)
                                                 for x in v] for k, v in rows.items()})
        print(json.dumps(d), flush=True)
        with open(os.path.join(OUT, f"{a.name}_{y}_diag.json"), "w") as fh:
            json.dump(d, fh)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["resid", "fit", "fore"])
    p.add_argument("--tag", default="gnpS", help="the model of the deterministic step (a checkpoint of GNN_OUT)")
    p.add_argument("--name", default="gE")
    p.add_argument("--sampler", default="lib", help="lib, or the name of a fitted flow-matching sampler")
    p.add_argument("--members", type=int, default=8)
    p.add_argument("--alpha", type=float, default=1.0, help="the size of the draw (1 = the one-day error itself)")
    p.add_argument("--anti", action="store_true", help="members in +- pairs")
    p.add_argument("--window", type=int, default=30, help="lib: days of the season around the state's day")
    p.add_argument("--k0", type=int, default=3)
    p.add_argument("--npc", type=int, default=96, help="the state's large-scale coordinates (gnn_fma.py basis)")
    p.add_argument("--rpc", type=int, default=256, help="fit: EOFs of the residual")
    p.add_argument("--iters", type=int, default=4000)
    p.add_argument("--bs", type=int, default=256)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--wd", type=float, default=1e-2)
    p.add_argument("--hid", type=int, default=512)
    p.add_argument("--depth", type=int, default=3)
    p.add_argument("--steps", type=int, default=8)
    p.add_argument("--val-every", type=int, default=100)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--years", type=int, nargs="+", default=[C.VAL_YEAR, C.TEST_YEAR])
    p.add_argument("--ic-stride", type=int, default=3)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--limit", type=int, default=0, help="fore: only the first ICs (a test)")
    p.add_argument("--threads", type=int, default=4)
    a = p.parse_args()
    {"resid": cmd_resid, "fit": cmd_fit, "fore": cmd_fore}[a.cmd](a)


if __name__ == "__main__":
    main()
