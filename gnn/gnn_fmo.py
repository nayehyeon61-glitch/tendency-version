"""Flow-matching samplers of gnpS's one-day error drawn from what the literature does (the owner's thread of
2026-12-08 12:46 KST, "flow matching로 713에서 50 정도 더": research first, then implement). Built on gnn_fms.py
(the stochastic daily step x(t+1) = gnpS(x(t)) + alpha r every day 1..10, forecast = the members' mean); this file
only adds samplers, the rest (rollout, members, the members' diagnostics, the stored forecast) is gnn_fms.cmd_fore.

What is new against gnn_fms.py's lib / fmsF (teacher-forced errors of the TRAINING years, which the model has fitted):

    A   out-of-distribution residuals (ArchesWeatherGen, arXiv 2412.12971): the deterministic model's error on its own
        training years is too small and shaped by over-fitting; the generator is fine-tuned on the residuals of a
        year the model never saw (here 2016), and the noise is scaled (rho) until the spread matches the error.
        To keep 2016 usable for the blend weights the fine-tune is cross-validated: 8 blocks of the year, the model
        that draws for a valid day of block k never saw block k +- 12 days. 2017 uses the fine-tune on all of 2016.
        The field reads the state's large-scale coordinates AND the deterministic prediction's (Arches conditions on
        both).
    libv the bound of A without the state: a true 2016 residual field of a day of the same season (block-excluded
        on 2016 as above).
    C   the bridge (stochastic interpolant, Chen et al. ICML 2024, arXiv 2403.13724; the paired form of a
        Schroedinger bridge): from the deterministic prediction (residual 0) to the truth's residual,
        I_s = s^2 r + eps (1 - s) sqrt(s) z, drift regressed on R = 2 s r - eps sqrt(s) z,
        sampled by dX = b ds + eps (1 - s) dW from X_0 = 0.

    python gnn_fmo.py fit  --kind fm --name fmoA          # pre-train on 2012-2015, fine-tune on 2016 (9 models)
    python gnn_fmo.py fit  --kind si --name fmoC --eps 1
    python gnn_fmo.py fore --sampler fmoA --alpha 1.0 --members 8 --name oA   # = gnn_fms.cmd_fore with this sampler
    python gnn_fmo.py fore --sampler libv --members 8 --name oL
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
import gnn_fma as FA  # noqa: E402
import gnn_fms as FMS  # noqa: E402
import gnn_d3 as D3  # noqa: E402
from gnn_tend import OUT, R, S65, days, hist_of  # noqa: E402
from pgcfm.kai_tend import TISR  # noqa: E402

L = FMS.L

NB = 8  # cross-validation blocks of the validation year
BUF = int(os.environ.get("GNN_FM_BUF", 12))  # days excluded around a held-out block / valid day (smoke runs on
# a few-week year set it lower: with 12 no day of a 24-day year is eligible)


def eligible(d, n, w):
    """Whether a day k in [d-w, d+w] (clipped to 1..n-2) with |k-d| > BUF exists: else the sampler would loop forever."""
    return max(1, d - w) < d - BUF or min(n - 2, d + w) > d + BUF


def block_of(day, n):
    return np.minimum(np.asarray(day) * NB // n, NB - 1)


def fold_mask(n, k):
    """Days of the validation year a fold-k model may train on: not block k, not within BUF days of it."""
    d = np.arange(n)
    lo, hi = k * n // NB, (k + 1) * n // NB - 1
    return (d < lo - BUF) | (d > hi + BUF)


class Net(nn.Module):
    """v(r_s, s | c): c = the state's and the deterministic prediction's large-scale coordinates (whitened), season."""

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
        return self.skip(x := torch.cat([rs, sf, c, torch.sin(th), torch.cos(th)], 1)) + self.mlp(x)


def ctx(ls, x, pred, day):
    """The context of the draw: large-scale coordinates of the state and of the deterministic prediction."""
    return torch.cat([ls.q(ls.anom(x, day)) / ls.sig, ls.q(ls.anom(pred, np.asarray(day) + 1)) / ls.sig], 1)


def loss_of(kind, net, r, c, dy, eps, gen):
    n = len(r)
    z, s = torch.randn(r.shape, generator=gen), torch.rand(n, generator=gen)
    sv = s[:, None]
    if kind == "fm":  # rectified flow from Gaussian noise
        rs, tgt = (1 - sv) * z + sv * r, r - z
    else:  # the stochastic interpolant from the point 0 (the deterministic prediction)
        rs, tgt = sv ** 2 * r + eps * (1 - sv) * sv.sqrt() * z, 2 * sv * r - eps * sv.sqrt() * z
    return ((net(rs, s, c, dy) - tgt) ** 2).mean()


def sample(kind, net, c, dy, n, steps, eps, gen):
    with torch.no_grad():
        if kind == "fm":
            r = torch.randn(len(c), n, generator=gen)
            for k in range(steps):
                r = r + net(r, torch.full((len(c),), k / steps), c, dy) / steps
            return r
        r, ds = torch.zeros(len(c), n), 1.0 / steps
        for k in range(steps):
            s = k * ds
            r = r + net(r, torch.full((len(c),), s), c, dy) * ds
            if k < steps - 1:
                r = r + eps * (1 - s) * np.sqrt(ds) * torch.randn(r.shape, generator=gen)
        return r


def cmd_fit(a):
    torch.set_num_threads(a.threads)
    torch.manual_seed(a.seed)
    VY = C.VAL_YEAR
    S = gt.setup(sorted(set(C.TRAIN_YEARS) | {VY}), raw=True)
    ls, rb = FA.basis_of(S, a), FMS.ResBasis(S)
    info = rb.fit(a.tag, a.rpc)

    def data(y):
        r, z = np.load(FMS.res_path(a.tag, y), mmap_mode="r"), S.z[y]
        idx = np.arange(1, len(r) - 1)
        Q, Cc = [], []
        for i in range(0, len(idx), 128):
            j = idx[i:i + 128]
            rr = torch.from_numpy(np.asarray(r[j], np.float32))
            x = z[j].float().cpu()
            pred = z[j + 1].float().cpu().clone()
            pred[:, S65] -= rr  # gnpS(truth(d)) = truth(d + 1) - r(d)
            Q.append(rb.q(rr) / rb.sig)
            Cc.append(ctx(ls, x, pred, j))
        return torch.cat(Q), torch.cat(Cc), torch.as_tensor(idx)

    T = [data(y) for y in C.TRAIN_YEARS]
    T = tuple(torch.cat(v) for v in zip(*T))
    V = data(VY)
    rms = dict(train=float(T[0].pow(2).mean().sqrt()), val=float(V[0].pow(2).mean().sqrt()))
    print(json.dumps(dict(residual_eofs=a.rpc, explained=info, whitened_rms=rms)), flush=True)

    def train(net, D, iters, lr, gen, Dv=None):
        opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=a.wd)
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, iters)
        best, t0 = (1e30, None, 0), time.time()
        for it in range(1, iters + 1):
            b = torch.randint(len(D[0]), (a.bs,), generator=gen)
            loss = loss_of(a.kind, net, D[0][b], D[1][b], D[2][b], a.eps, gen)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sch.step()
            if Dv is not None and (it % a.val_every == 0 or it == iters):
                with torch.no_grad():
                    gv = torch.Generator().manual_seed(1)
                    vl = float(np.mean([float(loss_of(a.kind, net, *Dv, a.eps, gv)) for _ in range(4)]))
                if vl < best[0]:
                    best = (vl, {k: v.clone() for k, v in net.state_dict().items()}, it)
                if it % (5 * a.val_every) == 0 or it == iters:
                    print(json.dumps(dict(it=it, loss=round(float(loss), 4), val=round(vl, 4),
                                          sec=round(time.time() - t0))), flush=True)
        if best[1] is not None:
            net.load_state_dict(best[1])
        return best

    g = torch.Generator().manual_seed(a.seed)
    nc = T[1].shape[1]
    base = Net(a.rpc, nc, a.hid, a.depth)
    b = train(base, T, a.iters, a.lr, g, V)  # pre-train on the training years, best by 2016's loss
    print(json.dumps(dict(pretrain_best_it=b[2], val=round(b[0], 4))), flush=True)
    st0 = {k: v.clone() for k, v in base.state_dict().items()}
    folds = []
    nv = len(S.z[VY])
    for k in list(range(NB)) + ["all"]:
        net = Net(a.rpc, nc, a.hid, a.depth)
        net.load_state_dict(st0)
        if a.ft_iters > 0:
            m = np.ones(len(V[2]), bool) if k == "all" else fold_mask(nv, k)[V[2].numpy()]
            Dk = tuple(v[torch.from_numpy(m)] for v in V)
            train(net, Dk, a.ft_iters, a.ft_lr, g)
        folds.append(net.state_dict())
    # the samples' size against the data's on 2016 (each block by its own fold model)
    with torch.no_grad():
        out = torch.zeros_like(V[0])
        blk = block_of(V[2].numpy(), nv)
        for k in range(NB):
            net = Net(a.rpc, nc, a.hid, a.depth)
            net.load_state_dict(folds[k])
            net.eval()
            sel = torch.from_numpy(blk == k)
            out[sel] = sample(a.kind, net, V[1][sel], V[2][sel], a.rpc, a.steps, a.eps, g)
        vr = float(out.var(0).mean() / V[0].var(0).mean())
        vr32 = float(out[:, :32].var(0).mean() / V[0][:, :32].var(0).mean())
        # the conditional mean's share: correlation of the sample with the truth's residual (whitened)
        cor = float((out * V[0]).sum() / (out.norm() * V[0].norm()))
    torch.save(dict(kind=a.kind, folds=folds, E=rb.E, sig=rb.sig, ls=ls.state(), k0=a.k0, hid=a.hid, depth=a.depth,
                    rpc=a.rpc, nc=nc, steps=a.steps, eps=a.eps, tag=a.tag, nv=nv, explained=info),
               os.path.join(OUT, f"{a.name}.pt"))
    print(json.dumps(dict(name=a.name, var_ratio_2016=round(vr, 3), var_ratio_32=round(vr32, 3),
                          corr_sample_truth=round(cor, 4))), flush=True)


class Sampler:
    """The fold model of the valid day's block on the validation year, the 'all' model otherwise."""

    def __init__(self, ck, S, seed):
        self.ck, self.rb, self.ls = ck, FMS.ResBasis(S), FA.LargeScale(S, ck["k0"]).load(ck["ls"])
        self.rb.E, self.rb.sig = ck["E"], ck["sig"]
        self.nets = []
        for st in ck["folds"]:
            n = Net(ck["rpc"], ck["nc"], ck["hid"], ck["depth"])
            n.load_state_dict(st)
            n.eval()
            self.nets.append(n)
        self.gen = torch.Generator().manual_seed(seed)
        self.year = None

    def __call__(self, x, day, pred):
        day = np.asarray(day)
        c = ctx(self.ls, x, pred, day)
        r = torch.zeros(len(x), self.ck["rpc"])
        fold = block_of(day, self.ck["nv"]) if self.year == C.VAL_YEAR else np.full(len(day), NB)
        for k in np.unique(fold):
            sel = torch.from_numpy(fold == k)
            r[sel] = sample(self.ck["kind"], self.nets[k], c[sel], torch.as_tensor(day[fold == k]), self.ck["rpc"],
                            self.ck["steps"], self.ck["eps"], self.gen)
        return self.rb.field(r * self.rb.sig)


class LibVal:
    """A true residual field of the validation year within +-window days of the season (not within BUF days of
    the valid day when forecasting the validation year itself)."""

    def __init__(self, tag, window, seed):
        self.r = np.load(FMS.res_path(tag, C.VAL_YEAR), mmap_mode="r")
        self.w, self.rng, self.year = window, np.random.default_rng(seed), None

    def __call__(self, x, day, pred=None):
        n, out = len(self.r), []
        if self.year == C.VAL_YEAR and self.w <= BUF:
            raise ValueError(f"--window {self.w} <= BUF {BUF}: no residual day of {C.VAL_YEAR} is eligible")
        for d in np.asarray(day):
            if self.year == C.VAL_YEAR and not eligible(int(d), n, self.w):
                raise ValueError(f"day {d} of {n}: no residual day within {self.w} days and > BUF {BUF} away")
            while True:
                k = int(np.clip(d + self.rng.integers(-self.w, self.w + 1), 1, n - 2))
                if self.year != C.VAL_YEAR or abs(k - d) > BUF:
                    break
            out.append(np.asarray(self.r[k], np.float32))
        return torch.from_numpy(np.stack(out))


def cmd_fore(a):
    """gnn_fms.cmd_fore with this file's samplers (they also read the deterministic prediction and the year)."""
    torch.set_num_threads(a.threads)
    S = gt.setup(a.years)
    m = D3.gnn_model(S, a.tag, core_ok=True)
    if a.alpha == 0:  # the deterministic rollout itself
        samp = None
    elif a.sampler == "libv":
        samp = LibVal(a.tag, a.window, a.seed)
    elif a.sampler == "xilib":  # transport by a fitted vector field of a training day (gnn_salt.py)
        import gnn_salt
        samp = gnn_salt.XiLib(S, a.tag, a.lmax, a.groups, a.xi_scale, a.window, a.seed, a.white, a.add)
    else:
        ck = torch.load(os.path.join(OUT, f"{a.sampler}.pt"), map_location="cpu", weights_only=False)
        if "width" in ck:  # a grid sampler (gnn_fmg.py)
            import gnn_fmg
            samp = gnn_fmg.GSampler(ck, a.seed)
        else:
            samp = Sampler(ck, S, a.seed)
    M, c = a.members, list(gt.contract.CHANNEL_NAMES).index("z500")
    assert not a.anti or M % 2 == 0, "--anti: an even number of members"
    w = np.cos(np.deg2rad(S.lat))
    w = torch.as_tensor(w / w.mean(), dtype=torch.float32).view(1, 1, -1, 1)
    zclim = torch.from_numpy(R.zscore(np.asarray(S.clim, np.float32), S.mean, S.std)[:, c])
    nc_ = len(zclim) - 1
    for y in a.years:
        z, t0 = S.z[y], time.time()
        if samp is not None:
            samp.year = y
        ics = np.arange(0, len(z) - L, a.ic_stride)
        if y == C.VAL_YEAR:
            ics = ics[ics >= 1]
        ics = ics[:a.limit] if a.limit else ics
        out = np.zeros((len(ics), L) + tuple(z[0].shape), np.float16)
        mem = None
        if a.save_members:  # every member (n, M, L, 67, H, W) for case weights (gnn_pf.py)
            mem = np.lib.format.open_memmap(os.path.join(OUT, f"{a.name}_{y}_mem.npy"), "w+", np.float16,
                                            (len(ics), M, L) + tuple(z[0].shape))
        acc = {k: torch.zeros(L, dtype=torch.float64) for k in ("mt", "mm", "tt", "m1t", "m1m1", "mem", "pair", "err", "spr")}
        bs = max(1, a.batch // M)
        with torch.no_grad():
            for i in range(0, len(ics), bs):
                j0 = ics[i:i + bs]
                j, b, st = np.repeat(j0, M), len(j0), dict(k=0)

                def hook(mod, inp, outp):
                    k = st["k"]
                    st["k"] += 1
                    pred = outp.detach().float().cpu()
                    if a.anti and hasattr(samp, "start"):  # +-xi, each member's own prediction carried
                        r = samp(inp[0], j + k, pred, anti=True)
                    elif a.anti:  # the pair's second member takes the opposite draw
                        r = samp(inp[0][::2], (j + k)[::2], pred[::2])
                        r = torch.stack([r, -r], 1).flatten(0, 1)
                    else:
                        r = samp(inp[0], j + k, pred)
                    o = outp.clone()
                    o[:, S65] = o[:, S65] + a.alpha * r.to(o.device, o.dtype)
                    return o

                tis = torch.stack([z[int(k) + 1:int(k) + 1 + L][:, TISR] for k in j])
                if hasattr(samp, "start"):
                    samp.start(j[::2] if a.anti else j)
                h = m.register_forward_hook(hook) if a.alpha > 0 else None
                f = m.rollout(z[j], days(j), L, tis, z[np.maximum(j - 1, 0)], hist_of(z, j, m.mem) if m.mem else None)
                if h is not None:
                    h.remove()
                f = f.view(b, M, L, *f.shape[2:]).cpu()
                out[i:i + b] = f.mean(1).numpy().astype(np.float16)
                if mem is not None:
                    mem[i:i + b] = f.numpy().astype(np.float16)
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
        if mem is not None:
            mem.flush()
            del mem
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
    p.add_argument("cmd", choices=["fit", "fore"])
    p.add_argument("--tag", default="gnpS")
    p.add_argument("--kind", default="fm", choices=["fm", "si"])
    p.add_argument("--name", default="fmoA")
    p.add_argument("--sampler", default="fmoA", help="libv, xilib, or a checkpoint of fit")
    p.add_argument("--eps", type=float, default=1.0, help="si: the bridge's noise")
    p.add_argument("--members", type=int, default=8)
    p.add_argument("--alpha", type=float, default=1.0, help="rho: the draw's scale")
    p.add_argument("--anti", action="store_true")
    p.add_argument("--window", type=int, default=30)
    p.add_argument("--lmax", type=int, default=10, help="xilib: the degree of the vector field's basis")
    p.add_argument("--groups", type=int, default=3, help="xilib: level groups with their own vector field")
    p.add_argument("--xi-scale", type=float, default=1.0, help="xilib: the size of the drawn vector field")
    p.add_argument("--white", action="store_true", help="xilib: an independent day's field at every lead")
    p.add_argument("--add", type=float, default=0.0, help="xilib: plus this times a true error field (lib)")
    p.add_argument("--k0", type=int, default=3)
    p.add_argument("--npc", type=int, default=96)
    p.add_argument("--rpc", type=int, default=256)
    p.add_argument("--iters", type=int, default=4000)
    p.add_argument("--ft-iters", type=int, default=600)
    p.add_argument("--ft-lr", type=float, default=2e-4)
    p.add_argument("--bs", type=int, default=256)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--wd", type=float, default=1e-2)
    p.add_argument("--hid", type=int, default=512)
    p.add_argument("--depth", type=int, default=3)
    p.add_argument("--steps", type=int, default=16)
    p.add_argument("--val-every", type=int, default=100)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--years", type=int, nargs="+", default=[C.VAL_YEAR, C.TEST_YEAR])
    p.add_argument("--ic-stride", type=int, default=3)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--save-members", action="store_true", help="also store every member: OUT/<name>_<year>_mem.npy")
    p.add_argument("--threads", type=int, default=4)
    a = p.parse_args()
    {"fit": cmd_fit, "fore": cmd_fore}[a.cmd](a)


if __name__ == "__main__":
    main()
