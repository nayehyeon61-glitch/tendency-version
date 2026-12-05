"""gnph + : gnp with the tendency core trained along, on a loss weighted by the information the model still holds
per lead and scale (gnn_hot.py of the 5.625 deg experiments, 2026-12-05, step 3 of the owner's "effective physical
resolution" design; the best model there together with the scale blend of gnn_msf.py).

gnph: gnp (everything from gnp.pt) with the core's learned parts trained too (its tendency network, positivity map,
memory: KAI's --core-train; the physical terms G(x) and the Heun solver have no parameters and stay), rollouts 2 3 5,
1000 its. The loss is the relative L2 of the zonal Fourier coefficients (with weight 1 it IS LpLoss, Parseval),
weighted per lead and wavenumber by the information gnp holds there, -1/2 log(1 - rho^2), rho = the correlation of
gnp's anomaly with the truth's per wavenumber group on the validation year, averaged over the 65 channels
(gnn_msf.py on gnp: score_msf_gnp.json, eff_res). The gradient goes to the scales the model can still predict.
gnpc: the same training with the core frozen (the control: what the loss and the longer rollouts give alone).
The checkpoint carries core_state; building the arm loads it into the shared core, and every other arm gets the
core of GNN_CORE back (so one score can hold gnp and gnph).

At 5.625 deg, against the GNN (1/3/5/7/10 days): gnp +8.6/+11.5/+10.8/+9.7/+8.5 %, gnph +8.2/+12.7/+13.1/+12.8/+12.2 %,
gnph + scale blend +9.6/+14.5/+16.7/+19.2/+22.7 %.

    python gnn_hot.py check                         (one batch: the loss, the start = gnp, gradients, sec, GPU)
    python gnn_hot.py train --tag gnph --hot        (gnph.pt)     |   --tag gnpc   (the control)
    python gnn_hot.py score --name score_best --tags gnp gnph --pairs gnph:gnp gnph:gnif gnph:gnn
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gnn_prj as gp  # noqa: E402  (every arm, gnp)

gc, ge, gt = gp.gc, gp.ge, gp.gt
from gnn_tend import OUT, TISR, LpLoss  # noqa: E402

HOT = ("gnph", "gnpc")
L = 10
_mk = gt.make_model
_orig = {}


def make_model(S, arm, g0=0.0, seed=0):
    """gnph / gnpc: gnp's structure, the core of the arm's checkpoint (core_state) when there is one; every other
    arm: the core of GNN_CORE as it was loaded (the core is one shared object)."""
    m = _mk(S, "gnp" if arm in HOT else arm, g0=g0, seed=seed)
    if not m.uses_core:
        return m
    core = m._core[0].core
    if "s" not in _orig:
        _orig["s"] = {k: v.detach().clone() for k, v in core.state_dict().items()}
    st = None
    p = os.path.join(OUT, f"{arm}.pt")
    if arm in HOT and os.path.exists(p):
        st = torch.load(p, map_location="cpu", weights_only=False).get("core_state")
    core.load_state_dict(st if st is not None else _orig["s"])
    return m


gc.make_model = gt.make_model = make_model


def weights(nlon, src="score_msf_gnp.json"):
    """(L, nk), nk = nlon // 2 + 1: per lead and zonal wavenumber the information gnp holds there (nats, from its
    group's rho ON THE VALIDATION YEAR, gnn_msf's eff_res_val) times Parseval's count of the rfft coefficient; and
    that count alone (the weight that makes the loss LpLoss). The 5.625 deg experiment read the test year's table
    (eff_res); here no statistic of the test year reaches the training."""
    nk = nlon // 2 + 1
    js = json.load(open(os.path.join(OUT, src)))
    if "eff_res_val" not in js:
        raise SystemExit(f"{src} has no eff_res_val (the validation year's table): rerun gnn_msf.py --tag gnp")
    eff = js["eff_res_val"]
    r = torch.as_tensor(eff["mean65"]["model_rho"], dtype=torch.float32).clamp(0, 0.999)
    nats = -0.5 * torch.log1p(-r ** 2)  # (L, G)
    W = torch.zeros(r.shape[0], nk)
    for gi, (k0, k1) in enumerate(eff["groups_k"]):
        W[:, k0:k1 + 1] = nats[:, gi:gi + 1]
    mk = torch.full((nk,), 2.0)
    mk[0] = 1.0
    if nlon % 2 == 0:  # an even number of longitudes: the Nyquist coefficient counts once
        mk[-1] = 1.0
    return (W * mk).to(gt.DEV), mk.to(gt.DEV)


def wloss(y, t, wk):
    """mean over the batch of ||W^1/2 F(y - t)|| / ||W^1/2 F(t)|| (F: the rfft along the longitudes)."""
    E, T = torch.fft.rfft(y - t, dim=-1), torch.fft.rfft(t, dim=-1)
    num = (E.real ** 2 + E.imag ** 2) * wk
    den = (T.real ** 2 + T.imag ** 2) * wk
    return (num.sum((1, 2, 3)) / den.sum((1, 2, 3))).sqrt().mean()


def groups(m, hot, a):
    """gnp's groups of the 5.625 deg gnph (the flow with the calibration's rate) and the core's parameters."""
    named = list(m.named_parameters())
    gate = [q for k, q in named if k in ge.EGATE]
    cal = [q for k, q in named if k in ge.ECAL]
    new = [q for k, q in named if gt.part_of(k) in ge.ENEW]
    rest = [q for k, q in named if k not in ge.EGATE + ge.ECAL and gt.part_of(k) not in ge.ENEW]
    assert len(gate) + len(cal) + len(new) + len(rest) == len(named)
    pg = [dict(params=rest), dict(params=new, lr=a.new_lr), dict(params=gate, lr=a.gate_lr, weight_decay=0.0),
          dict(params=cal, lr=a.cal_lr, weight_decay=0.0)]
    if hot:
        pg.append(dict(params=hot, lr=a.hot_lr, weight_decay=1e-3))
    return pg


class Deferred:
    """With the batch in chunks (--mem-kb): the online steps inside a training rollout (the EM output's moments,
    gnn_cmb; the projection write's moments, gnn_prj) are collected per chunk and applied ONCE after the whole batch,
    with the chunk-size-weighted mean of the chunks' statistics. Every chunk then forecasts with the same gains and
    write, the counters advance once per step, and the step is the full batch's (up to float sums)."""

    def __init__(self, m):
        self.g, self.w, self.em, self.pw = m.g, 1.0, [], []

    def __enter__(self):
        self.real_pw = gp.pw_update
        self.g.em_update = lambda S1, S2, rho=None: self.em.append((self.w, S1, S2)) or 0.0
        gp.pw_update = lambda g, XX, XE, E2: self.pw.append((self.w, XX, XE, E2)) or 0.0
        return self

    def __exit__(self, kind, *_):
        del self.g.em_update  # the class's method again
        gp.pw_update = self.real_pw
        if kind is None:
            mean = lambda xs, i: sum(t[0] * t[i] for t in xs)  # noqa: E731  (the weights sum to 1)
            if self.em:
                self.g.em_update(mean(self.em, 1), mean(self.em, 2))
            if self.pw:
                gp.pw_update(self.g, mean(self.pw, 1), mean(self.pw, 2), mean(self.pw, 3))
        return False


def step_terms(m, a, x, tg, pv, hist, doy, K, WK, lp, scale):
    """One rollout call: the loss (the information-weighted one, or LpLoss with --plain), the likelihood, the KL;
    backward of scale x total (a chunk of the batch: scale = its share)."""
    m.trk = []
    y = m.rollout(x, doy, K, tg[:, :, TISR], pv, hist, tg=tg)
    m.trk = None
    if a.plain:
        loss = sum(lp(y[:, k], tg[:, k]) for k in range(K)) / K
    else:
        loss = sum(wloss(y[:, k], tg[:, k], WK[k]) for k in range(K)) / K
    nll = sum(m.nll) / K
    total = loss + a.nll * nll
    kl = sum(m.kl) / K if m.kl else None
    if kl is not None:
        total = total + a.beta * kl
    (scale * total).backward()
    with torch.no_grad():
        pl = float(sum(lp(y[:, k], tg[:, k]) for k in range(K)) / K)
    return float(loss.detach()), pl, float(nll.detach())


def train(a):
    """From gnp.pt; the truth goes to rollout (the EM step, the write's moments, the likelihood). --mem-kb > 0:
    the batch is split into chunks with K x chunk <= mem-kb, the gradients accumulate and the online steps wait for
    the whole batch (Deferred): the same step as the full batch."""
    assert a.tag in HOT
    torch.set_num_threads(a.threads)
    rng = np.random.default_rng(a.seed)
    S = gt.setup(gt.C.TRAIN_YEARS + [gt.C.VAL_YEAR])
    trz = {y: S.z[y] for y in gt.C.TRAIN_YEARS}
    vaz = S.z[gt.C.VAL_YEAR]
    m = make_model(S, a.tag)
    ck0 = torch.load(os.path.join(OUT, f"{a.init}.pt"), map_location="cpu", weights_only=False)
    m.load_state_dict(ck0["state"], strict=True)
    core = m._core[0].core
    hot = list(core.parameters()) if a.hot else []
    for q in core.parameters():
        q.requires_grad_(bool(a.hot))
    m.core_grad = True
    m.trk = None
    opt = torch.optim.AdamW(groups(m, hot, a), lr=a.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.iters)
    lp = LpLoss(d=2, p=2, size_average=True, reduction=True)
    WK, _ = weights(len(S.lon), a.weights)
    years, Wm, cur = sorted(trz), max(8, m.mem), a.rollout
    part, it0, log, t0 = os.path.join(OUT, f"{a.tag}.part"), 0, [], time.time()
    if os.path.exists(part):
        ck = torch.load(part, map_location="cpu", weights_only=False)
        m.load_state_dict(ck["state"])
        if ck.get("core_state") is not None:
            core.load_state_dict(ck["core_state"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        rng.bit_generator.state = ck["rng"]
        torch.set_rng_state(ck["torch_rng"])
        log, it0, t0 = ck["log"], ck["it"], time.time() - ck["sec"]
        print(json.dumps(dict(resumed_at=it0)), flush=True)
    else:
        v0, vt0 = gc.val_track(m, vaz, lp)
        print(json.dumps(dict(tag=a.tag, arch=gt.C.ARCH_NAME, core=gt.CORE, hot=bool(a.hot),
                              hot_params=sum(q.numel() for q in hot), rollout=cur, plain=a.plain, val0=v0,
                              val_trk0=vt0, wk_day1=WK[0, ::8].tolist(), wk_day5=WK[min(4, len(WK) - 1), ::8].tolist())),
              flush=True)
    m.train()
    for it in range(it0 + 1, a.iters + 1):
        K = cur[min(len(cur) - 1, (it - 1) * len(cur) // a.iters)]
        x, tg, pv, hist, doy = gt.draw(rng, trz, years, a.batch, K, Wm)
        hist = hist[:, Wm - m.mem:]
        nch = max(1, -(-K * a.batch // a.mem_kb)) if a.mem_kb > 0 else 1
        opt.zero_grad()
        loss = pl = nll = 0.0
        if nch == 1:
            loss, pl, nll = step_terms(m, a, x, tg, pv, hist, doy, K, WK, lp, 1.0)
        else:
            with Deferred(m) as dfr:
                for ch in np.array_split(np.arange(a.batch), nch):
                    dfr.w = w = len(ch) / a.batch
                    lo, p_, n_ = step_terms(m, a, x[ch], tg[ch], pv[ch], hist[ch], doy[ch], K, WK, lp, w)
                    loss, pl, nll = loss + w * lo, pl + w * p_, nll + w * n_
        torch.nn.utils.clip_grad_norm_(list(m.parameters()) + hot, 1.0)
        opt.step()
        sched.step()
        if it % a.log_every == 0 or it == a.iters:
            v, vt = gc.val_track(m, vaz, lp)
            log.append(dict(it=it, K=K, loss=round(loss, 5), plain=round(pl, 5), val=v, val_trk=round(vt, 5),
                            nll=round(nll, 4), sec=round(time.time() - t0), gpu_gb=gt.gpu_gb()))
            if hot:
                log[-1]["core_norm"] = round(float(sum(q.detach().pow(2).sum() for q in hot) ** 0.5), 3)
            print(json.dumps(log[-1]), flush=True)
            if it < a.iters:
                torch.save(dict(state=m.state_dict(), core_state=core.state_dict() if hot else None,
                                opt=opt.state_dict(), sched=sched.state_dict(), it=it, log=log,
                                rng=rng.bit_generator.state, torch_rng=torch.get_rng_state(), sec=time.time() - t0),
                           part + ".tmp")
                os.replace(part + ".tmp", part)
    torch.save(dict(state=m.state_dict(), core_state=core.state_dict() if hot else None, arm=a.tag,
                    arch=gt.C.ARCH_NAME, core=gt.CORE, train_years=gt.C.TRAIN_YEARS, log=log, args=vars(a),
                    params=sum(q.numel() for q in m.parameters()) + sum(q.numel() for q in hot),
                    train_seconds=time.time() - t0), os.path.join(OUT, f"{a.tag}.pt"))
    if os.path.exists(part):
        os.remove(part)
    print(json.dumps(dict(done=a.tag, sec=round(time.time() - t0))), flush=True)


def check(a):
    """One batch before the long training: the weighted loss with weight 1 is LpLoss; gnph built before its
    checkpoint exists, with gnp's state, is gnp exactly; one training call at the longest rollout: finite, the
    gradient reaches the core's parameters and the body; seconds and GPU memory of the call."""
    torch.set_num_threads(a.threads)
    S = gt.setup([gt.C.VAL_YEAR])
    z = S.z[gt.C.VAL_YEAR]
    lp = LpLoss(d=2, p=2, size_average=True, reduction=True)
    K = max(a.rollout)
    j = np.linspace(16, len(z) - K - 2, a.batch).astype(int)
    x, pv, doy = z[j], z[j - 1], gt.days(j)
    tg = torch.stack([z[int(d) + 1:int(d) + K + 1] for d in j])
    WK, MK = weights(len(S.lon), a.weights)
    r = dict(arch=gt.C.ARCH_NAME, core=gt.CORE, grid=[len(S.lat), len(S.lon)], batch=a.batch, K=K,
             wk_day1=[round(float(v), 3) for v in WK[0, :: max(1, WK.shape[1] // 8)]],
             wk_day5=[round(float(v), 3) for v in WK[min(4, len(WK) - 1), :: max(1, WK.shape[1] // 8)]])
    st = torch.load(os.path.join(OUT, f"{a.init}.pt"), map_location="cpu", weights_only=False)["state"]
    ref = make_model(S, "gnp")
    ref.load_state_dict(st)
    ref.eval()
    hist = gt.hist_of(z, j, ref.mem)
    with torch.no_grad():
        y_ref = ref.rollout(x, doy, 2, tg[:, :2, TISR], pv, hist)
        r["wloss1_vs_lp"] = float(wloss(y_ref[:, 0], tg[:, 0], MK) - lp(y_ref[:, 0], tg[:, 0]))
        r["wloss_info"] = float(wloss(y_ref[:, 0], tg[:, 0], WK[0]))
    del ref
    m = make_model(S, "gnph")
    m.load_state_dict(st)
    m.eval()
    with torch.no_grad():
        r["start_vs_gnp_max"] = float((m.rollout(x, doy, 2, tg[:, :2, TISR], pv, hist) - y_ref).abs().max())
    core = m._core[0].core
    hot = list(core.parameters())
    for q in hot:
        q.requires_grad_(True)
    m.core_grad = True
    m.train()
    t0 = time.time()
    m.trk = []
    y = m.rollout(x, doy, K, tg[:, :, TISR], pv, hist, tg=tg)
    m.trk = None
    loss = sum(wloss(y[:, k], tg[:, k], WK[k]) for k in range(K)) / K
    body = [q for k, q in m.named_parameters() if gt.part_of(k) not in ge.ENEW and k not in ge.EGATE + ge.ECAL]
    for n_, ps in (("core", hot), ("body", body)):
        gs = torch.autograd.grad(loss, ps, retain_graph=True, allow_unused=True)
        r[f"grad_{n_}"] = float(sum((g_ ** 2).sum() for g_ in gs if g_ is not None) ** 0.5)
    r.update(hot_params=sum(q.numel() for q in hot), loss=round(float(loss), 5), finite=bool(torch.isfinite(loss)),
             sec_call=round(time.time() - t0, 1), gpu_gb=gt.gpu_gb())
    print(json.dumps(r), flush=True)
    with open(os.path.join(OUT, "check_gnph.json"), "w") as f:
        json.dump(r, f, indent=1)


def merged_refs(files, skip):
    """The KAI folder's references (gnn_tend.base_refs) and the arms of earlier raw scores in GNN_OUT (e.g. gnn,
    gnn_ro, gnif of score_gnif_raw.npz) in one file, so the score of new arms holds every row without rescoring."""
    base = _base_refs()
    out, have = {}, set(skip)
    for q in ([base] if base else []) + [f if os.path.isabs(f) else os.path.join(OUT, f) for f in files]:
        if not os.path.exists(q):
            print("reference missing:", q, flush=True)
            continue
        z = np.load(q)
        arms = sorted({x.split("__", 1)[0] for x in z.files} - have)
        for x in z.files:
            if x.split("__", 1)[0] in arms:
                out[x] = z[x]
        have |= set(arms)
    p = os.path.join(OUT, "refs_merged_raw.npz")
    np.savez_compressed(p, **out)
    print("references merged:", sorted({x.split("__", 1)[0] for x in out}), flush=True)
    return p


_base_refs = gt.base_refs


def main():
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["check", "train", "score"])
    p.add_argument("--merge", nargs="*", default=[])  # score: raw scores in GNN_OUT whose arms join as references
    p.add_argument("--tag", default="gnph")
    p.add_argument("--hot", action="store_true")
    p.add_argument("--plain", action="store_true")  # LpLoss instead of the information-weighted loss
    p.add_argument("--init", default="gnp")
    p.add_argument("--weights", default="score_msf_gnp.json")  # gnn_msf.py on gnp: the information per scale
    p.add_argument("--iters", type=int, default=1000)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--new-lr", type=float, default=1e-3)
    p.add_argument("--gate-lr", type=float, default=1e-3)
    p.add_argument("--cal-lr", type=float, default=1e-2)
    p.add_argument("--hot-lr", type=float, default=3e-4)  # KAI's hot core: 3e-4 beat 3e-5 at 5.625 deg
    p.add_argument("--nll", type=float, default=0.05)
    p.add_argument("--beta", type=float, default=0.01)
    p.add_argument("--rollout", type=int, nargs="+", default=[2, 3, 5])
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--mem-kb", type=int, default=0)  # > 0: K x chunk <= this (gradient accumulation)
    p.add_argument("--log-every", type=int, default=50)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--threads", type=int, default=4)
    gt.score_args(p)
    a = p.parse_args()
    if a.cmd == "score" and a.merge and a.refs:
        path = merged_refs(a.merge, a.tags)
        gt.base_refs = lambda: path
    {"check": check, "train": train, "score": gt.score}[a.cmd](a)


if __name__ == "__main__":
    main()
