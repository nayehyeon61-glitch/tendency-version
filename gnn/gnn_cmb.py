"""The arms with the tendency core on two tracks and the EM output: gnf, gnvf, gnif (gnn_cmb.py).

Owner, 2026-11-28 01:02 KST: "not only the inverse direction: mix gnv, gni, the Schroedinger bridge and the others".
What each part gave at 5.625 deg (2017, against the GNN base):

    gnv   reading: the physics gives the prior of the latent variable
    gni   the inverse map: the write goes back to the physics through W^-1
    gnf   judging: the full covariance between the channels of the two forecasts + EM (+1.5 % at day 1)
    track loss: the write is asked to be a correct physical correction

    gnf   = gnx's stations (free-form reads and writes) + the EMFlow output (gnn_emf.py)
    gnvf  = gnv's stations (belief, latent variable with the physics' prior, precision-weighted writes) + that output
    gnif  = gni's stations (z = W r, write through W^-1) + that output       <- the owner's choice of 11-28
    --trk w  the track loss on any of them: total = Lp(mix) + w Lp(track) + 0.05 NLL + 0.01 KL

The "+" version (owner 2026-11-29): the same arm at KAI's own resolution (1.5 deg daily means, gnn_cfg GNN_ARCH=1p5:
the GNN of configs/architecture/gnn/1p5_h192) on the 32 training years 1980-2011, with the frozen tendency core of
that run that has the physical terms (GNN_CORE, core_plus_u64 of runs/kaiplus_1p5_daily_32y), on a GPU.

The belief of the em stations keeps a meaning without gnem's gate: its variance v (after the writes) is the variance
of the physical track itself, fitted by the Gaussian likelihood of the track's own error. The fusion with the GNN's
forecast is the EM Gaussian's (the conditional mean).

    python gnn_cmb.py check --arm gnif                        (one batch: the start, the gradients, sec / GPU memory)
    python gnn_cmb.py train --tag gnif --arm gnif             (--trk 0)
    python gnn_cmb.py score --name score_gnif --tags gnn gnn_ro gnif --pairs gnif:gnn gnif:gnn_ro

Starts: gnn.pt (gnn_tend.py train), g0.json (gnn_tend.py fitg0), gnf0.pt (gnn_emf.py init; EMF_LAM at that time
and at training time, default 0.01).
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
import gnn_emf as gf  # noqa: E402  (registers gnf)
from gnn_tend import OUT, S65, TISR, LpLoss, days, hist_of  # noqa: E402

ge, gt = gf.ge, gf.gt
ge.EARMS["gnvf"] = dict(em=True, lat=True, flow=True)
ge.EARMS["gnif"] = dict(em=True, lat=True, inv=True, flow=True)
CARMS = ("gnvf", "gnif")
FLOW = ("g.fl_ld", "g.fl_eps")  # the flow: its own (small) rate
CAL = ("g.kappa", "g.loggam")  # the belief's scale and growth: calibration only, as the em arms


class GNNC(gf.FlowOut, ge.GNNE):
    """GNNE's stations with any of its forms (em, lat, inv) and the EMFlow output."""

    def __init__(self, *args, em=True, lat=True, inv=False, **kw):
        ge.GNNE.__init__(self, *args, em=em, lat=lat, inv=inv, **kw)
        self.init_flow()
        self.extra_ablations = tuple(self.extra_ablations) + ("diagK",)


class ModelC(gf.ModelF):
    def rollout(self, x0, doy0, steps, tisr, prev, hist=None, tg=None):
        """As ModelF.rollout, with the stations' KL (gnv, gni) in self.kl and, with tg, the Gaussian likelihood of
        the track's own error under the belief's variance (v after the writes + the input's, scaled by
        exp(-kappa); as gnem's, for the track instead of the mix) added to the day's nll."""
        g = self.g
        if self.mem:
            with torch.no_grad():
                self._core[0].start(hist, doy0, x0)
        p, x, out, nll, S, kl, vs, te, vin = prev, x0, [], [], [], [], [], [], None
        for k in range(steps):
            y = self(x, p, doy0 + k, tisr[:, k])
            tr = self.last
            if tr.kl:
                kl.append(sum(tr.kl) / len(tr.kl))
            var = self.nodes(tr.v).clamp_min(1e-8)  # (B, N, 65), units of s^2
            if vin is not None:
                var = var + vin
            V = (var * (-g.kappa).exp()).clamp_min(1e-5)
            vin = g.loggam.exp() * var
            if self.keep_var:
                vs.append(V.detach())
            if tg is not None:
                d = self.nodes(((tg[:, k] - x) / self.s)[:, S65])
                z, n = self.joint(d, *tr.ab)
                e2 = ((tr.ab[0] - d) ** 2).detach()  # (the track - the truth)^2, units of s^2
                te.append(e2.mean((0, 1)))
                nll.append(n + 0.5 * (e2 / V + V.log()).mean())
                S.append(g.moments(z))
            p, x = x, y
            out.append(y)
        if S and self.training:
            rho = g.em_update(sum(v[0] for v in S) / len(S), sum(v[1] for v in S) / len(S))
            if int(g.em_t) % 50 == 0:
                print(json.dumps(dict(em_t=int(g.em_t), rho=round(rho, 4), **g.kstats())), flush=True)
        self.nll, self.kl, self.te2 = nll, kl, te
        self.vars = vs if self.keep_var else None
        return torch.stack(out, 1)


def make_model(S, arm, g0=0.0, seed=0):
    """Every arm of the repository: gnn / gnn_ro / gng (gnn_tend), gnf (gnn_emf), gnvf / gnif."""
    if arm not in CARMS:
        return gf.make_model_f(S, arm, g0=g0, seed=seed)
    e = ge.EARMS[arm]
    gnn, _ = gt.new_gnn(GNNC, S, seed, core_at=None, sgate=False, g0=0.0, em=True, lat=e["lat"],
                        inv=e.get("inv", False), shapes=gt.graph_of(S)[2])
    gnn.set_g0(g0 if np.ndim(g0) else float(g0))
    return ModelC(gnn, gt.core_of(S), S.inc, S.lat, S.lon, len(S.lat), len(S.lon)).to(gt.DEV)


gt.make_model = make_model  # gnn_tend.score builds the models through this name


def start(m, init, flow_init):
    """The arm's start: the trained gnn (the new parts at their zero start) and the flow's start gnf0 (the scale
    of the features, the moments and the first gain from the gnn's own forecast and the core's own day)."""
    ge.load_into(m, init)
    st = torch.load(os.path.join(OUT, f"{flow_init}.pt"), map_location="cpu", weights_only=False)["state"]
    with torch.no_grad():
        for k in gf.FBUF:
            getattr(m.g, k).copy_(st["g." + k])


def calibrate(m, vaz):
    """The belief's scale at the start: the track's predicted variance = its error variance on day 1, per channel."""
    j = gt.val_idx(len(vaz))[:16]
    m.eval()
    m.keep_var = True
    num, den = 0.0, 0.0
    with torch.no_grad():
        for i in range(0, len(j), 4):
            q = j[i:i + 4]
            m.rollout(vaz[q], days(q), 1, vaz[q + 1][:, None, TISR], vaz[q - 1], hist_of(vaz, q, m.mem),
                      tg=vaz[q + 1][:, None])
            num, den = num + m.vars[0].mean((0, 1)) * len(q), den + m.te2[0] * len(q)
        m.g.kappa.add_((num / den).log())
    m.keep_var = False


def val_track(m, z, lp, bs=8):
    """gnn_tend.val_loss with the track's own state: (the mix's loss, the track's loss) on day 1 of the 64 days."""
    m.eval()
    idx, tot, tt = gt.val_idx(len(z)), 0.0, 0.0
    with torch.no_grad():
        for i in range(0, len(idx), bs):
            j = idx[i:i + bs]
            tgt = z[j + 1]
            m.trk = []
            y = m.rollout(z[j], days(j), 1, tgt[:, None, TISR], z[j - 1], hist_of(z, j, m.mem))[:, 0]
            tot += float(lp(y, tgt)) * len(j)
            tt += float(lp(m.trk[0], tgt)) * len(j)
    m.trk = None
    m.train()
    return tot / len(idx), tt / len(idx)


def groups(m, a):
    named = list(m.named_parameters())
    flow = [q for k, q in named if k in FLOW]
    gate = [q for k, q in named if k in ge.EGATE]
    cal = [q for k, q in named if k in CAL]
    new = [q for k, q in named if gt.part_of(k) in ge.ENEW]
    rest = [q for k, q in named if k not in ge.EGATE + ge.ECAL and gt.part_of(k) not in ge.ENEW]
    assert len(flow) + len(gate) + len(cal) + len(new) + len(rest) == len(named)
    opt = torch.optim.AdamW([dict(params=rest), dict(params=new, lr=a.new_lr),
                             dict(params=gate, lr=a.gate_lr, weight_decay=0.0),
                             dict(params=cal, lr=a.cal_lr, weight_decay=0.0),
                             dict(params=flow, lr=a.flow_lr, weight_decay=0.0)], lr=a.lr)
    return opt, sum(q.numel() for q in new + gate + cal + flow)


def terms(m, lp, x, tg, pv, hist, doy, K):
    """One training call: the forecast loss of the mix, of the track's own state, the likelihood, the KL."""
    m.trk = []
    y = m.rollout(x, doy, K, tg[:, :, TISR], pv, hist, tg=tg)
    loss = sum(lp(y[:, k], tg[:, k]) for k in range(K)) / K
    ltrk = sum(lp(m.trk[k], tg[:, k]) for k in range(K)) / K
    m.trk = None
    return loss, ltrk, sum(m.nll) / K, sum(m.kl) / K if m.kl else None


def train(a):
    """The truth always goes to rollout (the EM step and the likelihood need it), the flow has its own rate, the
    track term is optional."""
    torch.set_num_threads(a.threads)
    os.makedirs(OUT, exist_ok=True)
    rng = np.random.default_rng(a.seed)
    lat = ge.EARMS[a.arm]["lat"]
    S = gt.setup(C.TRAIN_YEARS + [C.VAL_YEAR])
    trz = {y: S.z[y] for y in C.TRAIN_YEARS}
    vaz = S.z[C.VAL_YEAR]
    m = make_model(S, a.arm, g0=gt.g0_of(a.g0), seed=a.seed)
    start(m, a.init, a.flow_init)
    em = bool(getattr(m.g, "em", False))  # a belief at the stations (gnf: none)
    cur = a.rollout
    m.core_grad = True
    opt, n_new = groups(m, a)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.iters)
    lp = LpLoss(d=2, p=2, size_average=True, reduction=True)
    years = sorted(trz)
    Wm = max(8, m.mem)
    part, it0, log, t0 = os.path.join(OUT, f"{a.tag}.part"), 0, [], time.time()
    if os.path.exists(part):
        log, it0, t0 = gt.load_part(part, m, opt, sched, rng)
    else:
        if em:
            calibrate(m, vaz)
        v0, vt0 = val_track(m, vaz, lp)
        print(json.dumps(dict(tag=a.tag, arm=a.arm, arch=C.ARCH_NAME, core=gt.CORE, trk=a.trk, nll=a.nll,
                              years=[years[0], years[-1], len(years)], beta=a.beta if lat else None, lam=m.g.lam,
                              params=sum(q.numel() for q in m.parameters()), new=n_new, val0=v0, val_trk0=vt0)),
              flush=True)
    m.train()
    for it in range(it0 + 1, a.iters + 1):
        K = cur[min(len(cur) - 1, (it - 1) * len(cur) // a.iters)]
        x, tg, pv, hist, doy = gt.draw(rng, trz, years, a.batch, K, Wm)
        loss, ltrk, nll, kl = terms(m, lp, x, tg, pv, hist[:, Wm - m.mem:], doy, K)
        total = loss + a.nll * nll
        if lat:
            total = total + a.beta * kl
        if a.trk > 0:
            total = total + a.trk * ltrk
        opt.zero_grad()
        total.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
        sched.step()
        if it % a.log_every == 0 or it == a.iters:
            v, vt = val_track(m, vaz, lp)
            ks = m.g.kstats()
            log.append(dict(it=it, K=K, loss=float(loss.detach()), trk=round(float(ltrk.detach()), 4), val=v,
                            val_trk=round(vt, 5), sec=time.time() - t0, gpu_gb=gt.gpu_gb(),
                            nll=round(float(nll.detach()), 4), Ka=ks["Ka_diag"], Kb=ks["Kb_diag"],
                            Ka_off=ks["Ka_off"], Kb_off=ks["Kb_off"]))
            if em:
                log[-1].update(q=round(float(m.g.logq.detach().exp().mean()), 4),
                               gam=round(float(m.g.loggam.detach().exp().mean()), 4))
            if lat:
                log[-1]["kl"] = round(float(kl.detach()), 4)
            print(json.dumps(log[-1]), flush=True)
            if it < a.iters:
                gt.save_part(part, m, opt, sched, it, log, rng, t0)
    gt.save_final(m, a, log, t0)


def check(a):
    """One batch before a long training: the arm's start is gnf0's forecast (the trained gnn and the core's day
    through the first gain); one training call at rollout K (finite terms and gradients, the EM step); the scoring
    path (strict load, the ablations change the forecast); seconds and GPU memory of the call."""
    torch.set_num_threads(a.threads)
    S = gt.setup([C.VAL_YEAR])
    z = S.z[C.VAL_YEAR]
    lp = LpLoss(d=2, p=2, size_average=True, reduction=True)
    K = max(a.rollout)
    n = len(z)
    j = np.linspace(16, n - K - 2, a.batch).astype(int)
    x, pv, doy = z[j], z[j - 1], days(j)
    tg = torch.stack([z[int(d) + 1:int(d) + K + 1] for d in j])
    ref = make_model(S, "gnf")
    ge.load_into(ref, a.flow_init)
    ref.eval()
    hist = hist_of(z, j, ref.mem)
    with torch.no_grad():
        y_ref = ref.rollout(x, doy, 2, tg[:, :, TISR], pv, hist)
    del ref
    m = make_model(S, a.arm, g0=gt.g0_of(a.g0), seed=0)
    start(m, a.init, a.flow_init)
    m.eval()
    r = dict(arm=a.arm, arch=C.ARCH_NAME, core=gt.CORE, grid=[len(S.lat), len(S.lon)], batch=a.batch, K=K,
             params=sum(q.numel() for q in m.parameters()))
    with torch.no_grad():
        r["start_vs_gnf0_max"] = float((m.rollout(x, doy, 2, tg[:, :, TISR], pv, hist) - y_ref).abs().max())
    if getattr(m.g, "em", False):
        calibrate(m, z)
        r["kappa_mean"] = round(float(m.g.kappa.mean()), 3)
    m.core_grad = True
    m.train()
    opt, _ = groups(m, a)
    t0, t_em = time.time(), float(m.g.em_t)
    loss, ltrk, nll, kl = terms(m, lp, x, tg, pv, hist, doy, K)
    total = loss + a.nll * nll + (a.beta * kl if kl is not None else 0) + a.trk * ltrk
    opt.zero_grad()
    total.backward()
    gn = float(torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0))
    opt.step()
    r.update(loss=round(float(loss), 4), trk=round(float(ltrk), 4), nll=round(float(nll), 4),
             kl=None if kl is None else round(float(kl), 5), em_steps=float(m.g.em_t) - t_em, grad_norm=gn,
             finite=bool(np.isfinite(gn)) and all(bool(torch.isfinite(q).all()) for q in m.parameters()),
             sec_iter=round(time.time() - t0, 1), gpu_gb=gt.gpu_gb())
    mm = make_model(S, a.arm)  # the scoring path
    mm.load_state_dict(m.state_dict(), strict=True)
    mm.eval()
    with torch.no_grad():
        for q in mm.parameters():  # the zero-started parts: something to ablate
            if q.ndim == 2 and float(q.abs().max()) == 0:
                q.normal_(0, 0.02)
        y0 = mm.rollout(x, doy, 2, tg[:, :, TISR], pv, hist)
        r["finite_fwd"] = bool(torch.isfinite(y0).all())
        for ab in ("ablate",) + tuple(mm.g.extra_ablations):
            setattr(mm.g, ab, True)
            r[f"diff_{ab}"] = float((mm.rollout(x, doy, 2, tg[:, :, TISR], pv, hist) - y0).abs().max())
            setattr(mm.g, ab, False)
    print(json.dumps(r), flush=True)
    with open(os.path.join(OUT, f"check_{a.arm}.json"), "w") as f:
        json.dump(r, f, indent=1)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["train", "score", "check"])
    p.add_argument("--tag")
    p.add_argument("--arm", choices=list(CARMS) + ["gnf"], default="gnif")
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
    gt.score_args(p)
    a = p.parse_args()
    {"train": train, "check": check, "score": gt.score}[a.cmd](a)


if __name__ == "__main__":
    main()
