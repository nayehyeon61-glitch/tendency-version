"""The daily stochastic step in the D3 island chain (core days 1..5 -> Kalman with gnn_ro at day 5 -> the trained
second-stage core days 6..10), the members' mean as a blend ingredient (2026-12-08, the owner's thread on flow
matching: after gnpS + daily error fields gave 713 -> 709 in the blend).

Why the chain too: its day-10 error correlates least with gnpS's (0.79 against 0.94 for gnn_ro), and it is the
strongest single ingredient (731). The members split by the one-day error of EACH stage's own model:

    r1[d] = truth(d+1) - core(truth(d))      the first-stage core (GNN_CORE), its memory warmed on the truth
    r2[d] = truth(d+1) - s2(truth(d))        the second stage (--stage2)
    member  days 1..D:  x <- core(x) + alpha r1      (a true error field of a validation-year day of the season,
            day D:      x_a = x_f + K (y - x_f)       not within 12 days of the valid day on the validation year)
            days D+1..: x <- s2(x) + alpha r2
    the Kalman update keeps (1 - K) of the first stage's spread; the measurement y (gnn_ro day D) is the same for
    every member.

    python gnn_fmd.py resid --years 2016                        # GNN_OUT/fmd_res_<model>_<year>.npy
    python gnn_fmd.py fore  --members 8 --name d3N              # GNN_OUT/d3N_<year>.npy (gnn_d3.py fore's format)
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
import gnn_tend as gt  # noqa: E402
import gnn_d3 as D3  # noqa: E402
from gnn_fmo import BUF, eligible  # noqa: E402
from gnn_tend import OUT, R, days, hist_of  # noqa: E402
from pgcfm.kai_tend import DYN, TISR, CoreBase  # noqa: E402

L = 10


def res_path(model, y):
    return os.path.join(OUT, f"fmd_res_{model}_{y}.npy")


def models(S, stage2):
    core, _ = gt.core_of(S, single=True)
    s2 = CoreBase(R.build_core(S.ra, S.mean, S.std, S.inc, S.lat, tag=stage2), stateful=True)
    return core, s2


def cmd_resid(a):
    torch.set_num_threads(a.threads)
    S = gt.setup(a.years)
    core, s2 = models(S, a.stage2)
    for nm, mod in ((gt.CORE, core), (a.stage2, s2)):
        for y in a.years:
            z, t0 = S.z[y], time.time()
            res = np.zeros((len(z),) + tuple(z[0].shape), np.float16)
            idx = np.arange(1, len(z) - 1)
            with torch.no_grad():
                for i in range(0, len(idx), a.batch):
                    j = idx[i:i + a.batch]
                    tis = torch.stack([z[int(k) + 1:int(k) + 2][:, TISR] for k in j])
                    mod.start(hist_of(z, j, mod.mem) if mod.mem else None, days(j), z[j])
                    x1 = mod(z[j], days(j), tis[:, 0])
                    r = (z[j + 1] - x1).float()
                    keep = torch.zeros(r.shape[1])
                    keep[torch.tensor(DYN)] = 1
                    keep[TISR] = 0
                    res[j] = (r * keep.view(1, -1, 1, 1)).cpu().numpy().astype(np.float16)
            np.save(res_path(nm, y) + ".tmp.npy", res)
            os.replace(res_path(nm, y) + ".tmp.npy", res_path(nm, y))
            rr = res[idx].astype(np.float32)
            print(json.dumps(dict(model=nm, year=y, days=len(idx), rms=round(float(np.sqrt((rr ** 2).mean())), 4),
                                  z500=round(float(np.sqrt((rr[:, 6] ** 2).mean())), 4), sec=round(time.time() - t0))),
                  flush=True)


class Lib:
    """A true one-day error of the model on the archive year, within +-window days of the season, not within BUF
    days of the valid day when forecasting the archive year itself; antithetic: the second of a pair takes -r."""

    def __init__(self, model, year, window, seed):
        self.r = np.load(res_path(model, year), mmap_mode="r")
        self.ay, self.w, self.rng, self.year = year, window, np.random.default_rng(seed), None

    def __call__(self, day, anti):
        n, out = len(self.r), []
        dd = np.asarray(day)[::2] if anti else np.asarray(day)
        if self.year == self.ay and self.w <= BUF:
            raise ValueError(f"--window {self.w} <= BUF {BUF}: no error day of {self.ay} is eligible")
        for d in dd:
            if self.year == self.ay and not eligible(int(d), n, self.w):
                raise ValueError(f"day {d} of {n}: no error day within {self.w} days and > BUF {BUF} away")
            while True:
                k = int(np.clip(d + self.rng.integers(-self.w, self.w + 1), 1, n - 2))
                if self.year != self.ay or abs(k - d) > BUF:
                    break
            out.append(np.asarray(self.r[k], np.float32))
        r = torch.from_numpy(np.stack(out))
        return torch.stack([r, -r], 1).flatten(0, 1) if anti else r


def cmd_fore(a):
    torch.set_num_threads(a.threads)
    S = gt.setup(a.years)
    core, s2 = models(S, a.stage2)
    tab = np.load(os.path.join(C.BASE, f"kal_tab_d3_{gt.CORE}_{a.meas}_{a.days}_{C.VAL_YEAR}.npz"))
    K = torch.zeros(1, len(gt.contract.CHANNEL_NAMES), len(S.lat), 1)
    keep = torch.tensor([c != TISR for c in DYN], dtype=torch.float32)
    K[0, torch.tensor(DYN), :, 0] = torch.as_tensor(tab["K"], dtype=torch.float32) * keep[:, None]
    l1, l2 = Lib(gt.CORE, a.err_year, a.window, a.seed), Lib(a.stage2, a.err_year, a.window, a.seed + 7)
    M, c = a.members, list(gt.contract.CHANNEL_NAMES).index("z500")
    w = np.cos(np.deg2rad(S.lat))
    w = torch.as_tensor(w / w.mean(), dtype=torch.float32).view(1, 1, -1, 1)
    zclim = torch.from_numpy(R.zscore(np.asarray(S.clim, np.float32), S.mean, S.std)[:, c])
    nc_ = len(zclim) - 1
    for y in a.years:
        z, t0 = S.z[y], time.time()
        l1.year = l2.year = y
        ics = np.arange(0, len(z) - L, a.ic_stride)
        if y == C.VAL_YEAR:
            ics = ics[ics >= 1]
        ics = ics[:a.limit] if a.limit else ics
        meas = np.load(D3.meas_path(a.meas, a.days, y), mmap_mode="r")
        out = np.zeros((len(ics), L) + tuple(z[0].shape), np.float16)
        acc = {k: torch.zeros(L, dtype=torch.float64) for k in ("mt", "mm", "tt", "m1t", "m1m1", "pair", "err")}
        bs = max(1, a.batch // M)
        with torch.no_grad():
            for i in range(0, len(ics), bs):
                j0 = ics[i:i + bs]
                b, j = len(j0), np.repeat(j0, M)
                doy = days(j)
                tis = torch.stack([z[int(k) + 1:int(k) + 1 + L][:, TISR] for k in j])
                x = z[j]
                core.start(hist_of(z, j, core.mem) if core.mem else None, doy, x)
                seq = []
                for k in range(a.days):
                    x = core(x, doy + k, tis[:, k])
                    if a.alpha1 > 0:
                        x = x + a.alpha1 * l1(j + k, a.anti).to(x.device, x.dtype)
                    seq.append(x)
                yv = torch.from_numpy(np.asarray(meas[j], np.float32)).to(x.device, x.dtype)
                xa = x + K.to(x.device, x.dtype) * (yv - x)
                seq[-1] = xa
                D3.hand_memory(core.core, s2.core)
                x = xa
                for k in range(a.days, L):
                    x = s2(x, doy + k, tis[:, k])
                    if a.alpha2 > 0:
                        x = x + a.alpha2 * l2(j + k, a.anti).to(x.device, x.dtype)
                    seq.append(x)
                f = torch.stack(seq, 1).float().view(b, M, L, *x.shape[1:]).cpu()
                out[i:i + b] = f.mean(1).numpy().astype(np.float16)
                dd = np.minimum(j0[:, None] + 1 + np.arange(L)[None], nc_)
                cl = zclim[dd]
                am = f[:, :, :, c] - cl[:, None]
                at = torch.stack([z[int(k) + 1:int(k) + 1 + L][:, c] for k in j0]).float().cpu() - cl
                mean = am.mean(1)
                ip = lambda u, v: (u * v * w).sum((-2, -1)).double()  # noqa: E731
                acc["mt"] += ip(mean, at).sum(0)
                acc["mm"] += ip(mean, mean).sum(0)
                acc["tt"] += ip(at, at).sum(0)
                acc["m1t"] += ip(am, at[:, None]).mean(1).sum(0)
                acc["m1m1"] += ip(am, am).mean(1).sum(0)
                if M > 2:
                    tot = ip(am.sum(1), am.sum(1)) - ip(am, am).sum(1)
                    same = 2 * ip(am[:, 0::2], am[:, 1::2]).sum(1) if a.anti else 0
                    npair = M * (M - 2) if a.anti else M * (M - 1)
                    acc["pair"] += ((tot - same) / npair).sum(0)
                acc["err"] += ((mean - at) ** 2 * w).mean((-2, -1)).double().sum(0)
        p = os.path.join(OUT, f"{a.name}_{y}.npy")
        np.save(p + ".tmp.npy", out)
        os.replace(p + ".tmp.npy", p)
        np.save(os.path.join(OUT, f"{a.name}_{y}_ics.npy"), ics)
        n, sd = len(ics), float(S.std[c])
        rows = dict(acc_mean=acc["mt"] / (acc["mm"] * acc["tt"]).sqrt(),
                    acc_member=acc["m1t"] / (acc["m1m1"] * acc["tt"]).sqrt(),
                    member_member=acc["pair"] / acc["m1m1"], rmse_mean=(acc["err"] / n).sqrt() * sd)
        d = dict(year=y, name=a.name, ics=n, members=M, alpha1=a.alpha1, alpha2=a.alpha2, sec=round(time.time() - t0),
                 **{k: [round(float(x), 1 if "rmse" in k else 3) for x in v] for k, v in rows.items()})
        print(json.dumps(d), flush=True)
        with open(os.path.join(OUT, f"{a.name}_{y}_diag.json"), "w") as fh:
            json.dump(d, fh)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["resid", "fore"])
    p.add_argument("--stage2", default="core_s2g")
    p.add_argument("--meas", default="gnn_ro")
    p.add_argument("--days", type=int, default=5)
    p.add_argument("--name", default="d3N")
    p.add_argument("--members", type=int, default=8)
    p.add_argument("--anti", action="store_true")
    p.add_argument("--alpha1", type=float, default=1.0, help="the first stage's draw (days 1..D)")
    p.add_argument("--alpha2", type=float, default=1.0, help="the second stage's draw (days D+1..10)")
    p.add_argument("--err-year", type=int, default=C.VAL_YEAR)
    p.add_argument("--window", type=int, default=30)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--years", type=int, nargs="+", default=[C.VAL_YEAR, C.TEST_YEAR])
    p.add_argument("--ic-stride", type=int, default=3)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--threads", type=int, default=2)
    a = p.parse_args()
    {"resid": cmd_resid, "fore": cmd_fore}[a.cmd](a)


if __name__ == "__main__":
    main()
