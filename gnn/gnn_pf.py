"""Case weights for the members of the stochastic daily step (particle-filter test), 감자 2026-12-08 17:28 KST:
"멤버에 대해서 최적 조합으로 섞는것도 가능하지 않을까나?"

The members of one IC are exchangeable (same IC, same noise law), so fixed weights fitted on a year can only fit
chance: the equal mean is the best fixed combination. Weights can only add information when they differ per case,
i.e. when something seen at day D says which members are on track. This file measures that, on stored members
(gnn_fmo.py fore --save-members): each member m of an IC gets

    w_m ~ exp(-(d_m - min d) / (tau * std_m d)),   d_m = area-weighted mean square of (member - y) at day D,

with y = the truth (oracle: the most any day-D weighting can give), the D3 chain (d3g, an independent forecast) or
gnn_ro's day-5 forecast (the Kalman island's measurement). tau = inf is the equal mean, tau = 0 the closest member.
Scores: z500 RMSE / ACC of the weighted mean at every lead, and the mean effective number of members.

    python gnn_pf.py --mem m7p0 m7p1 --year 2016
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gnn_cfg as C  # noqa: E402
import gnn_tend as gt  # noqa: E402
import gnn_d3 as D3  # noqa: E402
from gnn_tend import OUT, R, S65  # noqa: E402

L = 10
TAUS = (float("inf"), 4.0, 2.0, 1.0, 0.5, 0.25, 0.0)


def weights(d, tau):
    """(n, M) distances -> (n, M) weights."""
    if tau == float("inf"):
        return np.full_like(d, 1.0 / d.shape[1])
    if tau == 0.0:
        w = np.zeros_like(d)
        w[np.arange(len(d)), d.argmin(1)] = 1.0
        return w
    s = d.std(1, keepdims=True) + 1e-12
    e = np.exp(-(d - d.min(1, keepdims=True)) / (tau * s))
    return e / e.sum(1, keepdims=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mem", nargs="+", required=True, help="gnn_fmo.py --save-members names (members concatenated)")
    p.add_argument("--year", type=int, default=C.VAL_YEAR)
    p.add_argument("--days", type=int, nargs="+", default=[3, 5])
    p.add_argument("--d3", default="d3g")
    p.add_argument("--meas", default="gnn_ro")
    p.add_argument("--chan", choices=("z500", "dyn"), nargs="+", default=["dyn", "z500"])
    p.add_argument("--name", default="pf")
    a = p.parse_args()
    y = a.year
    S = gt.setup([y])
    z = S.z[y]
    names = list(gt.contract.CHANNEL_NAMES)
    c = names.index("z500")
    sd = float(S.std[c])
    lat_w = np.cos(np.deg2rad(S.lat))
    lat_w = (lat_w / lat_w.mean()).astype(np.float32)[:, None]
    zclim = R.zscore(np.asarray(S.clim, np.float32), S.mean, S.std)[:, c]
    nc_ = len(zclim) - 1

    mems = [np.load(os.path.join(OUT, f"{n}_{y}_mem.npy"), mmap_mode="r") for n in a.mem]
    ics = np.load(os.path.join(OUT, f"{a.mem[0]}_{y}_ics.npy"))
    for n in a.mem[1:]:
        assert (np.load(os.path.join(OUT, f"{n}_{y}_ics.npy")) == ics).all(), n
    d3 = np.load(os.path.join(OUT, f"{a.d3}_{y}.npy"), mmap_mode="r")
    d3i = {int(k): i for i, k in enumerate(np.load(os.path.join(OUT, f"{a.d3}_{y}_ics.npy")))}
    meas = np.load(D3.meas_path(a.meas, 5, y), mmap_mode="r")
    n = len(ics)
    dyn = np.asarray(S65)

    # the observations: (source, day, channels) -> (n, M) distances
    srcs = [("truth", D) for D in a.days] + [(a.d3, D) for D in a.days] + [(a.meas, 5)]
    dist = {(s, D, ch): np.zeros((n, sum(m.shape[1] for m in mems)), np.float64)
            for s, D in srcs for ch in a.chan}
    # the members' z500 anomalies at every lead (n, M, L, H, W) and the truth's (n, L, H, W)
    am, at = None, np.zeros((n, L) + tuple(z[0].shape[-2:]), np.float32)
    for i, k in enumerate(ics):
        X = np.concatenate([m[i] for m in mems], 0).astype(np.float32)  # (M, L, 67, H, W)
        if am is None:
            am = np.zeros((n, X.shape[0], L) + X.shape[-2:], np.float32)
        dd = np.minimum(k + 1 + np.arange(L), nc_)
        am[i] = X[:, :, c] - zclim[dd][None]
        tr = np.stack([z[int(k) + 1 + l].float().cpu().numpy() for l in range(L)])  # (L, 67, H, W)
        at[i] = tr[:, c] - zclim[dd]
        for s, D in srcs:
            if s == "truth":
                o = tr[D - 1]
            elif s == a.d3:
                o = np.asarray(d3[d3i[int(k)], D - 1], np.float32)
            else:
                o = np.asarray(meas[int(k)], np.float32)
            for ch in a.chan:
                sel = [c] if ch == "z500" else dyn
                e = (X[:, D - 1, sel] - o[sel][None]) ** 2 * lat_w
                dist[(s, D, ch)][i] = e.mean((1, 2, 3))

    def score(w):
        mean = (w[:, :, None, None, None] * am).sum(1)  # (n, L, H, W)
        err = (((mean - at) ** 2) * lat_w).mean((-2, -1)).mean(0)
        ip = lambda u, v: (u * v * lat_w).sum((-2, -1)).sum(0)  # noqa: E731
        acc = ip(mean, at) / np.sqrt(ip(mean, mean) * ip(at, at))
        return np.sqrt(err) * sd, acc

    rows = []
    for key, d in dist.items():
        for tau in TAUS:
            w = weights(d, tau)
            rm, ac = score(w)
            ess = float((1.0 / (w ** 2).sum(1)).mean())
            r = dict(obs=key[0], day=key[1], chan=key[2], tau=tau if tau != float("inf") else "inf", ess=round(ess, 2),
                     rmse=[round(float(x), 1) for x in rm], acc=[round(float(x), 3) for x in ac])
            rows.append(r)
            print(json.dumps(r), flush=True)
    with open(os.path.join(OUT, f"{a.name}_{y}.json"), "w") as fh:
        json.dump(dict(mem=a.mem, year=y, ics=n, members=am.shape[1], rows=rows), fh)


if __name__ == "__main__":
    main()
