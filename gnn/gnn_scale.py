"""The skill of stored 10-day forecasts by zonal wavenumber group (the day-10 diagnosis, owner 2026-12-08).

For every forecast file GNN_OUT/<name>_<year>.npy (gnn_d3.py roll / fore, gnn_fma.py fore) and a variable (z500):
the pattern correlation and RMSE by lead, and per wavenumber group (0 | 1-3 | 4-8 | 9-16 | 17-32) the truth's share
of the anomaly variance, the forecast's coherence with the truth and its variance over the truth's (1 = the
truth's amplitude; a damped forecast is below 1).

    python gnn_scale.py --names d3g d3FT d3FS --years 2017        # GNN_OUT/scale_<tag>.json
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gnn_cfg as C  # noqa: E402
import gnn_tend as gt  # noqa: E402
from gnn_tend import OUT, R  # noqa: E402

GR = [(0, 0), (1, 3), (4, 8), (9, 16), (17, 32)]
L = 10


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--names", nargs="+", required=True)
    p.add_argument("--years", type=int, nargs="+", default=[C.TEST_YEAR])
    p.add_argument("--var", default="z500")
    p.add_argument("--leads", type=int, nargs="+", default=[5, 6, 7, 8, 9, 10])
    p.add_argument("--tag", default="fma")
    a = p.parse_args()
    S = gt.setup(a.years, raw=True)
    sys.path.insert(0, C.REPO)
    from pgcfm import contract
    c = list(contract.CHANNEL_NAMES).index(a.var)
    w = np.cos(np.deg2rad(S.lat))
    w = (w / w.mean())[:, None].astype(np.float32)
    nlon = len(S.lon)
    mk = np.full(nlon // 2 + 1, 2.0)
    mk[0] = 1.0
    if nlon % 2 == 0:
        mk[-1] = 1.0
    sd, mn, nc_ = float(S.std[c] + R.EPS), float(S.mean[c]), len(S.clim) - 1
    res = {}
    for y in a.years:
        for nm in a.names:
            f = os.path.join(OUT, f"{nm}_{y}.npy")
            if not os.path.exists(f):
                continue
            ics = np.load(os.path.join(OUT, f"{nm}_{y}_ics.npy"))
            pa = np.asarray(np.load(f, mmap_mode="r")[:, :, c], np.float32) * sd + mn
            ta = np.stack([np.asarray(S.raw[y][k + 1:k + 1 + L], np.float32)[:, c] for k in ics])
            cl = np.stack([S.clim[[min(k + q, nc_) for q in range(1, L + 1)]][:, c] for k in ics])
            pa, ta = pa - cl, ta - cl
            num = (pa * ta * w).sum((-2, -1))
            acc = (num / np.sqrt((pa ** 2 * w).sum((-2, -1)) * (ta ** 2 * w).sum((-2, -1)) + 1e-30)).mean(0)
            rmse = np.sqrt(((pa - ta) ** 2 * w).mean((-2, -1)).mean(0))
            Fk, Tk = np.fft.rfft(pa, axis=-1), np.fft.rfft(ta, axis=-1)
            tv = (np.abs(Tk) ** 2 * w * mk).sum(-2)  # (n, L, nk): summed over latitude
            ft = ((Fk * np.conj(Tk)).real * w * mk).sum(-2)
            ff = (np.abs(Fk) ** 2 * w * mk).sum(-2)
            rows = []
            for d in a.leads:
                k = d - 1
                g = []
                for lo, hi in GR:
                    s = slice(lo, hi + 1)
                    g.append(dict(share=round(float(tv[:, k, s].sum() / tv[:, k].sum()), 3),
                                  coh=round(float(ft[:, k, s].sum() / np.sqrt(ff[:, k, s].sum() * tv[:, k, s].sum() + 1e-30)), 3),
                                  var=round(float(ff[:, k, s].sum() / tv[:, k, s].sum()), 3)))
                s = slice(0, 4)
                rows.append(dict(day=d, acc=round(float(acc[k]), 3), rmse=round(float(rmse[k]), 1), groups=g,
                                 k0_3=dict(coh=round(float(ft[:, k, s].sum() / np.sqrt(ff[:, k, s].sum() * tv[:, k, s].sum())), 3),
                                           var=round(float(ff[:, k, s].sum() / tv[:, k, s].sum()), 3))))
            res[f"{nm}_{y}"] = rows
            print(f"{nm} {y} {a.var}: day acc rmse | k0-3 coh var | coh by group 0 | 1-3 | 4-8 | 9-16 | var by group")
            for r in rows:
                print(f"   {r['day']:2d} {r['acc']:.3f} {r['rmse']:6.1f} | {r['k0_3']['coh']:.3f} {r['k0_3']['var']:.3f} | "
                      + " ".join(f"{g['coh']:.2f}" for g in r["groups"][:4]) + " | "
                      + " ".join(f"{g['var']:.2f}" for g in r["groups"][:4]), flush=True)
    with open(os.path.join(OUT, f"scale_{a.tag}.json"), "w") as f:
        json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
