"""The members' mean as the measurement of the Kalman island (2026-12-08 19:29 KST, combination 2 of the flow-matching
thread): the D3 chain (core days 1..D -> island at day D -> trained second stage) takes gnn_ro's day-D forecast as its
measurement (z500 551 at day 5, analysis 518); the mean of the daily-noise members of gnpS is 511 at day 5 on its own.

    x_a = x_f + sum_i K_i (y_i - x_f),   y_1 = member mean at day D, y_2 = a second measurement (optional, gnn_ro)
    K per dynamic channel x latitude minimizes the analysis error on the validation year:
        e_a = e_f + sum_i K_i d_i,  d_i = e_i - e_f   ->   A K = -b,  A_ik = <d_i d_k>,  b_i = <e_f d_i>
    (one measurement: K = (S - c) / (S + R - 2c), gnn_d3.py table's formula), clipped to K_i >= 0, sum K <= 1.

The member mean exists for the ICs of the scoring only (every third day), so the table is fitted on those ICs.

    python gnn_fmk.py meas  --src m7_16                       # GNN_BASE/meas5_m7_16_<year>.npy (rows = IC day)
    python gnn_fmk.py table --meas m7_16 [--meas2 gnn_ro]     # GNN_BASE/kal_tab_k_<core>_<meas>[+<meas2>]_5_2016.npz
    python gnn_fmk.py fore  --meas m7_16 [--meas2 gnn_ro] --name d3m     # GNN_OUT/d3m_<year>.npy (gnn_d3.py fore's format)
    python gnn_fmk.py fore  --meas gnn_ro --tab-d3 --name chk            # gnn_d3.py's own table: reproduces d3g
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
from gnn_tend import OUT, R, days  # noqa: E402
from pgcfm.kai_tend import DYN, TISR, CoreBase  # noqa: E402

L = 10


def names_of(a):
    return [a.meas] + ([a.meas2] if a.meas2 else [])


def tab_path(a):
    return os.path.join(C.BASE, f"kal_tab_k_{gt.CORE}_{'+'.join(names_of(a))}_{a.days}_{C.VAL_YEAR}.npz")


def cmd_meas(a):
    """A stored forecast's day D as a measurement file (rows = IC day; the days without a forecast: zeros)."""
    for y in a.years:
        f = np.load(os.path.join(OUT, f"{a.src}_{y}.npy"), mmap_mode="r")
        ics = np.load(os.path.join(OUT, f"{a.src}_{y}_ics.npy"))
        n = int(ics.max()) + L + 1
        out = np.zeros((n,) + f.shape[2:], np.float16)
        out[ics] = f[:, a.days - 1]
        p = D3.meas_path(a.src, a.days, y)
        np.save(p + ".tmp.npy", out)
        os.replace(p + ".tmp.npy", p)
        print(json.dumps(dict(year=y, ics=len(ics), out=p)), flush=True)


def cmd_table(a):
    torch.set_num_threads(a.threads)
    VY = C.VAL_YEAR
    S = gt.setup([VY])
    z = S.z[VY]
    core, _ = gt.core_of(S, single=True)
    names = names_of(a)
    meas = [np.load(D3.meas_path(n, a.days, VY), mmap_mode="r") for n in names]
    idx = np.load(os.path.join(OUT, f"{a.meas}_{VY}_ics.npy"))
    dyn, H, m = torch.tensor(DYN), len(S.lat), len(names)
    A = torch.zeros(m, m, len(DYN), H, dtype=torch.float64)
    b = torch.zeros(m, len(DYN), H, dtype=torch.float64)
    Sv = torch.zeros(len(DYN), H, dtype=torch.float64)
    Rv = torch.zeros(m, len(DYN), H, dtype=torch.float64)
    with torch.no_grad():
        for i in range(0, len(idx), a.batch):
            j = idx[i:i + a.batch]
            f, _ = D3.stage1(core, z, j, a.days)
            t = z[j + a.days][:, dyn].cpu().double()
            ef = f[:, -1][:, dyn].cpu().double() - t
            er = [torch.from_numpy(np.asarray(q[j], np.float32))[:, dyn].double() - t for q in meas]
            Sv += (ef ** 2).mean(-1).sum(0)
            for u in range(m):
                Rv[u] += (er[u] ** 2).mean(-1).sum(0)
                b[u] += (ef * (er[u] - ef)).mean(-1).sum(0)
                for v in range(m):
                    A[u, v] += ((er[u] - ef) * (er[v] - ef)).mean(-1).sum(0)
    A, b, Sv, Rv = A / len(idx), b / len(idx), Sv / len(idx), Rv / len(idx)
    Am = A.permute(2, 3, 0, 1) + 1e-12 * torch.eye(m, dtype=torch.float64)
    K = torch.linalg.solve(Am, -b.permute(1, 2, 0)[..., None])[..., 0].clamp_min(0)  # (C, H, m)
    K = K / K.sum(-1, keepdim=True).clamp_min(1.0)
    Pa = Sv + 2 * (K * b.permute(1, 2, 0)).sum(-1) + torch.einsum("chu,chuv,chv->ch", K, Am, K)
    w = np.cos(np.deg2rad(S.lat))
    w = torch.as_tensor(w / w.mean())
    keep = torch.tensor([c != TISR for c in DYN])
    c5 = [gt.contract.CHANNEL_NAMES[c] for c in DYN].index("z500")
    sd = float(S.std[list(gt.contract.CHANNEL_NAMES).index("z500")])
    rm = lambda v: float(torch.sqrt((v[c5] * w).mean()) * sd)  # noqa: E731
    np.savez(tab_path(a), K=K.permute(2, 0, 1).numpy(), S=Sv.numpy(), R=Rv.numpy(), Pa=Pa.numpy(), days=a.days,
             ics=len(idx), names=np.array(names))
    print(json.dumps(dict(table=tab_path(a), ics=len(idx), meas=names,
                          mean_K=[float((K[..., u] * w)[keep].mean()) for u in range(m)],
                          Pa_over_S=float(((Pa / Sv.clamp_min(1e-30)) * w)[keep].mean()),
                          z500_rmse=dict(core=rm(Sv), **{n: rm(Rv[u]) for u, n in enumerate(names)}, analysis=rm(Pa)))),
          flush=True)


def cmd_fore(a):
    """gnn_d3.py fore with this file's table (one or two measurements)."""
    torch.set_num_threads(a.threads)
    S = gt.setup(a.years)
    core, _ = gt.core_of(S, single=True)
    s2 = CoreBase(R.build_core(S.ra, S.mean, S.std, S.inc, S.lat, tag=a.stage2), stateful=True)
    names = names_of(a)
    if a.tab_d3:  # gnn_d3.py table's file (one measurement)
        tab = np.load(os.path.join(C.BASE, f"kal_tab_d3_{gt.CORE}_{a.meas}_{a.days}_{C.VAL_YEAR}.npz"))["K"][None]
    else:
        tab = np.load(tab_path(a))["K"]
    keep = torch.tensor([c != TISR for c in DYN], dtype=torch.float32)
    K = torch.zeros(len(names), 1, len(gt.contract.CHANNEL_NAMES), len(S.lat), 1)
    K[:, 0, torch.tensor(DYN), :, 0] = torch.as_tensor(tab, dtype=torch.float32) * keep[None, :, None]
    K = K.to(gt.DEV)
    for y in a.years:
        z, t0 = S.z[y], time.time()
        ics = np.arange(0, len(z) - L, a.ic_stride)
        if y == C.VAL_YEAR:
            ics = ics[ics >= 1]
        meas = [np.load(D3.meas_path(n, a.days, y), mmap_mode="r") for n in names]
        out = np.zeros((len(ics), L) + tuple(z[0].shape), np.float16)
        with torch.no_grad():
            for i in range(0, len(ics), a.batch):
                j = ics[i:i + a.batch]
                f, tis = D3.stage1(core, z, j, a.days, L)
                xf = f[:, -1]
                xa = xf
                for u, q in enumerate(meas):
                    yv = torch.from_numpy(np.asarray(q[j], np.float32)).to(gt.DEV)
                    xa = xa + K[u] * (yv - xf)
                D3.hand_memory(core.core, s2.core)
                x, rest, doy = xa, [], days(j)
                for k in range(a.days, L):
                    x = s2(x, doy + k, tis[:, k])
                    rest.append(x)
                fc = torch.cat([f[:, :-1], xa[:, None], torch.stack(rest, 1)], 1)
                out[i:i + len(j)] = fc.cpu().numpy().astype(np.float16)
        p = os.path.join(OUT, f"{a.name}_{y}.npy")
        np.save(p + ".tmp.npy", out)
        os.replace(p + ".tmp.npy", p)
        np.save(os.path.join(OUT, f"{a.name}_{y}_ics.npy"), ics)
        c = list(gt.contract.CHANNEL_NAMES).index("z500")
        w = np.cos(np.deg2rad(S.lat))
        w = (w / w.mean()).astype(np.float32)[:, None]
        tr = np.stack([np.stack([z[int(k) + 1 + l][c].float().cpu().numpy() for l in range(L)]) for k in ics])
        rm = np.sqrt((((out[:, :, c].astype(np.float32) - tr) ** 2) * w).mean((0, 2, 3))) * float(S.std[c])
        print(json.dumps(dict(year=y, name=a.name, ics=len(ics), sec=round(time.time() - t0),
                              z500_rmse=[round(float(v), 1) for v in rm])), flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["meas", "table", "fore"])
    p.add_argument("--src", default="m7_16", help="meas: the stored forecast (GNN_OUT/<src>_<year>.npy)")
    p.add_argument("--meas", default="m7_16")
    p.add_argument("--meas2", default=None)
    p.add_argument("--tab-d3", action="store_true", help="fore: gnn_d3.py table's gain (one measurement)")
    p.add_argument("--stage2", default="core_s2g")
    p.add_argument("--name", default="d3m")
    p.add_argument("--days", type=int, default=5)
    p.add_argument("--years", type=int, nargs="+", default=[C.VAL_YEAR, C.TEST_YEAR])
    p.add_argument("--ic-stride", type=int, default=3)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--threads", type=int, default=4)
    a = p.parse_args()
    {"meas": cmd_meas, "table": cmd_table, "fore": cmd_fore}[a.cmd](a)


if __name__ == "__main__":
    main()
