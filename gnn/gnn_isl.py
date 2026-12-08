"""The Kalman island on gnp (kalman_island_explainer, 2026-12-07; 감자: "gnp_msf_sb에 kalman island도 적용").

The island of the KAI + tendency-core experiments (physical_guide_flowmatching f8ks9d, scripts/diag_island_kalman.py):
one analysis step in the middle of the forecast,

    x_a = x_f + K (y - x_f)            at day --day (5)
    K   = (S - c) / (S + R - 2c)       S = E[e_f^2], R = E[e_y^2], c = E[e_f e_y], clipped to [0, 1]; a fixed table per
                                       channel x latitude row from the validation year's errors (no training)

with the forecast of an independently trained model as the measurement y, and a SECOND model carrying the corrected
state over the remaining days (the same model after the island loses the correction). Here the two independent
models are gnp (GNN + two tracks + EMFlow + projected write) and the tendency core alone, both already trained, so
the island needs no training:

    isl_cg    stage 1 = the core alone (days 1..d), measurement = gnp's day d, stage 2 = gnp (days d+1..10)
    isl_gc    stage 1 = gnp, measurement = the core's day d, stage 2 = the core alone
    isl_gg    stage 1 = gnp, measurement = the core's day d, stage 2 = gnp again (the control "one model + island")
The second stage's memory (the core's 8 days, gnp's previous day) is the trajectory actually followed: the days
before the IC, stage 1's forecast, and the analysis as the last state (the correction enters as an innovation).

Every island forecast then goes through the same scale-by-scale blend toward climatology as gnp_msf_sb (band x
wavenumber group least squares on the validation year, gnn_kmsf.blend_score), so every row is compared at its own
least-squares amplitude ("the same smoothing" by construction):
    gnp_msf_sb          g, c                       the reference
    gnp_<isl>_msf_sb    island, the other model    the island forecast in the blend
    gnp_<isl>_imsf_sb   g, c, island               the island as a third ingredient
    gnp_iall_msf_sb     g, c, isl_cg, isl_gc       both islands

The 2 x 2 of 감자 (2026-12-07 14:47 KST): the island inside / outside the model x grid-space gain / FFT structure.
    inside  = the rows above: the state is corrected at day D and fed to the second stage's rollout
    outside = the same Kalman combination on the FINISHED forecasts of every lead, nothing fed back:
              gnp_kout_row   K per lead x channel x latitude row (the island's table form, grid space)
              gnp_kout_sb    K per lead x channel x latitude band x wavenumber group (the FFT structure)
              weights (1 - K, K) sum to 1. With free weights (climatology as a third measurement, zero anomaly)
              the same two forms are gnp_msf_row and gnp_msf_sb: msf_sb = the island outside the model in FFT
              coordinates + the damping toward climatology.
    inside + outside: gnp_<isl>_kout_row, gnp_<isl>_kout_sb, gnp_<isl>_msf_sb
The gain tables come from the validation year's ICs of even index, the blend weights from all of them (the island's
table is 65 x nlat numbers; the split keeps the table out of half of the weights' fit).

    python gnn_isl.py --tag gnp --name score_isl_gnp --refs score_gnn_raw.npz score_kmsf_gnp_raw.npz
"""
import argparse
import json
import os
import sys
import time
from types import SimpleNamespace

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gnn_kmsf as km  # noqa: E402

gt, R, C = km.gt, km.R, km.C
from gnn_tend import OUT, S65, TISR, days, hist_of  # noqa: E402
from gnn_msf import groups_of, gname  # noqa: E402

L = 10
VARIANTS = {"isl_cg": ("c", "g"), "isl_gc": ("g", "c"), "isl_gg": ("g", "g")}  # (stage 1, stage 2)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--name", default=None)
    p.add_argument("--tag", default="gnp")
    p.add_argument("--refs", nargs="*", default=[])
    p.add_argument("--day", type=int, default=5, help="the island's day")
    p.add_argument("--gain", default="corr", choices=["corr", "plain"], help="plain: K = S / (S + R)")
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--ic-stride", type=int, default=3)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--smoke", type=int, default=0)
    a = p.parse_args()
    name = a.name or f"score_isl_{a.tag}"
    torch.set_num_threads(a.threads)
    t0 = time.time()
    VY, TY, D = C.VAL_YEAR, C.TEST_YEAR, a.day
    S = gt.setup([VY, TY], raw=True)
    std, mean, clim = S.std, S.mean, S.clim
    nlat, nlon = len(S.lat), len(S.lon)
    nc_ = len(clim) - 1
    ck = torch.load(os.path.join(OUT, f"{a.tag}.pt"), map_location="cpu", weights_only=False)
    m = gt.make_model(S, ck["arm"])
    m.load_state_dict(ck["state"], strict=True)
    m.eval()
    core = gt._graph["core"]
    grp = groups_of(nlon // 2 + 1)
    gn = [gname(*g) for g in grp]
    i65 = torch.tensor(S65)
    Wm = max(m.mem, core.mem, 1)

    def clim_of(j):
        return np.stack([clim[[min(int(i) + k, nc_) for k in range(1, L + 1)]] for i in j]).astype(np.float32)

    def run(kind, x, doy, tis, prev, hist):
        """`kind` (g: gnp, c: the core alone) from the state x: (n, steps, 67, H, W). hist: the Wm days before x."""
        if kind == "g":
            return m.rollout(x, doy, tis.shape[1], tis, prev, hist[:, -m.mem:] if m.mem else None)
        core.start(hist[:, -core.mem:] if core.mem else None, doy, x)
        out = []
        for k in range(tis.shape[1]):
            x = core(x, doy + k, tis[:, k])
            out.append(x)
        return torch.stack(out, 1)

    def forecasts(y, j, K=None):
        """gnp's and the core's own 10 days from the ICs j; with gain tables K (variant -> (65, nlat)): the islands."""
        z = S.z[y]
        doy = days(j)
        tis = torch.stack([z[int(k) + 1:int(k) + 1 + L][:, TISR] for k in j])
        hist = hist_of(z, j, Wm)
        with torch.no_grad():
            x0, prev = z[j], z[np.maximum(j - 1, 0)]
            F = {"g": run("g", x0, doy, tis, prev, hist).float(), "c": run("c", x0, doy, tis, prev, hist).float()}
            for v in (K or {}):
                s1, s2 = VARIANTS[v]
                f1, meas = F[s1], F["c" if s1 == "g" else "g"]
                xa = f1[:, D - 1].clone()
                k = K[v].to(xa)[None, :, :, None]
                xa[:, i65] = f1[:, D - 1][:, i65] + k * (meas[:, D - 1][:, i65] - f1[:, D - 1][:, i65])
                seq = torch.cat([hist, x0[:, None], f1[:, :D - 1]], 1)  # the days before day D, oldest first
                f2 = run(s2, xa, doy + D, tis[:, D:], seq[:, -1], seq[:, -Wm:]).float()
                F[v] = torch.cat([f1[:, :D - 1], xa[:, None], f2], 1)
            yt = torch.stack([z[int(i) + 1:int(i) + 1 + L] for i in j]).float()
        return F, yt

    def ics_of(y):
        n = len(S.z[y])
        ics = np.arange(0, n - L, a.ic_stride)
        if y == VY:
            ics = ics[ics >= 1]
        return ics[:a.smoke] if a.smoke else ics

    # 1. the gain tables: errors of the two day-D forecasts on the validation year's ICs of even index
    w = np.cos(np.deg2rad(S.lat))
    w = torch.as_tensor(w / w.mean(), dtype=torch.float32)
    iv = ics_of(VY)[::2]
    acc = {k: torch.zeros(65, nlat, dtype=torch.float64) for k in ("gg", "cc", "gc")}
    for i in range(0, len(iv), a.batch):
        F, yt = forecasts(VY, iv[i:i + a.batch])
        eg, ec = (F["g"][:, D - 1] - yt[:, D - 1])[:, i65].cpu(), (F["c"][:, D - 1] - yt[:, D - 1])[:, i65].cpu()
        acc["gg"] += (eg * eg).mean(-1).sum(0).double()
        acc["cc"] += (ec * ec).mean(-1).sum(0).double()
        acc["gc"] += (eg * ec).mean(-1).sum(0).double()
    Sg, Sc, cc = acc["gg"] / len(iv), acc["cc"] / len(iv), acc["gc"] / len(iv)
    c_ = cc if a.gain == "corr" else torch.zeros_like(cc)

    def gain(Sf, Rm):  # the forecast's error variance Sf, the measurement's Rm
        return ((Sf - c_) / (Sf + Rm - 2 * c_).clamp_min(1e-12)).clamp(0, 1).float()

    Kt = {v: gain(Sg, Sc) if s1 == "g" else gain(Sc, Sg) for v, (s1, s2) in VARIANTS.items()}
    wl = w[None].double()
    info = dict(day=D, gain=a.gain, ics=len(iv),
                err_corr=float(((cc * wl).mean() / ((Sg * wl).mean() * (Sc * wl).mean()).sqrt())),
                K_mean={v: float((k * w[None]).mean()) for v, k in Kt.items()},
                Pa_over_S={v: float((((Sg * Sc - c_ ** 2) / (Sg + Sc - 2 * c_).clamp_min(1e-12))
                                     / (Sg if VARIANTS[v][0] == "g" else Sc) * wl).mean()) for v in Kt})
    names_c = list(gt.contract.CHANNEL_NAMES)
    n65 = [names_c[i] for i in S65]
    info["K_vars"] = {v: {q: round(float((k[n65.index(q)] * w).mean()), 3) for q in ("z500", "t850", "t2m", "u850", "msl")
                          if q in n65} for v, k in Kt.items()}
    print(json.dumps(dict(island=info, sec=round(time.time() - t0))), flush=True)
    np.savez(os.path.join(OUT, f"kal_tab_{a.tag}_{D}_{VY}.npz"), Sg=Sg.numpy(), Sc=Sc.numpy(), c=cc.numpy(),
             **{f"K_{v}": k.numpy() for v, k in Kt.items()})

    # 2. the blend of every row (weights: the validation year; scores: the test year)
    def spectra(y, j):
        F, yt = forecasts(y, j, Kt)
        cl = clim_of(j)
        zc = torch.from_numpy(np.stack([R.zscore(c, mean, std) for c in cl])).to(gt.DEV)
        P = {k: torch.fft.rfft(v - zc, dim=-1) for k, v in F.items()}
        P["y"] = torch.fft.rfft(yt - zc, dim=-1)
        return P, cl

    NAMES = ["g", "c", *VARIANTS, "y"]
    OTHER = {"isl_cg": "g", "isl_gc": "c", "isl_gg": "c"}  # the model that is not the island's last stage
    ARMS = {  # no island in the rollout: the island OUTSIDE the model (finished forecasts, nothing fed back)
        "kout_row": (["g", "c"], "row", False, "kal"),   # the Kalman gain per lead x channel x latitude (grid space)
        "kout_sb": (["g", "c"], True, True, "kal"),      # ... per lead x channel x band x wavenumber group (FFT)
        "msf_uni": (["g", "c"], False, False),            # free weights (climatology = a third measurement), no FFT
        "msf_row": (["g", "c"], "row", False),            # ... per latitude row
        "msf_sb": (["g", "c"], True, True),               # ... band x group: gnp_msf_sb
        "msf_sbf": (["g"], True, True),                   # gnp alone at its least-squares amplitude
        "iall_msf_sb": (["g", "c", "isl_cg", "isl_gc"], True, True)}
    for v in VARIANTS:  # the island INSIDE the rollout (the state corrected at day D, the second stage from it)
        ARMS[f"{v}_kout_row"] = ([v, OTHER[v]], "row", False, "kal")  # + the island outside, grid space
        ARMS[f"{v}_kout_sb"] = ([v, OTHER[v]], True, True, "kal")     # + the island outside, FFT
        ARMS[f"{v}_msf_sb"] = ([v, OTHER[v]], True, True)             # + the free scale blend
        ARMS[f"{v}_imsf_sb"] = (["g", "c", v], True, True)            # the island as a third ingredient
        ARMS[f"{v}_sbf"] = ([v], True, True)  # the island forecast alone at its least-squares amplitude
    single = {"": "g", "_core": "c", **{f"_{v}": v for v in VARIANTS}}
    res, W, it_ = km.blend_score(a, S, spectra, NAMES, ARMS, single, grp)
    km.add_refs(a, res, it_)

    t = a.tag
    pairs = [f"{t}_{x}:{t}" for x in ("isl_cg", "isl_gc", "isl_gg", "kout_row", "kout_sb", "msf_uni", "msf_sb")]
    pairs += [f"{t}_kout_sb:{t}_kout_row", f"{t}_msf_sb:{t}_kout_sb", f"{t}_msf_sb:{t}_msf_row", f"{t}_msf_row:{t}_kout_row"]
    for v in VARIANTS:
        pairs += [f"{t}_{v}_kout_row:{t}_kout_row", f"{t}_{v}_kout_sb:{t}_kout_sb", f"{t}_{v}_msf_sb:{t}_msf_sb",
                  f"{t}_{v}_imsf_sb:{t}_msf_sb", f"{t}_{v}_sbf:{t}_msf_sbf"]
    pairs += [f"{t}_iall_msf_sb:{t}_msf_sb", f"{t}_iall_msf_sb:{t}_kmsf_sb", f"{t}_kmsf_sb:{t}_msf_sb",
              f"{t}_msf_sb:gnn", f"{t}_iall_msf_sb:gnn"]
    pairs = [q for q in pairs if all(x in res for x in q.split(":"))]
    np.savez_compressed(os.path.join(OUT, f"{name}_raw.npz"),
                        **{f"{k}__{q}": v for k, d in res.items() for q, v in d.items() if isinstance(v, np.ndarray)})
    R.summarize(SimpleNamespace(out=OUT, leads=L, pairs=pairs), res, std, it_)
    os.replace(os.path.join(OUT, "score.json"), os.path.join(OUT, f"{name}.json"))
    with open(os.path.join(OUT, f"{name}.json")) as f:
        js = json.load(f)
    iz = names_c.index("z500")
    js["island"] = info
    js["weights_z500"] = {arm: {"names": nm, "groups": gn, "w": wt[:, iz].mean(1).tolist()} for arm, (nm, _, wt) in W.items()}
    js["setup"] = dict(arch=C.ARCH_NAME, core=gt.CORE, tag=t, val_year=VY, test_year=TY, ics=len(it_), leads=L,
                       day=D, gain=a.gain, refs=a.refs)
    with open(os.path.join(OUT, f"{name}.json"), "w") as f:
        json.dump(js, f)
    for k in res:
        r = np.sqrt(res[k]["mse"][:, :, iz].mean(0))
        print(f"{k:28s} z500", [round(float(r[q])) for q in (0, 2, 4, 6, 9)],
              "acc", [round(float(res[k]["acc"][:, q, iz].mean()), 3) for q in (0, 4, 9)], flush=True)
    print(json.dumps(dict(done=name, pairs=pairs, sec=round(time.time() - t0))), flush=True)


if __name__ == "__main__":
    main()
