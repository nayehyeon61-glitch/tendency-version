"""The scale-by-scale blend of a finished forecast (gnn_msf.py of the 5.625 deg experiments, 2026-12-05, steps 1-2 of
the owner's "effective physical resolution" design; with gnph it is the best model there, "gnph+결합").

After the model's 10-day rollout, outside the model (nothing is fed back):
    1. anomalies: the model's forecast and the core's own 10-day rollout (the SAME core object as in the model,
       alone from the IC, its memory from the days before) minus the daily climatology
    2. along each latitude row, the zonal rfft; wavenumber groups k0, 1-3, 4-8, 9-16, 17-32 (and 33-64, 65+ on a
       finer grid); the groups are orthogonal (Parseval), so their errors add
    3. per lead, channel, latitude band (GNN_BANDS) and group: a = w1 a_model + w2 a_core, least squares on the
       validation year's ICs (every 3rd day); weights not summing to 1 = the damping toward climatology, scale by
       scale; no training
    4. inverse rfft + climatology = the final forecast, scored on the test year's ICs (gnn_tend.score's metrics)
Arms <tag>_msf_uni (one weight pair per lead and channel), _band (+ latitude band), _scale (+ group), _sb (band x
group: the one used), _sbf (band x group, the model alone: the damping without the core).
It also writes the effective resolution (rho of the model, the core and the blend per lead and group; the truth's
variance per group) of the validation year (eff_res_val: gnn_hot.py's loss weights come from the run on gnp) and of
the test year (eff_res, the report). The 5.625 deg experiment took the loss weights from the test year's table; here
they come from the validation year, so that no statistic of the test year reaches a training.

The fields are never held whole (a 1.5 deg year of 10-day rollouts is tens of GB): the validation year goes into
the sums of the spectra's cross products batch by batch, the test year is blended and scored batch by batch.

    python gnn_msf.py --tag gnp  --name score_msf_gnp  --refs score_best_raw.npz
    python gnn_msf.py --tag gnph --name score_msf_gnph --refs score_best_raw.npz score_msf_gnp_raw.npz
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
import gnn_hot as gh  # noqa: E402  (every arm: gnif, gnp, gnph; the arm's own core)

gt = gh.gt
R, C = gt.R, gt.C
from gnn_tend import OUT, S65, TISR, days, hist_of  # noqa: E402

L = 10
GROUPS_ALL = [(0, 0), (1, 3), (4, 8), (9, 16), (17, 32), (33, 64), (65, 10 ** 6)]
ARMS = {"msf_uni": (False, False, True), "msf_band": (True, False, True), "msf_scale": (False, True, True),
        "msf_sb": (True, True, True), "msf_sbf": (True, True, False)}  # (by band, by group, the core in)
KEYS = [("g", "g"), ("g", "c"), ("c", "c"), ("g", "y"), ("c", "y"), ("y", "y")]


def groups_of(nk):
    """The wavenumber groups that exist on this grid (nk = nlon // 2 + 1): 5.625 deg -> k0 .. 17-32."""
    return [(k0, min(k1, nk - 1)) for k0, k1 in GROUPS_ALL if k0 <= nk - 1]


def gname(k0, k1):
    return f"k{k0}" if k0 == k1 else f"k{k0}-{k1}"


def maps(nlat, nk, grp, by_band, by_group):
    """Row -> band (rows split in GNN_BANDS ranges) and wavenumber -> group, as 0/1 matrices (float64)."""
    nb = C.NB
    Rb = torch.zeros(nlat, nb if by_band else 1, dtype=torch.float64)
    Rb[torch.arange(nlat), torch.arange(nlat) * nb // nlat if by_band else torch.zeros(nlat, dtype=torch.long)] = 1
    Kg = torch.zeros(nk, len(grp) if by_group else 1, dtype=torch.float64)
    for gi, (k0, k1) in enumerate(grp):
        Kg[k0:k1 + 1, gi if by_group else 0] = 1
    return Rb.to(gt.DEV), Kg.to(gt.DEV)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--name", default=None)  # default score_msf_<tag>
    p.add_argument("--tag", default="gnph")
    p.add_argument("--refs", nargs="*", default=[])  # raw score files in GNN_OUT whose arms join (same ICs, leads)
    p.add_argument("--pairs", nargs="*", default=None)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--ic-stride", type=int, default=3)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--smoke", type=int, default=0)  # > 0: that many ICs per year (a quick check)
    a = p.parse_args()
    name = a.name or f"score_msf_{a.tag}"
    torch.set_num_threads(a.threads)
    t0 = time.time()
    VY, TY = C.VAL_YEAR, C.TEST_YEAR
    S = gt.setup([VY, TY], raw=True)
    ck = torch.load(os.path.join(OUT, f"{a.tag}.pt"), map_location="cpu", weights_only=False)
    m = gt.make_model(S, ck["arm"])  # the arm's own core (gnph: its trained core) in the shared core object
    m.load_state_dict(ck["state"], strict=True)
    m.eval()
    core = gt._graph["core"]
    std, mean, clim = S.std, S.mean, S.clim
    nlat, nlon = len(S.lat), len(S.lon)
    nk = nlon // 2 + 1
    grp = groups_of(nk)
    gn = [gname(*g) for g in grp]
    w = np.cos(np.deg2rad(S.lat))
    w = (w / w.mean())[:, None].astype(np.float32)
    mk = torch.full((nk,), 2.0, dtype=torch.float64)
    mk[0] = 1.0
    if nlon % 2 == 0:
        mk[-1] = 1.0  # Parseval's count of each rfft coefficient
    Wrk = (torch.as_tensor(w[:, 0]).double()[:, None] * mk[None]).to(gt.DEV)
    nc_ = len(clim) - 1
    sd = (std + R.EPS).astype(np.float32)[None, None, :, None, None]

    def agg(X, Rb, Kg):
        return torch.einsum("lcrk,rk,rb,kg->lcbg", X, Wrk, Rb, Kg)

    def clim_of(j):  # (n, L, C, H, W) raw climatology of the lead days
        return np.stack([clim[[min(int(i) + k, nc_) for k in range(1, L + 1)]] for i in j]).astype(np.float32)

    def spectra(y, j):
        """The model's and the core's own 10-day rollouts from the ICs j of year y and the truth, as anomalies in
        z-units -> their zonal rfft (n, L, C, H, nk) complex64 on the device, and the raw climatology."""
        z = S.z[y]
        doy = days(j)
        tis = torch.stack([z[int(k) + 1:int(k) + 1 + L][:, TISR] for k in j])
        with torch.no_grad():
            fm = m.rollout(z[j], doy, L, tis, z[np.maximum(j - 1, 0)], hist_of(z, j, m.mem) if m.mem else None)
            x = z[j]
            core.start(hist_of(z, j, core.mem) if core.mem else None, doy, x)
            out = []
            for k in range(L):
                x = core(x, doy + k, tis[:, k])
                out.append(x)
            fc = torch.stack(out, 1)
            yt = torch.stack([z[int(i) + 1:int(i) + 1 + L] for i in j])
            cl = clim_of(j)
            zc = torch.from_numpy(np.stack([R.zscore(c, mean, std) for c in cl])).to(gt.DEV)
            P = {"g": torch.fft.rfft(fm.float() - zc, dim=-1), "c": torch.fft.rfft(fc.float() - zc, dim=-1),
                 "y": torch.fft.rfft(yt.float() - zc, dim=-1)}
        return P, cl

    def add_sums(SS, P):
        for x_, y_ in KEYS:
            v = (P[x_] * P[y_].conj()).real.sum(0).double()
            SS[x_, y_] = v if (x_, y_) not in SS else SS[x_, y_] + v

    def ics_of(y):
        n = len(S.z[y])
        ics = np.arange(0, n - L, a.ic_stride)
        if y == VY:
            ics = ics[ics >= 1]
        return ics[:a.smoke] if a.smoke else ics

    # 1-3. the validation year: the sums of the cross spectra, then the weights
    SS = {}
    iv = ics_of(VY)
    for i in range(0, len(iv), a.batch):
        P, _ = spectra(VY, iv[i:i + a.batch])
        add_sums(SS, P)
        del P
    print(json.dumps(dict(year=VY, ics=len(iv), sec=round(time.time() - t0))), flush=True)

    def fit(Sd, by_band, by_group, with_core):
        Rb, Kg = maps(nlat, nk, grp, by_band, by_group)
        gg, gy = agg(Sd["g", "g"], Rb, Kg), agg(Sd["g", "y"], Rb, Kg)
        if not with_core:
            wt = torch.stack([gy / (gg + 1e-12), torch.zeros_like(gg)], -1)
        else:
            gc_, cc, cy = agg(Sd["g", "c"], Rb, Kg), agg(Sd["c", "c"], Rb, Kg), agg(Sd["c", "y"], Rb, Kg)
            e = 1e-6 * (gg + cc) + 1e-12
            det = (gg + e) * (cc + e) - gc_ ** 2
            wt = torch.stack([((cc + e) * gy - gc_ * cy) / det, ((gg + e) * cy - gc_ * gy) / det], -1)
        return torch.einsum("lcbgm,rb,kg->lcrkm", wt, Rb, Kg), wt

    W = {arm: fit(SS, *cfg) for arm, cfg in ARMS.items()}

    # the effective resolution: rho per lead and group (all ICs, rows, coefficients of the group) of the model, the
    # core alone and the blend; the truth's variance share per group. On the validation year (eff_res_val: the
    # source of gnn_hot's loss weights, so that no statistic of the test year reaches a training) and on the test
    # year (eff_res, the report).
    Rg, Kg = maps(nlat, nk, grp, False, True)
    Ra, Ka = maps(nlat, nk, grp, False, False)
    i65 = list(S65)
    names = list(gt.contract.CHANNEL_NAMES)
    iz = names.index("z500")
    nats = lambda r: (-0.5 * torch.log1p(-r.clamp(0, 0.999999) ** 2))  # noqa: E731

    def rho(xy, xx, yy):
        return (agg(xy, Rg, Kg) / (agg(xx, Rg, Kg) * agg(yy, Rg, Kg)).sqrt().clamp_min(1e-30))[:, :, 0]

    def eff_table(Sd, year):
        wf = W["msf_sb"][0]
        w1, w2 = wf[..., 0], wf[..., 1]
        by = w1 * Sd["g", "y"] + w2 * Sd["c", "y"]
        bb = w1 ** 2 * Sd["g", "g"] + 2 * w1 * w2 * Sd["g", "c"] + w2 ** 2 * Sd["c", "c"]
        rr = dict(model=rho(Sd["g", "y"], Sd["g", "g"], Sd["y", "y"]),
                  core=rho(Sd["c", "y"], Sd["c", "c"], Sd["y", "y"]), msf_sb=rho(by, bb, Sd["y", "y"]))
        share = (agg(Sd["y", "y"], Rg, Kg) / agg(Sd["y", "y"], Ra, Ka))[:, :, 0]
        e = {"groups": gn, "groups_k": [list(g) for g in grp], "tag": a.tag, "year": int(year),
             "z500": {f"{k}_rho": v[:, iz].tolist() for k, v in rr.items()},
             "mean65": {f"{k}_rho": v[:, i65].mean(1).tolist() for k, v in rr.items()}}
        e["z500"].update({f"{k}_nats": nats(v[:, iz]).tolist() for k, v in rr.items()},
                         truth_var_share=share[:, iz].tolist())
        e["mean65"]["truth_var_share"] = share[:, i65].mean(1).tolist()
        return e

    eff_val = eff_table(SS, VY)
    del SS

    # 4. the test year: blended and scored batch by batch (gnn_tend.score's metrics on the raw fields)
    te = S.raw[TY]
    regions = [np.abs(S.lat) < 20, S.lat >= 20, S.lat <= -20]
    MEAN = ("gbias",)

    def metrics(pred, j, cl):
        truth = np.stack([np.asarray(te[int(i) + 1:int(i) + 1 + L], dtype=np.float32) for i in j])
        err = pred - truth
        out = dict(mse=(err ** 2 * w).mean((-2, -1)).astype(np.float32))
        out["gbias"] = (err * w).mean((-2, -1)).sum(0) / (std + R.EPS)
        pa, ta = pred - cl, truth - cl
        out["acc"] = ((pa * ta * w).sum((-2, -1))
                      / np.sqrt((pa ** 2 * w).sum((-2, -1)) * (ta ** 2 * w).sum((-2, -1)) + 1e-30)).astype(np.float32)
        mf, mo = (pa * w).mean((-2, -1), dtype=np.float64), (ta * w).mean((-2, -1), dtype=np.float64)
        vf = (pa ** 2 * w).mean((-2, -1), dtype=np.float64) - mf ** 2
        vo = (ta ** 2 * w).mean((-2, -1), dtype=np.float64) - mo ** 2
        cov = (pa * ta * w).mean((-2, -1), dtype=np.float64) - mf * mo
        sf, so = np.sqrt(np.maximum(vf, 0)), np.sqrt(np.maximum(vo, 0))
        out["dec"] = np.stack([(mf - mo) ** 2, (sf - so) ** 2, 2 * (sf * so - cov)], -1).astype(np.float32)
        out["act"] = (sf / (so + 1e-30)).astype(np.float32)
        out["mse_reg"] = np.stack([(err[:, :, :, r] ** 2 * w[r]).mean((-2, -1)) / w[r].mean() for r in regions],
                                  -1).astype(np.float32)
        return out

    one = torch.zeros(L, 1, nlat, nk, 2, dtype=torch.float64, device=gt.DEV)
    one[..., 0] = 1
    fields = {"rerun": one, **{arm: W[arm][0] for arm in ARMS}}
    acc, S7 = {}, {}
    it_ = ics_of(TY)
    for i in range(0, len(it_), a.batch):
        j = it_[i:i + a.batch]
        P, cl = spectra(TY, j)
        add_sums(S7, P)
        for k, wf in fields.items():
            B = P["g"] * wf[..., 0].to(torch.complex64) + P["c"] * wf[..., 1].to(torch.complex64)
            an = torch.fft.irfft(B, n=nlon, dim=-1).cpu().numpy()
            del B
            for q, v in metrics(an * sd + cl, j, cl).items():
                acc.setdefault(k, {}).setdefault(q, []).append(v)
        del P
    res = {(f"{a.tag}_{k}" if k != "rerun" else f"{a.tag}_rerun"):
           {q: (sum(v) / len(it_)).astype(np.float32) if q in MEAN else np.concatenate(v) for q, v in d.items()}
           for k, d in acc.items()}
    print(json.dumps(dict(year=TY, ics=len(it_), sec=round(time.time() - t0))), flush=True)

    # references: the arms of earlier raw scores with the same ICs and leads (the model itself, gnn, KAI, ...)
    for f in a.refs:
        q = f if os.path.isabs(f) else os.path.join(OUT, f)
        if not os.path.exists(q):
            print("reference missing:", q, flush=True)
            continue
        zr = np.load(q)
        for k in sorted({x.split("__", 1)[0] for x in zr.files}):
            if k in res or "~" in k:
                continue
            d = {x.split("__", 1)[1]: zr[x] for x in zr.files if x.split("__", 1)[0] == k}
            if "mse" in d and d["mse"].shape[:2] == (len(it_), L):
                res[k] = {x: v for x, v in d.items() if x in ("mse", "gbias", "acc", "dec", "act", "mse_reg")}
    chk = None
    if a.tag in res:
        r0, r1 = np.sqrt(res[f"{a.tag}_rerun"]["mse"].mean(0)), np.sqrt(res[a.tag]["mse"].mean(0))
        chk = float(np.abs(r0 / r1 - 1)[:, i65].max())

    # the effective resolution on the test year (a report; the loss weights of gnn_hot come from eff_res_val)
    eff = eff_table(S7, TY)
    wz = W["msf_sb"][1][:, iz].mean(1)  # (L, G, 2) over the bands

    T = f"{a.tag}_msf_sb"
    pairs = a.pairs if a.pairs is not None else [
        f"{T}:{a.tag}", f"{T}:{a.tag}_msf_sbf", f"{T}:{a.tag}_msf_uni", f"{a.tag}_msf_sbf:{a.tag}",
        f"{T}:gnn", f"{T}:gnn_ro", f"{T}:gnif", f"{T}:gnp", f"{T}:gnp_msf_sb", f"{T}:kai", f"{T}:kai_ro",
        f"{T}:blend_core_plus_u64+core_plus_u64_s1@kai_ro", f"{a.tag}:gnn"]
    pairs = [q for q in pairs if all(x in res for x in q.split(":")) and q.split(":")[0] != q.split(":")[1]]
    np.savez_compressed(os.path.join(OUT, f"{name}_raw.npz"),
                        **{f"{k}__{q}": v for k, d in res.items() for q, v in d.items() if isinstance(v, np.ndarray)})
    R.summarize(SimpleNamespace(out=OUT, leads=L, pairs=pairs), res, std, it_)
    os.replace(os.path.join(OUT, "score.json"), os.path.join(OUT, f"{name}.json"))
    with open(os.path.join(OUT, f"{name}.json")) as f:
        js = json.load(f)
    js["eff_res"] = eff
    js["eff_res_val"] = eff_val
    js["weights_z500_msf_sb"] = {"groups": gn, "model": wz[..., 0].tolist(), "core": wz[..., 1].tolist()}
    js["weights_z500_msf_uni"] = W["msf_uni"][1][:, iz, 0, 0].tolist()
    js["rerun_check"] = chk
    js["setup"] = dict(arch=C.ARCH_NAME, core=gt.CORE, tag=a.tag, val_year=VY, test_year=TY, ics=len(it_), leads=L,
                       groups=gn, refs=a.refs)
    with open(os.path.join(OUT, f"{name}.json"), "w") as f:
        json.dump(js, f)
    for k in [q for q in [a.tag, "gnn", "gnif", f"{a.tag}_msf_sbf", T] if q in res]:
        r = np.sqrt(res[k]["mse"][:, :, iz].mean(0))
        print(k, "z500", [round(float(r[q])) for q in (0, 2, 4, 6, 9) if q < L],
              "acc", [round(float(res[k]["acc"][:, q, iz].mean()), 3) for q in (0, 4, 9) if q < L], flush=True)
    print(json.dumps(dict(done=name, rerun_max_rel_diff=chk, pairs=pairs, sec=round(time.time() - t0))), flush=True)


if __name__ == "__main__":
    main()
