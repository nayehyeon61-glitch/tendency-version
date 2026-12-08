"""The Kalman island of D3 on the GNN version of KAI (2026-12-07; physical_guide_flowmatching docs/kai_island_plus.md,
kalman_island_explainer): the measurement is the GNN's own forecast instead of the CNN KAI's.

    stage 1     the frozen memory core (GNN_CORE) alone, day 1 .. D (D = 5), its memory warmed up on the days before
    island      x_a = x_f + K (y - x_f) on the 66 dynamic channels; y = the GNN's day-D forecast from the same IC
                (a GNN without a core, e.g. the strong GNN fine-tuned on rollouts: its errors overlap the core's less
                than gnp's do), K = (S - c) / (S + R - 2 c) clipped to [0, 1], a fixed table per channel x latitude
                from the validation year (S, R: the core's and the GNN's error variance at day D, c their covariance)
    stage 2     a second memory core TRAINED behind the island (flow_p_kenel_model third_party/pgfm
                run_kai_tendency.py --joint --joint-kalman --kal-fixed --kal-meas, the first stage frozen, its memory
                handed over at the island so that the correction is an innovation for it), day D+1 .. 10

The days 1..10 of this chain are one ingredient of the scale blend (gnn_kmsf.py --extra d3=...), next to gnp, the
cores alone and the record kernel's features.

    python gnn_d3.py meas  --tag gnn_ro --years 2012 2013 2014 2015 2016 2017   # GNN_BASE/meas5_gnn_ro_<year>.npy
    python gnn_d3.py table --meas gnn_ro                                         # GNN_BASE/kal_tab_d3_..._2016.npz
    (train the second stage in flow_p_kenel_model, see run_mix_5p625.sh)
    python gnn_d3.py fore  --meas gnn_ro --stage2 core_s2g --name d3g             # GNN_OUT/d3g_<year>.npy
    python gnn_d3.py roll  --tag gnn_ro --name gro                                # a GNN alone, the same format
    python gnn_d3.py roll  --core core_sfmz8 --name c2                            # a core alone
    python gnn_d3.py xfer  --core core_mfmz8 --years 2017       # a core alone, scored (winds poleward of 60 deg apart);
                                                                # GNN_DATA = a finer grid: the same weights there
    python gnn_d3.py geom  --core core_mfmz8 --years 2017       # the geometry a manifold core has learned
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
from gnn_tend import OUT, R, days, hist_of  # noqa: E402
from pgcfm.kai_tend import DYN, TISR, CoreBase  # noqa: E402

L = 10
MEM_STATE = ("m", "prev", "gprev", "fc", "z", "M", "PD")  # a memory core's tensors of one trajectory


def hand_memory(src, dst):
    """dst goes on with src's memory (pgcfm.kai_tend.hand_memory of the island branch, which the training uses):
    the memory, the state before the last step and its physical terms, the last forecast."""
    for k in ("mem", "mem_ch", "mz"):
        assert getattr(src, k, None) == getattr(dst, k, None), f"hand_memory: the cores differ in {k}"
    for k in MEM_STATE:
        v = getattr(src, k, None)
        setattr(dst, k, v.detach() if torch.is_tensor(v) else None)
    dst.past = [v.detach() for v in getattr(src, "past", [])]
    dst.started, dst.seq = True, None


def gnn_model(S, tag, core_ok=False):
    ck = torch.load(os.path.join(OUT, f"{tag}.pt"), map_location="cpu", weights_only=False)
    if ck["arm"] not in gt.ARMS:
        import gnn_hot  # noqa: F401  (the arms with a core: gnif, gnp, gnph; they build through gt.make_model)
    m = gt.make_model(S, ck["arm"])
    m.load_state_dict(ck["state"], strict=True)
    m.eval()
    assert core_ok or not m.uses_core, f"{tag}: the measurement is a GNN without a core"
    return m


def lagged(ics, lag, y):
    """The lagged ensemble (owner 2026-12-08 08:46 KST): the forecast for the same valid days from the IC `lag`
    days earlier, i.e. leads lag + 1 .. lag + L of a rollout of L + lag days. -> the earlier ICs (not before the
    year's first scored day: there the lag is shorter) and each row's own lag."""
    src = np.maximum(ics - lag, 1 if y == C.VAL_YEAR else 0)
    return src, ics - src


def meas_path(tag, D, y):
    return os.path.join(C.BASE, f"meas{D}_{tag}_{y}.npy")


def cmd_meas(a):
    """The GNN's day-D forecast from every IC of the years (rows = IC day; the last D days of a year: zeros)."""
    torch.set_num_threads(a.threads)
    S = gt.setup(a.years)
    m = gnn_model(S, a.tag)
    for y in a.years:
        p = meas_path(a.tag, a.days, y)
        if os.path.exists(p):
            print(json.dumps(dict(skip=p)), flush=True)
            continue
        z, t0 = S.z[y], time.time()
        n = len(z)
        out = np.zeros((n,) + tuple(z[0].shape), np.float16)
        idx = np.arange(0, n - a.days)
        with torch.no_grad():
            for i in range(0, len(idx), a.batch):
                j = idx[i:i + a.batch]
                tis = torch.stack([z[int(k) + 1:int(k) + 1 + a.days][:, TISR] for k in j])
                f = m.rollout(z[j], days(j), a.days, tis, z[np.maximum(j - 1, 0)])
                out[j] = f[:, -1].cpu().numpy().astype(np.float16)
        np.save(p + ".tmp.npy", out)
        os.replace(p + ".tmp.npy", p)
        print(json.dumps(dict(year=y, ics=len(idx), sec=round(time.time() - t0), out=p)), flush=True)


def stage1(core, z, j, D, n=L):
    """The core alone, days 1..D from the ICs j: (n, D, 67, H, W) and the core left at day D; tisr of n days."""
    doy = days(j)
    tis = torch.stack([z[int(k) + 1:int(k) + 1 + n][:, TISR] for k in j])
    x = z[j]
    core.start(hist_of(z, j, core.mem) if core.mem else None, doy, x)
    out = []
    for k in range(D):
        x = core(x, doy + k, tis[:, k])
        out.append(x)
    return torch.stack(out, 1), tis


def cmd_table(a):
    """S, R, c of the core alone and the GNN at day D on the validation year, per dynamic channel x latitude."""
    torch.set_num_threads(a.threads)
    VY = C.VAL_YEAR
    S = gt.setup([VY])
    z = S.z[VY]
    core, _ = gt.core_of(S, single=True)
    meas = np.load(meas_path(a.meas, a.days, VY), mmap_mode="r")
    dyn = torch.tensor(DYN)
    H = len(S.lat)
    acc = {k: torch.zeros(len(DYN), H, dtype=torch.float64) for k in ("S", "R", "c")}
    idx = np.arange(1, len(z) - L, a.step)
    with torch.no_grad():
        for i in range(0, len(idx), a.batch):
            j = idx[i:i + a.batch]
            f, _ = stage1(core, z, j, a.days)
            t = z[j + a.days][:, dyn].cpu().double()
            ef = f[:, -1][:, dyn].cpu().double() - t
            er = torch.from_numpy(np.asarray(meas[j], np.float32))[:, dyn].double() - t
            acc["S"] += (ef ** 2).mean(-1).sum(0)
            acc["R"] += (er ** 2).mean(-1).sum(0)
            acc["c"] += (ef * er).mean(-1).sum(0)
    Sv, Rv, cv = (acc[k] / len(idx) for k in ("S", "R", "c"))
    rho = cv / torch.sqrt(Sv * Rv).clamp_min(1e-30)
    K = ((Sv - cv) / (Sv + Rv - 2 * cv).clamp_min(1e-30)).clamp(0, 1)
    Pa = (1 - K) ** 2 * Sv + K ** 2 * Rv + 2 * K * (1 - K) * cv
    w = np.cos(np.deg2rad(S.lat))
    w = torch.as_tensor(w / w.mean())
    keep = torch.tensor([c != TISR for c in DYN])
    p = os.path.join(C.BASE, f"kal_tab_d3_{gt.CORE}_{a.meas}_{a.days}_{VY}.npz")
    np.savez(p, S=Sv.numpy(), R=Rv.numpy(), rho=rho.numpy(), K=K.numpy(), days=a.days, ics=len(idx))
    summ = dict(table=p, ics=len(idx), mean_K=float((K * w)[keep].mean()), err_corr=float((rho * w)[keep].mean()),
                Pa_over_S=float(((Pa / Sv.clamp_min(1e-30)) * w)[keep].mean()),
                R_over_S=float(((Rv / Sv.clamp_min(1e-30)) * w)[keep].mean()))
    print(json.dumps(summ), flush=True)


def cmd_fore(a):
    """The D3 chain from the ICs of the scoring (every --ic-stride days, as gnn_kmsf.py): (n, 10, 67, H, W)."""
    torch.set_num_threads(a.threads)
    S = gt.setup(a.years)
    core, _ = gt.core_of(S, single=True)
    s2 = CoreBase(R.build_core(S.ra, S.mean, S.std, S.inc, S.lat, tag=a.stage2), stateful=True)
    tab = np.load(os.path.join(C.BASE, f"kal_tab_d3_{gt.CORE}_{a.meas}_{a.days}_{C.VAL_YEAR}.npz"))
    K = torch.zeros(1, len(gt.contract.CHANNEL_NAMES), len(S.lat), 1)
    keep = torch.tensor([c != TISR for c in DYN], dtype=torch.float32)
    K[0, torch.tensor(DYN), :, 0] = torch.as_tensor(tab["K"], dtype=torch.float32) * keep[:, None]
    K = K.to(gt.DEV)
    for y in a.years:
        z, t0 = S.z[y], time.time()
        n = len(z)
        ics = np.arange(0, n - L, a.ic_stride)
        if y == C.VAL_YEAR:
            ics = ics[ics >= 1]
        meas = np.load(meas_path(a.meas, a.days, y), mmap_mode="r")
        out = np.zeros((len(ics), L) + tuple(z[0].shape), np.float16)
        src, lag = lagged(ics, a.lag, y)
        with torch.no_grad():
            for i in range(0, len(ics), a.batch):
                j = src[i:i + a.batch]
                f, tis = stage1(core, z, j, a.days, L + a.lag)
                xf = f[:, -1]
                yv = torch.from_numpy(np.asarray(meas[j], np.float32)).to(gt.DEV)
                xa = xf + K * (yv - xf)
                hand_memory(core.core, s2.core)
                x, rest, doy = xa, [], days(j)
                for k in range(a.days, L + a.lag):
                    x = s2(x, doy + k, tis[:, k])
                    rest.append(x)
                fc = torch.cat([f[:, :-1], xa[:, None], torch.stack(rest, 1)], 1).cpu().numpy().astype(np.float16)
                for r, q in enumerate(lag[i:i + a.batch]):
                    out[i + r] = fc[r, q:q + L]
        p = os.path.join(OUT, f"{a.name}_{y}.npy")
        np.save(p + ".tmp.npy", out)
        os.replace(p + ".tmp.npy", p)
        np.save(os.path.join(OUT, f"{a.name}_{y}_ics.npy"), ics)
        print(json.dumps(dict(year=y, ics=len(ics), sec=round(time.time() - t0), out=p)), flush=True)


def cmd_roll(a):
    """A model alone from the ICs of the scoring, as a blend ingredient (the file format of `fore`): --tag = a GNN
    without a core (e.g. gnn_ro), or --core = a tendency core of GNN_BASE alone (e.g. the functional core)."""
    torch.set_num_threads(a.threads)
    S = gt.setup(a.years)
    if a.core:
        core = CoreBase(R.build_core(S.ra, S.mean, S.std, S.inc, S.lat, tag=a.core), stateful=True)
    else:
        m = gnn_model(S, a.tag, core_ok=True)
    n = L + a.lag
    for y in a.years:
        z, t0 = S.z[y], time.time()
        ics = np.arange(0, len(z) - L, a.ic_stride)
        if y == C.VAL_YEAR:
            ics = ics[ics >= 1]
        out = np.zeros((len(ics), L) + tuple(z[0].shape), np.float16)
        src, lag = lagged(ics, a.lag, y)
        with torch.no_grad():
            for i in range(0, len(ics), a.batch):
                j = src[i:i + a.batch]
                if a.core:
                    f, _ = stage1(core, z, j, n, n)
                else:
                    tis = torch.stack([z[int(k) + 1:int(k) + 1 + n][:, TISR] for k in j])
                    f = m.rollout(z[j], days(j), n, tis, z[np.maximum(j - 1, 0)],
                                  hist_of(z, j, m.mem) if m.mem else None)
                f = f.cpu().numpy().astype(np.float16)
                for r, q in enumerate(lag[i:i + a.batch]):
                    out[i + r] = f[r, q:q + L]
        p = os.path.join(OUT, f"{a.name}_{y}.npy")
        np.save(p + ".tmp.npy", out)
        os.replace(p + ".tmp.npy", p)
        np.save(os.path.join(OUT, f"{a.name}_{y}_ics.npy"), ics)
        print(json.dumps(dict(year=y, ics=len(ics), sec=round(time.time() - t0), out=p)), flush=True)


def cmd_ens(a):
    """Members at the island (owner 2026-12-08 08:48 KST: a generative model, e.g. flow matching, to supply what the
    forecast lacks). The cheap bound of a sampler of the analysis error placed at the island: the members are
    x_a +- alpha e, e = analysis errors of other days of --err-year in the same season (true error fields: the
    right size and structure, not the right flow dependence), in antithetic pairs so that the members' mean at the
    island is x_a itself; the second stage carries every member to day 10 and the days after the island are the
    members' mean. What the mean gains over the single chain (`fore`) is what the second stage's nonlinearity
    lets a sampler gain; alpha 0 must give `fore` exactly (the check of the memory hand-over per member)."""
    torch.set_num_threads(a.threads)
    EY = a.err_year
    S = gt.setup(sorted(set(a.years + [EY])))
    core, _ = gt.core_of(S, single=True)
    s2 = CoreBase(R.build_core(S.ra, S.mean, S.std, S.inc, S.lat, tag=a.stage2), stateful=True)
    tab = np.load(os.path.join(C.BASE, f"kal_tab_d3_{gt.CORE}_{a.meas}_{a.days}_{C.VAL_YEAR}.npz"))
    nch = len(gt.contract.CHANNEL_NAMES)
    K = torch.zeros(1, nch, len(S.lat), 1)
    keep = torch.tensor([c != TISR for c in DYN], dtype=torch.float32)
    K[0, torch.tensor(DYN), :, 0] = torch.as_tensor(tab["K"], dtype=torch.float32) * keep[:, None]
    K = K.to(gt.DEV)
    msk = torch.zeros(1, nch, 1, 1)
    msk[0, torch.tensor(DYN), 0, 0] = keep
    msk = msk.to(gt.DEV)

    def analysis(z, meas, j):
        f, tis = stage1(core, z, j, a.days)
        xf = f[:, -1]
        yv = torch.from_numpy(np.asarray(meas[j], np.float32)).to(gt.DEV)
        return f, tis, xf + K * (yv - xf)

    # the archive: the analysis error at day D of every --err-step-th day of the archive year
    ze, me = S.z[EY], np.load(meas_path(a.meas, a.days, EY), mmap_mode="r")
    eidx, E = np.arange(1, len(ze) - L, a.err_step), []
    with torch.no_grad():
        for i in range(0, len(eidx), a.batch):
            j = eidx[i:i + a.batch]
            _, _, xa = analysis(ze, me, j)
            E.append(((ze[j + a.days] - xa) * msk).cpu())
    E = torch.cat(E)
    edoy = np.asarray(days(eidx).cpu() if torch.is_tensor(days(eidx)) else days(eidx)).astype(int)
    rng = np.random.default_rng(a.seed)
    iz = list(gt.contract.CHANNEL_NAMES).index("z500")
    w = torch.as_tensor(np.cos(np.deg2rad(S.lat)), dtype=torch.float32)
    w = (w / w.mean()).view(-1, 1).to(gt.DEV)
    for y in a.years:
        z, t0 = S.z[y], time.time()
        ics = np.arange(0, len(z) - L, a.ic_stride)
        if y == C.VAL_YEAR:
            ics = ics[ics >= 1]
        meas = np.load(meas_path(a.meas, a.days, y), mmap_mode="r")
        out = np.zeros((len(ics), L) + tuple(z[0].shape), np.float16)
        sp2 = torch.zeros(L - a.days, dtype=torch.float64)  # the members' z500 variance about their mean (z-units)
        with torch.no_grad():
            for i in range(0, len(ics), a.batch):
                j = ics[i:i + a.batch]
                f, tis, xa = analysis(z, meas, j)
                doy = days(j)
                dj = np.asarray(doy.cpu() if torch.is_tensor(doy) else doy).astype(int)
                acc, acc2 = 0.0, 0.0
                for _ in range(a.pairs):
                    r = []
                    for q, d in zip(j, dj):  # another day of the archive in the same season
                        dd = np.abs(edoy - d)
                        ok = np.minimum(dd, 366 - dd) <= a.window
                        if y == EY:
                            ok &= np.abs(eidx - int(q)) > 2 * L
                        r.append(rng.choice(np.flatnonzero(ok)))
                    e = a.alpha * E[np.asarray(r)].to(gt.DEV)
                    for sgn in (1.0, -1.0):
                        hand_memory(core.core, s2.core)
                        x, rest = xa + sgn * e, []
                        for k in range(a.days, L):
                            x = s2(x, doy + k, tis[:, k])
                            rest.append(x)
                        rest = torch.stack(rest, 1)
                        acc, acc2 = acc + rest, acc2 + rest[:, :, iz] ** 2
                n = 2 * a.pairs
                mean = acc / n
                sp2 += ((acc2 / n - mean[:, :, iz] ** 2).clamp_min(0) * w).mean((-2, -1)).sum(0).double().cpu()
                fc = torch.cat([f[:, :-1], xa[:, None], mean], 1)
                out[i:i + len(j)] = fc.cpu().numpy().astype(np.float16)
        p = os.path.join(OUT, f"{a.name}_{y}.npy")
        np.save(p + ".tmp.npy", out)
        os.replace(p + ".tmp.npy", p)
        np.save(os.path.join(OUT, f"{a.name}_{y}_ics.npy"), ics)
        print(json.dumps(dict(year=y, ics=len(ics), members=2 * a.pairs, alpha=a.alpha, archive=len(eidx),
                              z500_spread_z=[round(float(v), 4) for v in (sp2 / len(ics)).sqrt()],
                              sec=round(time.time() - t0), out=p)), flush=True)


def cmd_pers(a):
    """Persistence as a blend ingredient (the slow part a rollout of daily steps damps away): the mean anomaly of
    the --win days up to the IC (--win 1: the IC's own anomaly), kept on every lead's climatology; the blend's
    weights are its damping per scale. The days before the year's first come from the year before."""
    S = gt.setup(sorted(set(a.years) | {y - 1 for y in a.years}), raw=True)
    zclim = R.zscore(np.asarray(S.clim, np.float32), S.mean, S.std)
    nc_, W = len(zclim) - 1, max(a.win)
    for y in a.years:
        raw, prv = S.raw[y], S.raw[y - 1]
        n, m = len(raw), len(prv)
        an = np.concatenate([
            R.zscore(np.asarray(prv[m - W:], np.float32), S.mean, S.std) - zclim[np.minimum(np.arange(m - W, m), nc_)],
            R.zscore(np.asarray(raw, np.float32), S.mean, S.std) - zclim[np.minimum(np.arange(n), nc_)]])
        cs = np.concatenate([np.zeros_like(an[:1], np.float64), np.cumsum(an, 0, dtype=np.float64)])
        ics = np.arange(0, n - L, a.ic_stride)
        if y == C.VAL_YEAR:
            ics = ics[ics >= 1]
        for w in a.win:
            out = np.zeros((len(ics), L) + tuple(an.shape[1:]), np.float16)
            for i, j in enumerate(ics):  # day j of the year = row j + W of an; the window ends on the IC
                pm = ((cs[j + W + 1] - cs[j + W + 1 - w]) / w).astype(np.float32)
                out[i] = zclim[np.minimum(j + 1 + np.arange(L), nc_)] + pm
            p = os.path.join(OUT, f"{a.name}{w}_{y}.npy")
            np.save(p + ".tmp.npy", out)
            os.replace(p + ".tmp.npy", p)
            np.save(os.path.join(OUT, f"{a.name}{w}_{y}_ics.npy"), ics)
            print(json.dumps(dict(year=y, win=w, ics=len(ics), out=p)), flush=True)


def cmd_avg(a):
    """The mean of stored forecasts (--names, the same ICs) as one blend ingredient --name (a lagged average)."""
    for y in a.years:
        fs = [np.load(os.path.join(OUT, f"{nm}_{y}.npy"), mmap_mode="r") for nm in a.names]
        ics = [np.load(os.path.join(OUT, f"{nm}_{y}_ics.npy")) for nm in a.names]
        assert all(np.array_equal(ics[0], q) for q in ics), "avg: the forecasts have different ICs"
        out = np.zeros(fs[0].shape, np.float16)
        for i in range(0, len(out), 16):
            out[i:i + 16] = np.mean([np.asarray(f[i:i + 16], np.float32) for f in fs], 0).astype(np.float16)
        p = os.path.join(OUT, f"{a.name}_{y}.npy")
        np.save(p + ".tmp.npy", out)
        os.replace(p + ".tmp.npy", p)
        np.save(os.path.join(OUT, f"{a.name}_{y}_ics.npy"), ics[0])
        print(json.dumps(dict(year=y, mean_of=a.names, out=p)), flush=True)


def cmd_xfer(a):
    """A tendency core alone on the grid of GNN_DATA, scored on the grid it was trained on (--rows latitudes): the
    core's own grid (the comparison of the cores alone, with the winds poleward of 60 degrees apart), or a finer
    grid with the SAME weights (the zero-shot change of resolution of an operator core: 5.625 -> 2.8125 deg), whose
    forecast and truth are averaged over the cells of the training grid before the error is taken. Persistence
    from the same ICs is the zero of the skill: skill = 1 - mse / mse_persistence."""
    import copy
    import torch.nn.functional as F
    torch.set_num_threads(a.threads)
    y = a.years[-1]
    S = gt.setup([y])
    z = S.z[y]
    H = len(S.lat)
    f = H // a.rows
    assert f * a.rows == H, (H, a.rows)
    ra = copy.copy(S.ra)
    ra.train_years = [y]  # build_core reads one state of the last training year for the operator's shapes only
    core = CoreBase(R.build_core(ra, S.mean, S.std, S.inc, S.lat, tag=a.core, transfer=f > 1), stateful=True)
    names = list(gt.contract.CHANNEL_NAMES)
    st = [i for i, n in enumerate(names) if n not in ("tisr", "orog")]  # the 65 state channels
    wind = [i for i, n in enumerate(names) if n[0] in "uv" and n[1:].isdigit()]
    wf = torch.as_tensor(np.cos(np.deg2rad(S.lat)), dtype=torch.float32).view(1, 1, H, 1)

    def pool(x):  # area-weighted mean over the f x f cells of the training grid
        if f == 1:
            return x
        sh = x.shape
        x = x.reshape(-1, sh[-3], H, sh[-1])
        return (F.avg_pool2d(x * wf, f) / F.avg_pool2d(wf.expand(1, 1, H, sh[-1]), f)).reshape(*sh[:-2], H // f, -1)

    latc = pool(torch.as_tensor(S.lat, dtype=torch.float32).view(1, 1, H, 1).expand(1, 1, H, 2))[0, 0, :, 0]
    wc = torch.cos(torch.deg2rad(latc))
    wc = (wc / wc.mean()).view(1, 1, 1, -1, 1)
    polar = (latc.abs() >= 60).view(1, 1, 1, -1, 1).float()
    ics = np.arange(0, len(z) - L, a.ic_stride)
    acc = {}

    def add(k, e, w):  # area mean of the squared error (n, L, C), summed over the ICs
        v = ((e ** 2) * w).sum((-2, -1)) / w.expand(1, 1, 1, e.shape[-2], e.shape[-1]).sum((-2, -1))
        acc[k] = acc.get(k, 0) + v.sum(0).double()

    t0 = time.time()
    with torch.no_grad():
        for i in range(0, len(ics), a.batch):
            j = ics[i:i + a.batch]
            fc, _ = stage1(core, z, j, L)
            tr = torch.stack([z[int(k) + 1:int(k) + 1 + L] for k in j])
            ef, ep = pool(fc.cpu().float()) - pool(tr.cpu().float()), pool(z[j].cpu().float())[:, None] - pool(tr.cpu().float())
            for nm, e in (("core", ef), ("pers", ep)):
                add(nm, e, wc)
                add(nm + "_polar", e, wc * polar)
                add(nm + "_rest", e, wc * (1 - polar))
    n = len(ics)
    std = torch.as_tensor(S.std, dtype=torch.float64)
    out = dict(core=a.core, year=y, grid=[H, len(S.lon)], scored_rows=a.rows, ics=n, sec=round(time.time() - t0),
               skipped=getattr(core.core, "transfer_skipped", []))
    for k, v in acc.items():
        v = v / n  # (L, C) mse in z-units
        out[k] = dict(nrmse65=[round(float(q), 4) for q in v[:, st].mean(1).sqrt()],
                      nrmse_wind=[round(float(q), 4) for q in v[:, wind].mean(1).sqrt()],
                      z500=[round(float(q), 1) for q in v[:, names.index("z500")].sqrt() * std[names.index("z500")]],
                      u850=[round(float(q), 3) for q in v[:, names.index("u850")].sqrt() * std[names.index("u850")]])
    for reg in ("", "_polar", "_rest"):
        mc, mp = acc["core" + reg] / n, acc["pers" + reg] / n
        out["skill65" + reg] = [round(float(q), 4) for q in 1 - mc[:, st].mean(1) / mp[:, st].mean(1)]
        out["skill_wind" + reg] = [round(float(q), 4) for q in 1 - mc[:, wind].mean(1) / mp[:, wind].mean(1)]
    p = os.path.join(OUT, f"xfer_{a.core}_{H}.json")
    with open(p, "w") as fh:
        json.dump(out, fh)
    print(json.dumps({k: out[k] for k in ("core", "grid", "ics", "sec", "skipped", "skill65", "skill_wind",
                                           "skill_wind_polar", "skill_wind_rest")}), flush=True)
    for k in ("core", "core_polar", "pers"):
        print(k, {q: [v[i] for i in (0, 2, 4, 9)] for q, v in out[k].items()}, flush=True)


def cmd_geom(a):
    """The geometry a manifold core (pgcfm.manifold_core) has learned, read at the first tendency evaluation of
    forecasts from ICs through the year: per metric block and metric tensor G = e^s (I + w w^T) with drift b, the
    time mean and the time std of the log scale s, the mean tensor <w w^T> (anisotropy and its direction), the mean
    drift, the part that depends on the position only, and how the drift is made of the winds of the levels.
    -> GNN_OUT/geom_<core>.npz (maps on the grid, vectors as (east, north))."""
    torch.set_num_threads(a.threads)
    y = a.years[-1]
    S = gt.setup([y])
    z = S.z[y]
    core = CoreBase(R.build_core(S.ra, S.mean, S.std, S.inc, S.lat, tag=a.core), stateful=True)
    trunk = core.core.net.trunk
    seen = []
    hook = trunk.register_forward_hook(lambda m, inp, out: seen.append(inp[0].detach()) if not seen else None)
    ics = np.arange(8, len(z) - L, a.ic_stride)
    acc, n = {}, 0

    def en(v):  # (theta, phi) components -> (east, north)
        return torch.stack([v[:, :, 1], -v[:, :, 0]], 2)

    with torch.no_grad():
        for i in range(0, len(ics), a.batch):
            j = ics[i:i + a.batch]
            seen.clear()
            stage1(core, z, j, 1)
            for k, (s_, w, b) in enumerate(trunk.geometry(seen[0])):
                w, b = en(w), en(b)
                ww = torch.stack([w[:, :, 0] ** 2, w[:, :, 0] * w[:, :, 1], w[:, :, 1] ** 2], 2)  # xx, xy, yy
                for nm, v in (("s", s_), ("s2", s_ ** 2), ("ww", ww), ("b", b), ("b2", (b ** 2).sum(2))):
                    acc[k, nm] = acc.get((k, nm), 0) + v.sum(0).double()
            n += len(j)
        hook.remove()
        out = dict(lat=S.lat, lon=S.lon, ics=n)
        geom = trunk.geom_of((len(S.lat), len(S.lon)))
        for k, blk in enumerate(trunk.blocks):
            m = {nm: (acc[k, nm] / n).float() for nm in ("s", "s2", "ww", "b", "b2")}
            zero = torch.zeros(1, blk.C, len(S.lat), len(S.lon))
            zc = torch.zeros(1, blk.steer.shape[-1], geom.L, geom.L, dtype=torch.complex64)
            s0, w0, b0 = blk.fields(geom, zero, (zc, zc))  # no state, no wind: the position-only geometry
            out.update({f"b{k}_s_mean": m["s"].numpy(), f"b{k}_s_std": (m["s2"] - m["s"] ** 2).clamp_min(0).sqrt().numpy(),
                        f"b{k}_ww": m["ww"].numpy(), f"b{k}_drift_mean": m["b"].numpy(),
                        f"b{k}_drift_rms": m["b2"].sqrt().numpy(), f"b{k}_s_static": s0[0].numpy(),
                        f"b{k}_w_static": en(w0)[0].numpy(), f"b{k}_drift_static": en(b0)[0].numpy(),
                        f"b{k}_steer": blk.steer.detach().numpy()})
            ani = m["ww"][:, 0] + m["ww"][:, 2]  # <|w|^2>: G's long axis is 1 + |w|^2 times its short one
            wl = torch.as_tensor(np.cos(np.deg2rad(S.lat)), dtype=torch.float32).view(1, -1, 1)
            gm = lambda v: [round(float(q), 3) for q in (v * wl).mean((-2, -1)) / wl.mean()]  # noqa: E731
            print(json.dumps(dict(block=k, s_mean=gm(m["s"]), s_space_std=gm((m["s"] - (m["s"] * wl).mean((-2, -1), keepdim=True) / wl.mean()) ** 2),
                                  s_time_std=gm(torch.as_tensor(out[f"b{k}_s_std"])), w2_mean=gm(ani),
                                  w2_zonal_share=gm(m["ww"][:, 0]) , drift_rms=gm(torch.as_tensor(out[f"b{k}_drift_rms"])),
                                  steer_drift=[[round(float(q), 2) for q in r] for r in blk.steer[0]])), flush=True)
    p = os.path.join(OUT, f"geom_{a.core}.npz")
    np.savez_compressed(p, **out)
    print(json.dumps(dict(out=p, ics=n)), flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["meas", "table", "fore", "roll", "ens", "avg", "pers", "xfer", "geom"])
    p.add_argument("--win", type=int, nargs="+", default=[1], help="pers: days of the mean anomaly (one file each)")
    p.add_argument("--pairs", type=int, default=8, help="ens: antithetic pairs of members")
    p.add_argument("--alpha", type=float, default=1.0, help="ens: size of the perturbation in analysis errors")
    p.add_argument("--err-year", type=int, default=C.VAL_YEAR, help="ens: the year of the error archive")
    p.add_argument("--err-step", type=int, default=1, help="ens: every n-th day of the archive year")
    p.add_argument("--window", type=int, default=45, help="ens: errors from within this many calendar days")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--lag", type=int, default=0, help="fore, roll: the forecast from the IC this many days earlier")
    p.add_argument("--names", nargs="+", default=[], help="avg: the stored forecasts to average")
    p.add_argument("--rows", type=int, default=32, help="xfer: latitudes of the grid the core was trained on")
    p.add_argument("--core", default=None, help="roll: a tendency core's tag (alone) instead of a GNN")
    p.add_argument("--tag", default="gnn_ro", help="meas: the GNN (no core) whose forecast is the measurement")
    p.add_argument("--meas", default="gnn_ro")
    p.add_argument("--stage2", default="core_s2g")
    p.add_argument("--name", default="d3g")
    p.add_argument("--days", type=int, default=5, help="the island day D")
    p.add_argument("--years", type=int, nargs="+", default=[C.VAL_YEAR, C.TEST_YEAR])
    p.add_argument("--ic-stride", type=int, default=3)
    p.add_argument("--step", type=int, default=1, help="table: every n-th IC of the validation year")
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--threads", type=int, default=4)
    a = p.parse_args()
    {"meas": cmd_meas, "table": cmd_table, "fore": cmd_fore, "roll": cmd_roll, "ens": cmd_ens, "avg": cmd_avg, "pers": cmd_pers, "xfer": cmd_xfer, "geom": cmd_geom}[a.cmd](a)


if __name__ == "__main__":
    main()
