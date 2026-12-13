"""N-core's pure dynamical cores as worlds of the Kalman graph at the KAI grid (the + version, run_kg_plus.sh).

N-core (github nayehyeon61-glitch/N-core, measured with commit efc8d40) runs on its own 5.625 deg daily data; it
learns nothing from the data except two things that must come from the TRAINING years only (its defaults read
2015-2017, which would leak the test year 2017):
    the climatology port of its temperature relaxation  (Forecaster(clim_years=...), here --clim-years)
    the law of the Pi field of core v6 (scripts/pi_field_fit.py collect / fit, here `pifit` on --fit-years)
Its forecasts are mapped to the KAI channels (z, q, t, u, v on the 12 KAI levels and sp; the channels N-core has
not got = the climatology of GNN_BASE/stats.npz), interpolated to the KAI grid (bilinear in latitude and periodic
longitude; rows poleward of N-core's last row take that row), and stored as z-scores in the worlds' format:
GNN_OUT/<name>_<year>.npy (n_ics, 10, 67, H, W) float16 + _ics.

    python gnn_ncp.py pifit --ncore ~/N-core --data ~/N-core/data/era5_5p625_daily --out runs/x/ncore \\
        --fit-years 2008 2009 2010 2011 --clim-years 1980-2011            # pi_field_v6.pt, fit.json, spec_v6.txt
    python gnn_ncp.py fore --ncore ~/N-core --data ... --spec core --name nc2
    python gnn_ncp.py fore --ncore ~/N-core --data ... --spec @runs/x/ncore/spec_v6.txt --ensemble --name nc6 ...

The 5.625 deg runs of 2026-12-10/11 are this file with the KAI grid = N-core's grid (the interpolation is then the
identity) and --clim-years 2012-2015, --fit-years 2012-2015.
"""
import argparse
import datetime as dt
import json
import os
import runpy
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gnn_cfg as C  # noqa: E402

sys.path.insert(0, C.REPO)
from pgcfm import contract  # noqa: E402

NAMES = list(contract.CHANNEL_NAMES)
KAI_LEVELS = [50, 100, 200, 250, 300, 400, 500, 600, 700, 850, 925, 1000]
NC_VARS = ["u", "v", "t", "z", "q"]  # N-core's state: these x its levels, then sp


def years(s):
    return C._years(" ".join(map(str, s)))


def use_ncore(path, clim_years):
    """Import N-core from ``path`` with every Forecaster reading its climatology from ``clim_years``."""
    sys.path.insert(0, os.path.abspath(path))
    import ncore.forecast as F
    orig = F.Forecaster.__init__
    if not getattr(orig, "_kai_clim", False):
        def init(self, *args, **kw):
            if len(args) >= 3:
                args = args[:2] + (tuple(clim_years),) + args[3:]
            else:
                kw["clim_years"] = tuple(clim_years)
            orig(self, *args, **kw)
        init._kai_clim = True
        F.Forecaster.__init__ = init
    return F


def interp_matrix(src, dst, period=None):
    """(len(dst), len(src)) linear interpolation weights; ``period``: periodic coordinate (longitude), else the
    targets outside the sources take the nearest source."""
    src, dst = np.asarray(src, np.float64), np.asarray(dst, np.float64)
    order = np.argsort(src)
    s = src[order]
    A = np.zeros((len(dst), len(src)))
    for i, x in enumerate(dst):
        if period:
            ext = np.concatenate([s[-1:] - period, s, s[:1] + period])
            idx = np.concatenate([order[-1:], order, order[:1]])
            x = s[0] + (x - s[0]) % period
        else:
            ext, idx = s, order
            x = min(max(x, s[0]), s[-1])
        j = int(np.searchsorted(ext, x, side="right") - 1)
        j = min(max(j, 0), len(ext) - 2)
        t = (x - ext[j]) / (ext[j + 1] - ext[j])
        if abs(t) < 1e-9:
            A[i, idx[j]] += 1.0
        elif abs(1 - t) < 1e-9:
            A[i, idx[j + 1]] += 1.0
        else:
            A[i, idx[j]] += 1 - t
            A[i, idx[j + 1]] += t
    return A


def kai_grid(H, W):
    lat = np.linspace(-90.0, 90.0, H) if H % 2 == 1 else -90.0 + (np.arange(H) + 0.5) * 180.0 / H
    lon = np.arange(W) * 360.0 / W
    return lat, lon


def cmd_pifit(a):
    F = use_ncore(a.ncore, years(a.clim_years))
    os.makedirs(a.out, exist_ok=True)
    script = os.path.join(os.path.abspath(a.ncore), "scripts", "pi_field_fit.py")
    world = json.loads(json.dumps(F.CORE_E2))
    world.update(structure_preserving=True, conservation=[],
                 energy_exchange={"tau_b_h": 24.0, "band": [6, 24], "init": "equilibrium", "members": a.members})
    tables = os.path.join(a.out, "pi_field_v6.pt")
    if not os.path.exists(os.path.join(a.out, "collect.done")):
        sys.argv = [script, "collect", "--data", a.data, "--out", a.out, "--years", *map(str, years(a.fit_years)),
                    "--stride", str(a.stride), "--paired", "--members", str(a.members),
                    "--world", "core:" + json.dumps(world)] + (["--limit", str(a.limit)] if a.limit else [])
        runpy.run_path(script, run_name="__main__")
        open(os.path.join(a.out, "collect.done"), "w").close()
    if not os.path.exists(tables):
        sys.argv = [script, "fit", "--data", a.data, "--out", a.out, "--tables", tables]
        runpy.run_path(script, run_name="__main__")
    noise = json.load(open(os.path.join(a.out, "fit.json")))["energy_closing_noise"]
    kw = json.loads(json.dumps(F.CORE_E2))
    kw.update(structure_preserving=True, conservation=[],
              energy_exchange={"tau_b_h": 24.0, "band": [6, 24], "init": "zero", "members": a.members},
              pi_field={"tables": os.path.abspath(tables), "evolution": "flow", "noise": noise, "members": a.members})
    spec = "core:" + json.dumps(kw)
    open(os.path.join(a.out, "spec_v6.txt"), "w").write(spec + "\n")
    print(json.dumps(dict(tables=tables, noise=noise, spec=os.path.join(a.out, "spec_v6.txt"))), flush=True)


def ic_schedule(y, stride):
    """The member forecasts' initial days (gnn_fmo.py fore): every stride-th day with 10 days of truth after it, and
    not day 0 of the validation year. Computed here so N-core need not wait for the members."""
    n = np.load(os.path.join(C.DATA, "kaiday", f"{y}.npy"), mmap_mode="r").shape[0]
    ics = np.arange(0, n - 10, stride)
    return ics[ics >= 1] if y == C.VAL_YEAR else ics


def cmd_fore(a):
    import torch
    torch.set_num_threads(a.threads)
    F = use_ncore(a.ncore, years(a.clim_years))
    spec = open(a.spec[1:]).read().strip() if a.spec.startswith("@") else a.spec
    st = np.load(os.path.join(C.BASE, "stats.npz"))
    mean, std, clim = st["mean"].astype(np.float32), st["std"].astype(np.float32), st["clim"]
    H, W = clim.shape[-2:]
    fc = F.Forecaster(a.data, {"core": spec})
    lev = [int(x) for x in fc.levels]
    keep = [lev.index(p) for p in KAI_LEVELS]
    Lv = fc.L
    klat, klon = kai_grid(H, W)
    Alat, Alon = interp_matrix(fc.lat, klat), interp_matrix(fc.lon, klon, period=360.0)
    os.makedirs(C.OUT, exist_ok=True)
    for y in a.years:
        ics = np.load(f"{a.ics_from}_{y}_ics.npy") if a.ics_from else ic_schedule(y, a.ic_stride)
        if a.limit:
            ics = ics[:a.limit]
        path = os.path.join(C.OUT, f"{a.name}_{y}.npy")
        if os.path.exists(path):
            print(json.dumps(dict(year=y, done=path)), flush=True)
            continue
        part = path + ".part.npy"
        if os.path.exists(part):
            out, done = np.load(part, mmap_mode="r+"), np.load(part + ".done.npy")
        else:
            out = np.lib.format.open_memmap(part, "w+", np.float16, (len(ics), 10, len(NAMES), H, W))
            done = np.zeros(len(ics), bool)
        t0 = time.time()
        for b in range(0, len(ics), a.batch):
            r = np.arange(b, min(b + a.batch, len(ics)))
            if done[r].all():
                continue
            dates = [(dt.date(y, 1, 1) + dt.timedelta(int(i))).isoformat() for i in ics[r]]
            x0, tt = fc.initial_state(dates)
            if a.seed >= 0:
                mm = fc.models["core"]
                mm.exchange.generator = torch.Generator().manual_seed(a.seed * 100003 + int(b) + 1000 * y)
                mm.pi.generator = torch.Generator().manual_seed(a.seed * 100003 + int(b) + 1000 * y + 7)
            if a.ensemble:
                fc.pi_warm_start(x0, tt, ensemble=True)
            w = np.asarray(fc.run(x0, tt, days=10, ensemble=a.ensemble)["core"], np.float64)  # [n, 10, 5 Lv + 1, h, w]
            w = np.einsum("ih,ndchw->ndciw", Alat, w)  # to the KAI grid: latitudes, then longitudes
            w = np.einsum("ndciw,jw->ndcij", w, Alon)
            doy = np.minimum(ics[r][:, None] + np.arange(1, 11)[None], len(clim) - 1)
            k = clim[doy].astype(np.float64)  # (n, 10, 67, H, W) physical: the channels N-core has not got
            for v in ("z", "q", "t", "u", "v"):
                src = NC_VARS.index(v)
                for p, li in zip(KAI_LEVELS, keep):
                    k[:, :, NAMES.index(f"{v}{p}")] = w[:, :, src * Lv + li]
            k[:, :, NAMES.index("sp")] = w[:, :, 5 * Lv]
            out[r] = ((k - mean[None, None, :, None, None]) / std[None, None, :, None, None]).astype(np.float16)
            done[r] = True
            out.flush()
            np.save(part + ".done.npy", done)
            print(json.dumps(dict(year=y, done=int(done.sum()), of=len(ics), sec=round(time.time() - t0),
                                  failed=fc.failed)), flush=True)
        if done.all():
            del out
            os.replace(part, path)
            os.remove(part + ".done.npy")
            np.save(os.path.join(C.OUT, f"{a.name}_{y}_ics.npy"), ics)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    for n in ("pifit", "fore"):
        q = sub.add_parser(n)
        q.add_argument("--ncore", required=True, help="the N-core checkout")
        q.add_argument("--data", required=True, help="N-core's daily data (5.625 deg)")
        q.add_argument("--clim-years", nargs="+", default=["1980-2011"], help="its climatology port: training years")
        q.add_argument("--members", type=int, default=4)
        q.add_argument("--threads", type=int, default=8)
        q.add_argument("--limit", type=int, default=0)
    q = sub.choices["pifit"]
    q.add_argument("--out", required=True)
    q.add_argument("--fit-years", nargs="+", default=["2008-2011"])
    q.add_argument("--stride", type=int, default=2)
    q = sub.choices["fore"]
    q.add_argument("--spec", default="core", help="'core' (E2), a world spec 'core:{json}', or @file (pifit's)")
    q.add_argument("--name", default="nc2")
    q.add_argument("--ics-from", default="", help="a world's file prefix: its <prefix>_<year>_ics.npy "
                   "(default: the members' schedule, --ic-stride)")
    q.add_argument("--ic-stride", type=int, default=3, help="as gnn_fmo.py fore --ic-stride")
    q.add_argument("--years", type=int, nargs="+", default=[C.VAL_YEAR, C.TEST_YEAR])
    q.add_argument("--batch", type=int, default=6)
    q.add_argument("--ensemble", action="store_true")
    q.add_argument("--seed", type=int, default=-1)
    a = p.parse_args()
    dict(pifit=cmd_pifit, fore=cmd_fore)[a.cmd](a)


if __name__ == "__main__":
    main()
