"""Butterfly-effect benchmark for the GNN arms (KAI GNN, gnp, gnpS ...) on the daily-mean grid (2026-12-19).

The question: does the model have the atmosphere's butterfly effect, i.e. do tiny initial differences grow fast
enough that predictability is limited whatever the initial accuracy (Lorenz 1969)? Physics-based models do; the
published AI models mostly do not (Selz & Craig 2023 GRL, doi:10.1029/2023GL105747: Pangu-Weather's error growth
is the same for 100 % and 0.1 % of the EDA perturbation, so its DKE lines are only shifted, five orders of magnitude
below ICON at 72 h). This file applies the same tests to our models, plus a reference taken from nature itself.

Tests (all on the test year, ICs every --ic-stride days):

  twin     identical-twin runs: the control from the analysis x0, members from x0 + a delta (the same delta on the day
           before, prev; the core's memory days stay the analysis). delta = alpha * (x_r1 - x_r2) / sqrt 2, two random
           days of the training years within +-15 days of the IC's season (z-scores: a balanced, realistic structure
           whose size is the climatological spread, so alpha is the fraction of the saturation level). Kinds:
             full   the whole delta;   small  only zonal wavenumbers k >= --small-k, rescaled to the full delta's norm
           (the "butterfly": a small-scale error that must cascade upscale). alpha = 0 runs the control again
           (the numerical noise floor; Selz & Craig saw CPU vs GPU differences in some AI models).
           Diagnostics per lead 0..L: DKE on 300 hPa (0.5 <(du)^2 + (dv)^2>, area weighted, m^2/s^2), the same per
           zonal wavenumber group, z500 and t850 difference variance, the 65-channel z-score difference norm, and
           the perfect-model ACC of z500 (member vs control anomalies).
  analog   nature's reference (Lorenz 1969 analogues): for each IC the closest day of the training years (z500
           anomaly, 20-90N, +-30 days of season); nature's divergence d(t) = |truth(j+t) - truth(a+t)| and the model's
           divergence when it starts from both days. Same amplitude, same diagnostics: does the model separate two
           close states as fast as the atmosphere did?

Benchmark numbers (report, gnn_bfly_report.py):
  growth rate  lambda(t) = d ln DKE / dt per day, and the doubling time ln 2 / lambda on day 0-1, 1-2, ...
  butterfly index BI(t) = 1 - ln(D_s(t)/D_b(t)) / ln(D_s(0)/D_b(0)) for the smallest (s) and largest (b) alpha:
           0 = the lines stay parallel (no memory of amplitude is lost: unlimited predictability, the AI failure),
           1 = the small perturbation has caught up with the large one (a finite intrinsic limit, the butterfly).
  amplitude dependence of the early growth: lambda(0-1 d) for each alpha (a chaotic multi-scale flow grows FASTER
           from smaller errors; a single-scale linear model grows at the same rate)
  upscale cascade: the wavenumber of the DKE peak (and the large-scale share k0-3) per lead for kind "small"
  saturation: DKE(t) / DKE of two random states (1 = no information left)
  nature vs model (analog): ratio of the model's to nature's divergence growth over 1, 3, 5 days

    python gnn_bfly.py twin   --tag gnn_ro --name bfly_gnn_ro
    python gnn_bfly.py analog --tag gnn_ro --name bfly_gnn_ro
    python gnn_bfly_report.py --names bfly_gnn_ro bfly_gnpS

Outputs in GNN_OUT: <name>_twin.npz, <name>_analog.npz (resumable per IC: <name>_<test>.part.npz)."""

import argparse
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gnn_hot as gh  # noqa: E402  (every arm: gnn, gnn_ro, gnif, gnp, gnph; the arm's own core)

gt = gh.gt
R, C = gt.R, gt.C
from gnn_tend import OUT, S65, TISR, days, hist_of  # noqa: E402
from pgcfm import contract  # noqa: E402

CH = contract.CHANNEL_INDEX
U300, V300, Z500, T850 = CH["u300"], CH["v300"], CH["z500"], CH["t850"]
GROUPS = [(0, 0), (1, 3), (4, 8), (9, 16), (17, 32), (33, 10 ** 6)]  # the last group runs to the Nyquist k


def load_model(S, tag):
    ck = torch.load(os.path.join(OUT, f"{tag}.pt"), map_location="cpu", weights_only=False)
    m = gt.make_model(S, ck["arm"])
    m.load_state_dict(ck["state"], strict=True)
    m.eval()
    return m


class Diag:
    """Differences of two sets of fields in physical units -> the benchmark's diagnostics per lead."""

    def __init__(self, S):
        dev = gt.DEV  # the forecasts' device (GNN_DEVICE)
        self.std = torch.as_tensor(S.std + R.EPS, dtype=torch.float32, device=dev)
        self.mean = torch.as_tensor(S.mean, dtype=torch.float32, device=dev)
        w = np.cos(np.deg2rad(S.lat))
        self.w = torch.as_tensor(w / w.mean(), dtype=torch.float32, device=dev)[:, None]
        self.nh = torch.as_tensor(S.lat >= 20, device=dev)
        nk = len(S.lon) // 2 + 1
        self.groups = [(a, min(b, nk - 1)) for a, b in GROUPS if a <= nk - 1]
        mk = torch.full((nk,), 2.0)
        mk[0] = 1.0
        if len(S.lon) % 2 == 0:
            mk[-1] = 1.0
        self.mk = (mk / len(S.lon) ** 2).to(dev)  # Parseval: sum_k mk |F_k|^2 = mean over longitudes of f^2

    def phys(self, z, c):
        return z[..., c, :, :] * self.std[c] + self.mean[c]

    def __call__(self, za, zb, clim_z500=None):
        """za, zb: (B, T, 67, H, W) z-scores. Returns dict of (B, T) (and (B, T, G) for the spectrum)."""
        za, zb = za.to(self.w.device).float(), zb.to(self.w.device).float()
        if clim_z500 is not None:
            clim_z500 = clim_z500.to(self.w.device)
        out = {}
        du = self.phys(za, U300) - self.phys(zb, U300)
        dv = self.phys(za, V300) - self.phys(zb, V300)
        out["dke"] = 0.5 * ((du ** 2 + dv ** 2) * self.w).mean((-2, -1))
        P = lambda f: (torch.fft.rfft(f, dim=-1).abs() ** 2 * self.mk).mul(self.w).mean(-2)  # noqa: E731  (B,T,nk)
        sp = 0.5 * (P(du) + P(dv))
        out["dke_k"] = torch.stack([sp[..., a:b + 1].sum(-1) for a, b in self.groups], -1)
        out["dke_kfull"] = sp
        for nm, c in (("z500", Z500), ("t850", T850)):
            d = self.phys(za, c) - self.phys(zb, c)
            out[f"var_{nm}"] = (d ** 2 * self.w).mean((-2, -1))
        out["var_z500_nh"] = ((self.phys(za, Z500) - self.phys(zb, Z500))[..., self.nh, :] ** 2
                              * self.w[self.nh]).mean((-2, -1)) / self.w[self.nh].mean()
        out["znorm65"] = ((za[:, :, S65] - zb[:, :, S65]) ** 2 * self.w).mean((-3, -2, -1))
        if clim_z500 is not None:  # perfect-model ACC of z500: member (a) vs control (b) anomalies
            pa, pb = self.phys(za, Z500) - clim_z500, self.phys(zb, Z500) - clim_z500
            out["pm_acc_z500"] = (pa * pb * self.w).sum((-2, -1)) / torch.sqrt(
                (pa ** 2 * self.w).sum((-2, -1)) * (pb ** 2 * self.w).sum((-2, -1)) + 1e-30)
        return {k: v.float().cpu().numpy() for k, v in out.items()}


def season_days(S, years, j, half, rng, n):
    """n random (year, day) of the training years within +-half days of the day of year j."""
    out = []
    for _ in range(n):
        y = years[rng.integers(len(years))]
        ny = len(S.z[y])
        d = int(np.clip(j + rng.integers(-half, half + 1), 0, ny - 1))
        out.append((y, d))
    return out


def highpass(d, k0):
    """Zonal wavenumbers >= k0 of d (..., H, W), rescaled to d's norm."""
    F = torch.fft.rfft(d, dim=-1)
    F[..., :k0] = 0
    h = torch.fft.irfft(F, n=d.shape[-1], dim=-1)
    return h * (d.norm() / (h.norm() + 1e-30))


def rollout(m, z, j, delta, L):
    """Forecasts (B, L+1, 67, H, W) of the ICs j (one day, repeated) with deltas (B, 67, H, W) added to the IC and
    to the day before; lead 0 = the (perturbed) IC."""
    B = delta.shape[0]
    jj = np.full(B, j)
    x0 = z[jj] + delta
    prev = z[np.maximum(jj - 1, 0)] + delta
    tis = torch.stack([z[j + 1:j + 1 + L][:, TISR]] * B)
    hist = hist_of(z, jj, m.mem) if m.mem else None
    with torch.no_grad():
        y = m.rollout(x0, days(jj), L, tis, prev, hist)
    return torch.cat([x0[:, None], y.float()], 1)


def clim_z(S, j, L):
    nc_ = len(S.clim) - 1
    return torch.as_tensor(np.stack([S.clim[min(j + k, nc_), Z500] for k in range(L + 1)]), dtype=torch.float32)


def twin(a):
    torch.set_num_threads(a.threads)
    TY, TR = C.TEST_YEAR, list(C.TRAIN_YEARS)
    S = gt.setup(TR + [TY])
    m = load_model(S, a.tag)
    D = Diag(S)
    z = S.z[TY]
    L = a.leads
    ics = np.arange(max(m.mem, 1), len(z) - L - 1, a.ic_stride)[:a.max_ics]
    alphas = [float(x) for x in a.alphas]
    kinds = a.kinds
    part = os.path.join(OUT, f"{a.name}_twin.part.npz")
    res = dict(np.load(part, allow_pickle=True)) if os.path.exists(part) else {}
    done = set(res.get("ics_done", np.array([], int)).tolist())
    acc = {k: list(v) for k, v in res.items() if k != "ics_done"}
    rng = np.random.default_rng(a.seed)
    i65 = torch.tensor(S65)
    labels = [("control", 0.0, -1)] + ([("full", 0.0, 0)] if a.noise_floor else [])
    labels += [(kind, al, mi) for kind in kinds for al in alphas for mi in range(a.members)]
    t0 = time.time()
    for i, j in enumerate(ics):
        pairs = season_days(S, TR, int(j), 15, rng, 2 * a.members)  # drawn for every IC: the same deltas on resume
        if int(j) in done:
            continue
        base = []
        for mi in range(a.members):
            (y1, d1), (y2, d2) = pairs[2 * mi], pairs[2 * mi + 1]
            d = torch.zeros_like(z[0])
            d[i65] = (S.z[y1][d1][i65] - S.z[y2][d2][i65]) / np.sqrt(2.0)
            base.append(d)
        deltas = [torch.zeros_like(z[0])] * (2 if a.noise_floor else 1)
        for kind in kinds:
            for al in alphas:
                for d in base:
                    deltas.append(al * (d if kind == "full" else highpass(d, a.small_k)))
        Y = []
        for s in range(0, len(deltas), a.batch):
            Y.append(rollout(m, z, int(j), torch.stack(deltas[s:s + a.batch]), L))
        Y = torch.cat(Y)
        ctrl = Y[:1].expand_as(Y[1:])
        dg = D(Y[1:], ctrl, clim_z(S, int(j), L))
        truth = torch.stack([z[int(j) + k] for k in range(L + 1)])[None]
        de = D(Y[:1], truth)  # the control's real error, for comparison
        for k, v in dg.items():
            acc.setdefault(k, []).append(v)
        for k, v in de.items():
            acc.setdefault(f"err_{k}", []).append(v)
        done.add(int(j))
        if (i + 1) % a.save_every == 0 or i == len(ics) - 1:
            np.savez(part, ics_done=np.array(sorted(done)), **{k: np.stack(v) for k, v in acc.items()})
        print(json.dumps(dict(ic=int(j), n=len(done), of=len(ics), sec=round(time.time() - t0))), flush=True)
    lab = np.array([f"{k}|{al:g}|{mi}" for k, al, mi in labels[1:]])
    np.savez(os.path.join(OUT, f"{a.name}_twin.npz"), labels=lab, ics=np.array(sorted(done)),
             tag=a.tag, leads=L, groups=np.array(D.groups), **{k: np.stack(v) for k, v in acc.items()})
    sat = saturation(S, TR, D, rng)
    with open(os.path.join(OUT, f"{a.name}_sat.json"), "w") as f:
        json.dump(sat, f)
    if os.path.exists(part):
        os.remove(part)
    print("twin done", a.name, round(time.time() - t0), "s", flush=True)


def saturation(S, TR, D, rng, n=200):
    """The diagnostics of two random states of the same season (the level of no information left)."""
    out = {}
    for _ in range(n // 20):
        ab = [season_days(S, TR, int(rng.integers(0, 360)), 15, rng, 2) for _ in range(20)]
        za = torch.stack([S.z[y][d] for (y, d), _ in ab])[:, None]
        zb = torch.stack([S.z[y][d] for _, (y, d) in ab])[:, None]
        for k, v in D(za, zb).items():
            out.setdefault(k, []).append(v)
    return {k: np.concatenate(v).mean(0)[0].tolist() for k, v in out.items()}


def analog(a):
    torch.set_num_threads(a.threads)
    TY, TR = C.TEST_YEAR, list(C.TRAIN_YEARS)
    S = gt.setup(TR + [TY])
    m = load_model(S, a.tag) if a.tag else None
    D = Diag(S)
    L = a.leads
    z = S.z[TY]
    mem = m.mem if m is not None else 0
    nh = S.lat >= 20
    w = np.cos(np.deg2rad(S.lat[nh]))[:, None]
    nc_ = len(S.clim) - 1

    def anom(y, d):
        zz = S.z[y][d][Z500].cpu().numpy() * (S.std[Z500] + R.EPS) + S.mean[Z500]
        return (zz - S.clim[min(d, nc_), Z500])[nh]

    lib = {y: np.stack([anom(y, d) for d in range(len(S.z[y]))]) for y in TR}
    ics = np.arange(max(mem, 1), len(z) - L - 1, a.ic_stride)[:a.max_ics]
    acc, rows = {}, []
    t0 = time.time()
    for j in ics:
        x = anom(TY, int(j))
        best = (np.inf, None, None)
        for y in TR:
            n = len(S.z[y]) - L - 1
            lo, hi = max(int(j) - 30, mem, 1), min(int(j) + 30, n)
            if hi <= lo:
                continue
            dist = np.sqrt(((lib[y][lo:hi] - x) ** 2 * w).sum((-2, -1)) / (w.sum() * x.shape[-1]))
            k = int(dist.argmin())
            if dist[k] < best[0]:
                best = (float(dist[k]), y, lo + k)
        _, ya, da = best
        tn = torch.stack([z[int(j) + k] for k in range(L + 1)])[None]
        ta = torch.stack([S.z[ya][da + k] for k in range(L + 1)])[None]
        for k, v in D(tn, ta).items():
            acc.setdefault(f"nat_{k}", []).append(v)
        if m is not None:
            fj = rollout(m, z, int(j), torch.zeros_like(z[0])[None], L)
            fa = rollout(m, S.z[ya], da, torch.zeros_like(z[0])[None], L)
            for k, v in D(fj, fa).items():
                acc.setdefault(f"mod_{k}", []).append(v)
        rows.append((int(j), ya, da, best[0]))
        print(json.dumps(dict(ic=int(j), analog=[ya, da], rms_z500=round(best[0], 1),
                              sec=round(time.time() - t0))), flush=True)
    np.savez(os.path.join(OUT, f"{a.name}_analog.npz"), rows=np.array(rows, dtype=np.float64), leads=L,
             tag=a.tag or "", groups=np.array(D.groups), **{k: np.concatenate(v) for k, v in acc.items()})
    print("analog done", a.name, round(time.time() - t0), "s", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["twin", "analog"])
    p.add_argument("--tag", help="checkpoint in GNN_OUT (analog: empty = nature only)")
    p.add_argument("--name", required=True)
    p.add_argument("--leads", type=int, default=10)
    p.add_argument("--ic-stride", type=int, default=15)
    p.add_argument("--max-ics", type=int, default=1000)
    p.add_argument("--alphas", nargs="+", default=["0.1", "0.01", "0.001", "0.0001"],
                   help="fractions of the climatological spread (0.1 ~ today's analysis error of z500)")
    p.add_argument("--kinds", nargs="+", default=["full", "small"], choices=["full", "small"])
    p.add_argument("--small-k", type=int, default=9)
    p.add_argument("--members", type=int, default=2)
    p.add_argument("--no-noise-floor", dest="noise_floor", action="store_false")
    p.add_argument("--batch", type=int, default=9)
    p.add_argument("--save-every", type=int, default=2)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--threads", type=int, default=4)
    a = p.parse_args()
    {"twin": twin, "analog": analog}[a.cmd](a)


if __name__ == "__main__":
    main()
