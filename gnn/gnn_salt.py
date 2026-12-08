"""The model's one-day error as TRANSPORT by a random vector field (the owner, 2026-12-08 13:27 KST, with Crisan, Holm
& Korn, arXiv 2205.04560 "Hasselmann's paradigm for stochastic climate modelling based on stochastic Lie
transport", and Hasselmann 1976): "기존의 flow matching이 vector field로 생성한 거면 우리는 vector field 자체를 생성".

SALT puts the noise into the transport velocity, not into the state:

    dx = u dt + sum_i xi_i(x) o dW_i          the path of a fluid parcel            (their eq. 8)
    dq + (dx . grad) q = ...                  every advected quantity follows it

so one day of noise is a displacement field xi(x) and the state's change is the Lie derivative  -(xi . grad) q:
state-dependent (multiplicative), large where the gradients are (jets, fronts, troughs), a few hundred smooth
coefficients instead of a field of 65 x 2048 numbers. Here, for the daily step of gnpS:

    x(t+1) = gnpS(x(t)) - (xi . grad) gnpS(x(t)),      xi = k x grad(psi) + grad(chi),
    psi, chi = real spherical harmonics of degree 1..L (a FIXED basis: nothing fitted to the training days),
    one xi per group of levels (--groups 1: barotropic; 3: stratosphere / upper / lower troposphere; 12: per level)

    diag    how much of the true one-day error  r = truth(d+1) - gnpS(truth(d))  is such a transport: per day the
            least-squares xi (optical flow in the basis; equations weighted by area, channels by their error's sd),
            the explained share of the error (all channels, z500, zonal wavenumbers 0-3), the same with the error
            of ANOTHER day (the share a fit of that many coefficients explains by chance), on a training year and
            on the validation year (the EOF coordinates of the error failed there); the day-to-day correlation of
            the fitted xi (Hasselmann: the slow part integrates the fast noise -> red). Stores the coefficients.

    python gnn_salt.py diag --years 2015 2016 --lmax 10 --groups 3
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch
from scipy.special import lpmv

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gnn_cfg as C  # noqa: E402
import gnn_tend as gt  # noqa: E402
import gnn_fms as FMS  # noqa: E402
from gnn_tend import OUT, S65  # noqa: E402

NLEV = 12  # z, q, t, u, v on 12 levels (50 .. 1000 hPa), then t2m, sp, tcwv, msl, skt
GROUPS = {1: [list(range(NLEV))], 3: [[0, 1], [2, 3, 4, 5], [6, 7, 8, 9, 10, 11]], 12: [[i] for i in range(NLEV)]}


def channel_groups(g):
    """The 65 state channels of every level group (the surface channels go with the lowest group)."""
    out = []
    for lv in GROUPS[g]:
        ch = [v * NLEV + k for v in range(5) for k in lv]
        if NLEV - 1 in lv:
            ch += list(range(60, 65))
        out.append(ch)
    return out


class Basis:
    """xi = (east, north) in radians of arc per day on the grid for every coefficient: (n, H, W) each."""

    def __init__(self, lat_deg, nlon, lmax):
        phi, lam = np.deg2rad(np.asarray(lat_deg, np.float64)), 2 * np.pi * np.arange(nlon) / nlon
        self.cos = np.cos(phi)
        w = self.cos / self.cos.mean()

        def Y(ph):
            f, fl = [], []
            for l in range(1, lmax + 1):
                for m in range(0, l + 1):
                    P = lpmv(m, l, np.sin(ph))[:, None]
                    f.append(P * np.cos(m * lam)[None])
                    fl.append(-m * P * np.sin(m * lam)[None])
                    if m:
                        f.append(P * np.sin(m * lam)[None])
                        fl.append(m * P * np.cos(m * lam)[None])
            return np.stack(f), np.stack(fl)

        h = 1e-4
        f, fl = Y(phi)
        fp = (Y(phi + h)[0] - Y(phi - h)[0]) / (2 * h)
        nrm = np.sqrt((f ** 2 * w[None, :, None]).mean((1, 2)))[:, None, None]
        f, fl, fp = f / nrm, fl / nrm, fp / nrm
        ic = 1.0 / self.cos[None, :, None]
        # psi: (-d_phi psi, d_lam psi / cos), chi: (d_lam chi / cos, d_phi chi)
        self.e = torch.as_tensor(np.concatenate([-fp, fl * ic]), dtype=torch.float32)
        self.n_ = torch.as_tensor(np.concatenate([fl * ic, fp]), dtype=torch.float32)
        self.n = len(self.e)
        self.w = torch.as_tensor(w, dtype=torch.float32).view(1, -1, 1)
        self.icos = torch.as_tensor(1.0 / self.cos, dtype=torch.float32).view(1, 1, -1, 1)
        self.dphi = float(phi[1] - phi[0])
        self.nlon = nlon

    def grad(self, q):
        """(.., H, W) -> the gradient's east and north components per radian of arc."""
        k = torch.arange(self.nlon // 2 + 1, dtype=torch.float32)
        c = torch.fft.rfft(q, dim=-1) * (1j * k)
        c[..., -1] = 0
        ql = torch.fft.irfft(c, n=self.nlon, dim=-1) * self.icos.view(-1, 1)
        qp = torch.gradient(q, spacing=self.dphi, dim=-2, edge_order=1)[0]
        return ql, qp

    def xi(self, a):
        """Coefficients (.., n) -> the field's east and north components (.., H, W)."""
        return torch.einsum("...n,nhw->...hw", a, self.e), torch.einsum("...n,nhw->...hw", a, self.n_)

    def transport(self, q, xe, xn):
        """-(xi . grad) q for q (b, c, H, W) and xi (b, H, W) or (b, c, H, W)."""
        ql, qp = self.grad(q)
        if xe.dim() == 3:
            xe, xn = xe[:, None], xn[:, None]
        return -(xe * ql + xn * qp)

    def warp(self, q, xe, xn, cap=1.5):
        """The field carried along the displacement, q'(p) = q(p - xi(p)), minus q: the finite form of the transport
        (Catmull-Rom cubic interpolation; periodic in longitude, the edge rows held). q (b, c, H, W), xi (b, H, W).
        The explicit term -(xi . grad) q of `transport` diverges in the rollout after 5 days (measured 2026-12-08:
        at the rows next to the poles a displacement of 100 km is 3 grid cells, far outside the linear term's
        validity); a displacement only moves what is there. The shift is tapered poleward of 75 degrees and capped
        at `cap` grid cells."""
        b, c, H, W = q.shape
        tp = (torch.as_tensor(self.cos, dtype=torch.float32) / np.cos(np.deg2rad(75.0))).clamp(max=1.0).view(1, -1, 1)
        x = torch.arange(W, dtype=torch.float32).view(1, 1, W) - (xe * tp * self.icos.view(1, -1, 1) / (2 * np.pi / W)).clamp(-cap, cap)
        y = torch.arange(H, dtype=torch.float32).view(1, H, 1) - (xn * tp / self.dphi).clamp(-cap, cap)
        x0, y0 = x.floor(), y.floor()

        def wts(t):
            return ((-t ** 3 + 2 * t ** 2 - t) / 2, (3 * t ** 3 - 5 * t ** 2 + 2) / 2,
                    (-3 * t ** 3 + 4 * t ** 2 + t) / 2, (t ** 3 - t ** 2) / 2)

        wx, wy = wts(x - x0), wts(y - y0)
        qf, out = q.flatten(2), 0
        for a_ in range(4):
            iy = (y0.long() + a_ - 1).clamp(0, H - 1)
            for b_ in range(4):
                ix = (x0.long() + b_ - 1) % W
                idx = (iy * W + ix).flatten(1)[:, None].expand(b, c, H * W)
                out = out + (wy[a_] * wx[b_]).flatten(1)[:, None] * qf.gather(2, idx)
        return out.view(b, c, H, W) - q

    def fit(self, q, r, ridge):
        """The least-squares coefficients of one day: q, r (c, H, W) -> a (n,), the explained share."""
        ql, qp = self.grad(q)
        w = self.w
        S11, S12, S22 = (ql * ql).sum(0) * w[0], (ql * qp).sum(0) * w[0], (qp * qp).sum(0) * w[0]
        b1, b2 = (ql * r).sum(0) * w[0], (qp * r).sum(0) * w[0]
        E, N = self.e.flatten(1), self.n_.flatten(1)  # (n, P)
        G = (E * S11.flatten()) @ E.T + (E * S12.flatten()) @ N.T + (N * S12.flatten()) @ E.T + (N * S22.flatten()) @ N.T
        b = -(E @ b1.flatten() + N @ b2.flatten())
        G = G + ridge * torch.trace(G) / self.n * torch.eye(self.n)
        return torch.linalg.solve(G.double(), b.double()).float()


class XiLib:
    """Transport noise for the members: a fitted displacement field of a training day of the same season, the SAME
    run of days along the rollout (xi of day d0 + k at lead k: the fitted fields are red, lag-1 correlation ~0.3,
    while the error fields are white) unless white=True; the state's change is -(xi . grad) of the member's own
    prediction. add > 0: plus `add` times a true error field of another training day (gnn_fms.Lib)."""

    def __init__(self, S, tag, lmax, groups, scale, window, seed, white=False, add=0.0):
        self.B, self.cg = Basis(S.lat, len(S.lon), lmax), channel_groups(groups)
        self.A = [np.load(os.path.join(OUT, f"salt_xi_{tag}_L{lmax}_g{groups}_{y}.npy")) for y in C.TRAIN_YEARS]
        self.scale, self.w, self.white, self.rng = scale, window, white, np.random.default_rng(seed)
        self.lib = FMS.Lib(tag, window, seed + 1) if add > 0 else None
        self.add, self.year, self.k, self.linear = add, None, 0, False

    def start(self, day):
        """A rollout begins from the days `day` (one entry per member)."""
        self.k, self.src = 0, []
        for d in np.asarray(day):
            y = int(self.rng.integers(len(self.A)))
            n = len(self.A[y])
            self.src.append((y, int(np.clip(d - 1 + self.rng.integers(-self.w, self.w + 1), 0, n - 1))))

    def __call__(self, x, day, pred, anti=False):
        """anti: `start` was given every second member; the members 2i, 2i + 1 are carried by +xi, -xi (each its
        own prediction) and get +-the same error field."""
        a = []
        for (y, i0) in self.src:
            n = len(self.A[y])
            i = int(self.rng.integers(n)) if self.white and self.k else min(i0 + self.k, n - 1)
            a.append(self.A[y][i])
        a = torch.from_numpy(np.stack(a)) * self.scale  # (b, groups, n)
        if anti:
            a = torch.stack([a, -a], 1).flatten(0, 1)
        q = pred[:, S65]
        r = torch.zeros_like(q)
        for g, ch in enumerate(self.cg):
            r[:, ch] = (self.B.transport if self.linear else self.B.warp)(q[:, ch], *self.B.xi(a[:, g]))
        if self.lib is not None:
            e = self.lib(x[::2], np.asarray(day)[::2]) if anti else self.lib(x, day)
            r = r + self.add * (torch.stack([e, -e], 1).flatten(0, 1) if anti else e)
        self.k += 1
        return r


def k03(x):
    c = torch.fft.rfft(x, dim=-1)
    c[..., 4:] = 0
    return torch.fft.irfft(c, n=x.shape[-1], dim=-1)


def cmd_diag(a):
    torch.set_num_threads(a.threads)
    S = gt.setup(sorted(set(a.years)))
    B = Basis(S.lat, len(S.lon), a.lmax)
    cg = channel_groups(a.groups)
    sd = None
    for y in a.years:
        res, z, t0 = np.load(FMS.res_path(a.tag, y), mmap_mode="r"), S.z[y], time.time()
        idx = np.arange(1, len(res) - 1, a.stride)
        r = torch.from_numpy(np.asarray(res[idx], np.float32))
        pred = z[idx + 1].float().cpu()[:, S65] - r
        if sd is None:  # channel weights: the error's sd of the first year given
            sd = r.pow(2).mean((0, 2, 3)).sqrt().view(1, 65, 1, 1)
        rn, qn = r / sd, pred / sd
        w = B.w
        sh = len(idx) // 2  # the control: the error of a day half a year away
        A = torch.zeros(len(idx), len(cg), B.n)
        tot = dict(all=[0, 0, 0], z500=[0, 0, 0], k03=[0, 0, 0])
        for i in range(len(idx)):
            fit, ctl = torch.zeros(65, *rn.shape[-2:]), torch.zeros(65, *rn.shape[-2:])
            for g, ch in enumerate(cg):
                A[i, g] = B.fit(qn[i, ch], rn[i, ch], a.ridge)
                fit[ch] = B.transport(qn[i:i + 1, ch], *B.xi(A[i:i + 1, g]))[0]
                ac = B.fit(qn[i, ch], rn[(i + sh) % len(idx), ch], a.ridge)
                ctl[ch] = B.transport(qn[i:i + 1, ch], *B.xi(ac[None]))[0]
            rc = rn[(i + sh) % len(idx)]
            for key, f in (("all", lambda v: v), ("z500", lambda v: v[6:7]), ("k03", k03)):
                tot[key][0] += float((f(rn[i]) ** 2 * w).sum())
                tot[key][1] += float((f(rn[i] - fit) ** 2 * w).sum())
                tot[key][2] += float((f(rc - ctl) ** 2 * w).sum() / (f(rc) ** 2 * w).sum() * (f(rn[i]) ** 2 * w).sum())
        expl = {k: round(1 - v[1] / v[0], 4) for k, v in tot.items()}
        ctrl = {k: round(1 - v[2] / v[0], 4) for k, v in tot.items()}
        # the fitted field: its size (rms displacement, km) and its day-to-day correlation (stride 1 only)
        xe, xn = B.xi(A)
        km = float(((xe ** 2 + xn ** 2) * w).mean().sqrt()) * 6371.0
        lag = None
        if a.stride == 1:
            v = A.flatten(1)
            v = v - v.mean(0)
            lag = [round(float((v[k:] * v[:-k]).sum() / (v ** 2).sum()), 3) for k in (1, 2, 3, 5)]
            rr = (rn - rn.mean(0)).flatten(1)
            lagr = [round(float((rr[k:] * rr[:-k]).sum() / (rr ** 2).sum()), 3) for k in (1, 2, 3, 5)]
        np.save(os.path.join(OUT, f"salt_xi_{a.tag}_L{a.lmax}_g{a.groups}_{y}.npy"), A.numpy())
        print(json.dumps(dict(year=y, days=len(idx), lmax=a.lmax, groups=a.groups, coefs=B.n * len(cg),
                              explained=expl, by_chance=ctrl, rms_km=round(km, 1), xi_lag_corr=lag,
                              err_lag_corr=lagr if lag else None, sec=round(time.time() - t0))), flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["diag"])
    p.add_argument("--tag", default="gnpS")
    p.add_argument("--years", type=int, nargs="+", default=[2015, C.VAL_YEAR])
    p.add_argument("--lmax", type=int, default=10)
    p.add_argument("--groups", type=int, default=3, choices=sorted(GROUPS))
    p.add_argument("--ridge", type=float, default=1e-3)
    p.add_argument("--stride", type=int, default=1)
    p.add_argument("--threads", type=int, default=1)
    a = p.parse_args()
    cmd_diag(a)


if __name__ == "__main__":
    main()
