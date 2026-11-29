"""Two tracks with the em structure of information geometry (owner 2026-11-27 15:04 KST, with Amari, "Information
Geometry and Its Applications": "latent = m-connection, physics = e-connection, reconciled with your two tracks").
The model classes of the 5.625 deg experiments, general in the number of U-Net levels and in the grid.

Two tracks: the latent of the GNN stays a free feature space and a PHYSICAL state runs next to it on the full grid:
the frozen memory core's day from x, which the latent reads and corrects at the stations of the U-Net's way up.

    station            latent reads (before its blocks)          latent writes (after its blocks)
    bottom  L(n-1)     the track's change so far                 a correction of the track's state
    refine  L(n-2)..1  "                                         "
    refine  L0         "                                         its own forecast o (the head) -> the mix
    (3 levels at 5.625 deg: A = L2 8x16, B = L1 16x32, C = L0; 4 levels at 1.5 deg: L3 16x30 ... L0 121x240)

    gnx    free-form exchange (the control): reads R_l d (block mean), writes x <- y + s I(C_l(h_l)), output
           o + g (y - o) with g = clamp_in(g0 + head(h)) as gng.
    gnem   the em structure. The track's belief about the state is Gaussian per node and channel, kept in the
           natural (e-affine) coordinates: precision 1/v and precision x mean; the latent holds expectation
           (m-affine) coordinates.
             physics             mean by the core; variance v <- v + q (q: per channel, learned)
             m-projection        the latent READS the moments of the track's belief pooled to its level: the mean
             (physics -> latent) R_l d, the sub-cell spread sqrt(R_l d^2 - (R_l d)^2) (what the block mean loses)
                                 and the belief's own spread sqrt(R_l v). Pooling is exactly the m-projection onto
                                 the level's family (moment matching).
             e-projection        the latent WRITES in natural coordinates: an innovation C_l(h_l) with its own
             (latent -> physics) precision lam_l = exp(L_l(h_l)); precisions add, so
                                 K = v_l lam_l / (1 + v_l lam_l),  x <- y + s I(K C_l),  v <- v (1 - I(K))
             output              the e-mixture of the track (variance v) and the GNN's own forecast o (precision
                                 lam_0 = exp(L_0(h))): o + g (y - o), g = 1 / (1 + v lam_0).
    gnv    gnem with the latent itself as a DISTRIBUTION. At every station a latent variable z (32 per node):
             prior          p(z; theta) = N(a_p, 1/lam_p), theta from the track's moments (the physics' family)
             e-projection   q(z | x): natural parameters added, lam_q = lam_p + lam_e, lam_q mu = lam_p a_p +
                            lam_e a_e (a_e, lam_e from the GNN's features: the data term)
             m-projection   KL(q || p) in the loss (weight --beta)
           z is sampled in training (mean in evaluation) and enters the latent through a zero-initialized linear.
    gni    gnv with the latent -> physics direction as the INVERSE of the physics -> latent one (owner 16:02 KST:
           "an inverse tendency core through the inverse of the e-connection fitted to this latent"). At the
           stations with a write the latent variable is the pooled tendency itself in the latent's coordinates,
           z = W r (W: 65 x 65, starts at the identity):
             prior          N(W r, 1/lam_p), lam_p from the track's moments
             e-projection   the data term is an innovation on the prior's mean with precision lam_e:
                            mu_q = W r + K de, K = lam_e / (lam_p + lam_e); KL(q || p) in the loss as gnv
             inverse        the track's correction = W^-1 (mu_q - W r) = W^-1 (K de): what the latent moved, read
                            back as a tendency; variance v <- v (1 - diag(W^-1 K W))
           No separate write networks. The frozen core is untouched and not called again on the corrected state.

The trained arms of this repository are the combinations of gnn_cmb.py (gnf, gnvf, gnif), which use these stations.
"""

import os
import sys

import torch
import torch.nn.functional as F
from torch import nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gnn_tend as gt  # noqa: E402  (sets up the repository paths and the trainer's conventions)
from gnn_tend import OUT, S65  # noqa: E402

EARMS = {"gnx": dict(em=False, lat=False), "gnem": dict(em=True, lat=False), "gnv": dict(em=True, lat=True),
         "gni": dict(em=True, lat=True, inv=True)}
LV = range(4)  # the names of the stations' parts, for up to 4 levels
ENEW = tuple(f"{n}{i}" for n in ("rd", "adv", "prec", "enc", "pri", "prl") for i in LV) + ("gate_head",)
EGATE = ("g.g0", "g.logq") + tuple(f"g.W{i}" for i in LV)  # mixing weights and gni's maps: gate's rate, no decay
ECAL = ("g.kappa", "g.loggam")  # the likelihood's scale and the day-to-day growth: calibration only
G0 = "g0.json"


def upf(f, H, W):
    """(B, C, h, w) -> (B, C, H, W): bilinear, periodic in longitude (W a multiple of w), the coarse cell centres
    where the pooling put them. For H = k h, W = k w this is the factor-k interpolation of the 5.625 deg code."""
    h, w = f.shape[-2:]
    if (h, w) == (H, W):
        return f
    k = W // w
    assert W == k * w, (W, w)
    fp = torch.cat([f[..., -1:], f, f[..., :1]], -1)
    return F.interpolate(fp, size=(H, (w + 2) * k), mode="bilinear", align_corners=False)[..., k:-k]


class Track:
    """The physical track of one forward call (one day): the state, the core's day, the belief's variance."""

    def __init__(self, model, x, doy, tisr_next):
        self.m, self.g, self.x0, self.x, self.doy, self.tisr = model, model.g, x, x, doy, tisr_next
        self.i, self.y, self.v, self.prec, self.kl, self.post = 0, None, None, None, [], None

    def nodes_at(self, f, level):
        return self.g.restrict(self.m.nodes(f), level)

    def read(self, level, h):
        m, g = self.m, self.g
        if self.i == 0:  # the core's own day at the first station (the very call of gng)
            with torch.set_grad_enabled(m.core_grad and torch.is_grad_enabled()):
                self.y = m._core[0](self.x, self.doy, self.tisr)
            if g.em:
                self.v = g.logq[0].exp().view(1, -1, 1, 1).expand(self.x.shape[0], -1, m.H, m.W)
        else:  # no physics between the stations: the state as the last station left it
            self.y = self.x
        self.i += 1
        self.post = None
        if g.ablate:
            return None
        d = m.nodes(((self.y - self.x0) / m.s)[:, S65])  # the change so far
        r1 = g.restrict(d, level)
        if not g.em:
            return getattr(g, f"rd{level}")(r1)
        r2 = (g.restrict(d * d, level) - r1 * r1).clamp_min(0).add(1e-8).sqrt()
        sv = self.nodes_at(self.v, level).sqrt()
        if g.nomom:
            r2, sv = torch.zeros_like(r2), torch.zeros_like(sv)
        f = torch.cat([r1, r2, sv], -1)
        if not g.lat:
            return getattr(g, f"rd{level}")(f)
        if g.inv and level:
            # gni: the latent variable is the pooled tendency in the latent's own coordinates, z = W r (W invertible;
            # for a Gaussian family the natural coordinates are a linear map of the expectation ones). The data term
            # is an innovation on the prior's mean with its precision; what the posterior's mean moved goes back to
            # the physics through W^-1 in write() (the inverse of this very map: the inverse tendency core).
            W = getattr(g, f"W{level}")
            ap = r1 @ W.T
            lam_p = getattr(g, f"prl{level}")(f).clamp(-6, 6).exp()
            de, le = getattr(g, f"enc{level}")(h).chunk(2, -1)
            lam_q = lam_p + le.clamp(-6, 6).exp()
            K = 1 - lam_p / lam_q
            sh = K * de  # the posterior's mean - the prior's mean, latent coordinates
            self.kl.append((0.5 * (lam_p / lam_q + lam_p * sh ** 2 - 1 - (lam_p / lam_q).log())).mean())
            self.post = (K, sh, W)
            mu = sh if g.noprior else ap + sh
            z = mu + torch.randn_like(mu) / lam_q.sqrt() if g.training else mu
            return getattr(g, f"rd{level}")(z)
        # gnv: the latent variable z of this station. The physics gives its prior p(z; theta) (the model manifold,
        # e-flat), the GNN's features the data term; the e-projection adds the natural parameters -> q(z | x)
        ap, lp = getattr(g, f"pri{level}")(f).chunk(2, -1)
        ae, le = getattr(g, f"enc{level}")(h).chunk(2, -1)
        lam_p, lam_e = lp.clamp(-6, 6).exp(), le.clamp(-6, 6).exp()
        if g.noprior:  # ablation: the data term alone
            z = ae
        else:
            lam_q = lam_p + lam_e
            mu = (lam_p * ap + lam_e * ae) / lam_q
            self.kl.append((0.5 * (lam_p / lam_q + lam_p * (mu - ap) ** 2 - 1 - (lam_p / lam_q).log())).mean())
            z = mu + torch.randn_like(mu) / lam_q.sqrt() if g.training else mu
        return getattr(g, f"rd{level}")(z)

    def write(self, level, h):
        m, g = self.m, self.g
        B = h.shape[0]
        hh, ww = g.shapes[level]
        if g.inv:
            if self.post is None or g.nowrite:
                self.x = self.y
                return
            K, sh, W = self.post
            Wi = torch.linalg.inv(W)
            c = sh @ Wi.T  # back through the inverse map: the correction of the pooled tendency, units of s
            K = (K @ (Wi * W.T).T).clamp(0, 1)  # the diagonal of the gain W^-1 diag(K) W: per physical channel
        else:
            c = getattr(g, f"adv{level}")(h)  # (B, N_l, 65), units of s
            K = None
            if g.em:
                K = torch.sigmoid(getattr(g, f"prec{level}")(h) + self.nodes_at(self.v, level).log())
                c = K * c
            if g.nowrite:
                self.x = self.y
                return
        up = upf(c.reshape(B, hh, ww, 65).permute(0, 3, 1, 2), m.H, m.W)
        self.x = self.y.index_copy(1, m.i65, self.y[:, S65] + up * m.s[:, S65])
        if g.em:
            Ku = upf(K.reshape(B, hh, ww, 65).permute(0, 3, 1, 2), m.H, m.W).clamp(0, 1)
            self.v = (self.v * (1 - Ku)).clamp_min(1e-8)

    def finish(self, o, h):
        m, g = self.m, self.g
        c = m.nodes(self.y[:, S65])
        if getattr(g, "flow", False):  # gnn_emf: the EM Gaussian's conditional mean instead of the gate
            return g.fuse(self, o, c)
        if g.em:
            lam = g.prec0(h).clamp(-8, 8).exp()
            v = m.nodes(self.v).clamp_min(1e-8)
            gate = 1 / (1 + v * lam)
            self.prec = 1 / v + lam  # the fused belief's precision of this day (1 / s^2)
        else:
            gate = gt.clamp_in(g.g0 + g.gate_head(h))
        if g.gate_log is not None:
            g.gate_log.append(gate.detach().mean((0, 1)))
        return o + gate * (c - o)


class GNNE(gt.GNNT):
    def __init__(self, *args, dim=96, em=False, lat=False, inv=False, dz=32, shapes=None, **kw):
        super().__init__(*args, dim=dim, **kw)
        self.core_at, self.em, self.lat, self.inv, self.shapes, self.sgate = "track", em, lat, inv, shapes, True
        nin = 3 * 65 if em else 65
        n = self.n_lev
        for lv in range(n):
            iv = inv and lv > 0  # gni's stations with a write: z = W r, 65 per node
            lin = nn.Linear((65 if iv else dz) if lat else nin, dim)
            nn.init.zeros_(lin.weight)
            nn.init.zeros_(lin.bias)
            setattr(self, f"rd{lv}", lin)
            if iv:  # the map, the prior's log precision from the moments, the data term (innovation, log precision)
                setattr(self, f"W{lv}", nn.Parameter(torch.eye(65)))
                prl = nn.Sequential(nn.Linear(nin, dim), nn.GELU(), nn.Linear(dim, 65))
                enc = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, 2 * 65))
                for q in (prl[-1], enc[-1]):  # start: no innovation, precisions e^2 on both sides (gain 1/2)
                    nn.init.zeros_(q.weight)
                    nn.init.zeros_(q.bias)
                with torch.no_grad():
                    prl[-1].bias.fill_(2.0)
                    enc[-1].bias[65:].fill_(2.0)
                setattr(self, f"prl{lv}", prl)
                setattr(self, f"enc{lv}", enc)
            elif lat:  # prior from the track's moments, data term from the features: (mean, log precision) of z
                setattr(self, f"pri{lv}", nn.Sequential(nn.Linear(nin, dim), nn.GELU(), nn.Linear(dim, 2 * dz)))
                setattr(self, f"enc{lv}", nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, 2 * dz)))
        for lv in (() if inv else range(1, n)):
            adv = nn.Sequential(nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, 65))
            nn.init.zeros_(adv[-1].weight)
            nn.init.zeros_(adv[-1].bias)
            setattr(self, f"adv{lv}", adv)
        if em:
            for lv in ((0,) if inv else range(n)):
                pr = nn.Linear(dim, 65)
                nn.init.zeros_(pr.weight)
                nn.init.zeros_(pr.bias)
                setattr(self, f"prec{lv}", pr)
            self.logq = nn.Parameter(torch.zeros(1, 65))
            self.kappa = nn.Parameter(torch.zeros(65))
            self.loggam = nn.Parameter(torch.zeros(65))
            self.register_buffer("g0", torch.zeros(65))  # the start weights (a record; the weight is 1/(1 + v lam))
        self.tr, self.nowrite, self.nomom, self.noprior = None, False, False, False
        self.extra_ablations = ("nowrite", "noprior") if lat else ("nowrite", "nomom") if em else ("nowrite",)

    def set_g0(self, g0):
        """The em form's start = the fitted weight g0 per channel with gains K = 1/2 at every write station and
        lam_0 = 1: the variance at the mix, q / 2^(levels - 1), = (1 - g0) / g0."""
        g = torch.as_tensor(g0, dtype=torch.float32).expand(65).clamp(0.03, 0.97)
        with torch.no_grad():
            self.g0.copy_(g)
            q = (1 - g) / g * 2.0 ** (self.n_lev - 1)
            self.logq.copy_(q.log().expand(1, 65))
            if not self.inv:
                v = 1.0
                for lv in range(self.n_lev - 1, 0, -1):  # the belief's variance before each write station
                    getattr(self, f"prec{lv}").bias.copy_(-(v * q).log())
                    v /= 2

    def forward(self, prev, cur, aux, tau=None, c=None):
        tr = self.tr
        h = self.embed(torch.cat([prev, cur, aux], -1))
        for b in self.encoder:
            h = b(h, self.levels[0])
        skips, bottom = [], self.n_lev - 1
        for i in range(self.n_lev):
            if i:
                h = getattr(self, f"pool{i - 1}{i}")(h, self.pools[i - 1], self.levels[i].num_nodes)
            if i == bottom:  # the bottom station
                e = tr.read(bottom, h)
                if e is not None:
                    if self.inj_log is not None:
                        self.inj_log.append(float(e.detach().pow(2).mean().sqrt() / h.detach().pow(2).mean().sqrt()))
                    h = h + e
            for b in getattr(self, f"l{i}_blocks"):
                h = b(h, self.levels[i])
            if i == bottom:
                tr.write(bottom, h)
            skips.append(h)
        for i in reversed(range(self.n_lev - 1)):  # the stations of the way up
            h = getattr(self, f"unpool{i + 1}{i}")(h, self.pools[i], skips[i])
            e = tr.read(i, h)
            if e is not None:
                h = h + e
            for b in getattr(self, f"refine{i}"):
                h = b(h, self.levels[i])
            if i:
                tr.write(i, h)
        for b in self.decoder:
            h = b(h, self.levels[0])
        return tr.finish(cur + self.head(h) * self.delta_std, h)


class ModelE(gt.Model):
    def __init__(self, *args, **kw):
        super().__init__(*args, **kw)
        self.last, self.nll, self.keep_var, self.vars, self.kl, self.trk = None, None, False, None, None, None

    def forward(self, x, prev, doy, tisr_next):
        """With self.trk a list (the track loss), the track's own state of the day (the core's day + the writes, in
        the output's form) is appended to it."""
        aux = self.aux(x, doy, tisr_next)
        self.g.tr = self.last = Track(self, x, doy, tisr_next)
        try:
            o = self.g(self.nodes(prev[:, S65]), self.nodes(x[:, S65]), self.nodes(aux))
        finally:
            self.g.tr = None
        y = x.index_copy(1, self.i65, self.grid(o))
        if self.trk is not None:
            c = x.index_copy(1, self.i65, self.last.y[:, S65])
            self.trk.append(c.index_copy(1, self.itisr, tisr_next[:, None]))
        return y.index_copy(1, self.itisr, tisr_next[:, None])


def load_into(m, tag):
    """The trained gnn (or another start) into an arm: its new parts keep their zero start."""
    ck = torch.load(os.path.join(OUT, f"{tag}.pt"), map_location="cpu", weights_only=False)
    miss = m.load_state_dict(ck["state"], strict=False)
    new = {k for k in m.state_dict() if gt.part_of(k) in ENEW or k in EGATE + ECAL}
    assert set(miss.missing_keys) <= new and not miss.unexpected_keys, miss
    return ck
