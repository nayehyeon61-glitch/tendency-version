"""The KAI-Alpha GNN (graph U-Net) and its arms with the frozen tendency core, daily means, any grid
(the 5.625 deg experiments of 2026-11-26..28 made general: grid, training years, device and size from gnn_cfg).

The GNN is gnn_port.GNN (the uploaded layers and U-Net loop). Everything around it follows our KAI trainer
(scripts/run_kai_tendency.py of physical_guide_flowmatching), so the GNN arms are comparable with the KAI of the
same folder (GNN_BASE): the same years, the same z-scores (its stats.npz), batch 8, AdamW, cosine schedule, relative
L2 loss (LpLoss) on the 67-channel state, gradient clip 1.0, single-step validation on 64 days of the validation
year, rollout fine-tuning [2, 3], and the frozen memory core GNN_CORE (physical terms + Mori-Zwanzig memory) warmed
up on the days before every start.

Arms of this file (the two-track / EM arms: gnn_cmb.py):
    gnn      the GNN alone, single step (KAI's kai)
    gnn_ro   the GNN alone, rollout fine-tuning from gnn (kai_ro; the control of every arm with a core)
    gng      the output mix only: o + g (c - o), g = clamp_in(g0 + head(h)) per node and channel (KAI's outg)
g0: the per-channel least-squares weight of the core against the trained gnn on day 1 of the validation year (fitg0).

    python gnn_tend.py train --tag gnn --arm gnn --iters 160000 --lr 1e-3 --rollout 1
    python gnn_tend.py train --tag gnn_ro --arm gnn_ro --init gnn
    python gnn_tend.py fitg0
    python gnn_tend.py score --tags gnn gnn_ro --pairs gnn_ro:gnn

Outputs in GNN_OUT (resumable: <tag>.part every --log-every iterations)."""

import argparse
import json
import os
import sys
import time
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gnn_cfg as C  # noqa: E402

REPO = C.REPO
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "scripts"))
os.chdir(REPO)
import run_kai_tendency as R  # noqa: E402
from pgcfm import contract  # noqa: E402
from pgcfm.kai_tend import OROG, TISR, CoreBase, LpLoss  # noqa: E402
import gnn_port  # noqa: E402
from gnn_port import GNN, build_graph, graph_to  # noqa: E402

gnn_port.CKPT = C.CKPT
S65 = [i for i in range(contract.N_CHANNELS) if i not in (TISR, OROG)]  # the GNN's state (tisr, orog are inputs)
OUT, CORE, A = C.OUT, C.CORE, C.ARCH
DEV = torch.device(C.DEVICE)
ARMS = {"gnn": (None, False), "gnn_ro": (None, False), "gng": (None, True)}
NEW = ("core_proj", "gate_head")


class _ClampIn(torch.autograd.Function):
    """clamp(g, 0, 1) for a mixing weight that is trained: the gradient passes inside [0, 1] and, at a bound or
    outside, only where a descent step moves the weight back INTO [0, 1] (the projected gradient of a box; as
    pgcfm.kai_tend.clamp_in of the stage arms)."""

    @staticmethod
    def forward(ctx, g):
        ctx.save_for_backward(g)
        return g.clamp(0.0, 1.0)

    @staticmethod
    def backward(ctx, grad):
        (g,) = ctx.saved_tensors
        outward = ((g >= 1.0) & (grad < 0)) | ((g <= 0.0) & (grad > 0))  # a descent step moves g by -grad
        return grad.masked_fill(outward, 0.0)


clamp_in = _ClampIn.apply


class GNNT(GNN):
    """gnn_port.GNN with the output mix as trained here (the mixing weight through clamp_in) and the logs of the
    scoring."""

    def __init__(self, *args, **kw):
        super().__init__(*args, **kw)
        self.ablate, self.gate_log, self.inj_log = False, None, None

    def forward(self, prev, cur, aux, tau=None, c=None):
        h = self.embed(torch.cat([prev, cur, aux], -1))
        for b in self.encoder:
            h = b(h, self.levels[0])
        skips = []
        for i in range(self.n_lev):
            if i:
                h = getattr(self, f"pool{i - 1}{i}")(h, self.pools[i - 1], self.levels[i].num_nodes)
            for b in getattr(self, f"l{i}_blocks"):
                h = b(h, self.levels[i])
            skips.append(h)
        for i in reversed(range(self.n_lev - 1)):
            h = getattr(self, f"unpool{i + 1}{i}")(h, self.pools[i], skips[i])
            for b in getattr(self, f"refine{i}"):
                h = b(h, self.levels[i])
        for b in self.decoder:
            h = b(h, self.levels[0])
        o = cur + self.head(h) * self.delta_std
        if self.sgate:
            g = clamp_in(self.g0 + self.gate_head(h))
            if self.gate_log is not None:  # the core's weight actually used, mean per channel of this call
                self.gate_log.append(g.detach().mean((0, 1)))
            return o + g * (c - o)
        return o


class Model(nn.Module):
    """The GNN on the 67-channel z-scored grid state of our data: (x, previous day, day, tisr of the next day) ->
    next day. The GNN advances the 65 state channels; tisr is the forcing of the next day, orog is copied. With the
    core: c = the frozen memory core's day from x (CoreBase, stepped along the trajectory actually followed)."""

    def __init__(self, gnn, core, inc, lat, lon, H, W):
        super().__init__()
        self.g, self._core = gnn, [core]
        self.uses_core = core is not None
        self.mem = core.mem if core is not None else 0
        self.core_grad = False
        self.register_buffer("s", torch.as_tensor(inc, dtype=torch.float32).view(1, -1, 1, 1))
        la = torch.deg2rad(torch.as_tensor(lat, dtype=torch.float32))[:, None].expand(H, W)
        lo = torch.deg2rad(torch.as_tensor(lon, dtype=torch.float32))[None].expand(H, W)
        self.register_buffer("coords", torch.stack([la.sin(), la.cos(), lo.sin(), lo.cos()]))
        self.register_buffer("i65", torch.tensor(S65))
        self.register_buffer("itisr", torch.tensor([TISR]))
        self.H, self.W = H, W

    def nodes(self, f):  # (B, C, H, W) -> (B, H*W, C), row-major as the graph's level 0
        return f.permute(0, 2, 3, 1).reshape(f.shape[0], self.H * self.W, f.shape[1])

    def grid(self, n):
        return n.reshape(n.shape[0], self.H, self.W, n.shape[2]).permute(0, 3, 1, 2)

    def aux(self, x, doy, tisr_next):
        ph = 2 * np.pi * doy.float() / 365.25
        return torch.cat([tisr_next[:, None], x[:, OROG:OROG + 1], self.coords[None].expand(x.shape[0], -1, -1, -1),
                          torch.stack([ph.sin(), ph.cos()], 1)[:, :, None, None].expand(-1, -1, self.H, self.W)], 1)

    def forward(self, x, prev, doy, tisr_next):
        aux = self.aux(x, doy, tisr_next)
        c = None
        if self.uses_core:
            with torch.set_grad_enabled(self.core_grad and torch.is_grad_enabled()):
                c = self._core[0](x, doy, tisr_next)
        o = self.g(self.nodes(prev[:, S65]), self.nodes(x[:, S65]), self.nodes(aux), None,
                   None if c is None else self.nodes(c[:, S65]))
        y = x.index_copy(1, self.i65, self.grid(o))
        return y.index_copy(1, self.itisr, tisr_next[:, None])

    def rollout(self, x0, doy0, steps, tisr, prev, hist=None):
        """(B, steps, 67, H, W). prev: the day before x0; hist (memory core): the mem days before x0, oldest first
        (the days before the start are data: no gradient goes into the warm-up)."""
        if self.mem:
            with torch.no_grad():
                self._core[0].start(hist, doy0, x0)
        p, x, out = prev, x0, []
        for k in range(steps):
            y = self(x, p, doy0 + k, tisr[:, k])
            p, x = x, y
            out.append(y)
        return torch.stack(out, 1)


# ---------------------------------------------------------------------------------------------------- setup
class ZDev:
    """A year of z-scored daily fields on the model's device, read on access: a year held in memory (a coarse
    grid) or left on disk (R.ZYear, a fine grid). Index = days (an int, a slice or an array of days)."""

    def __init__(self, z):
        self.z = z

    def __len__(self):
        return len(self.z)

    def __getitem__(self, i):
        return self.z[i].to(DEV)


def days(j):
    """Day indices of a batch as the model's day of year, on its device."""
    return torch.as_tensor(np.asarray(j), device=DEV)


def setup(years_needed, raw=False):
    """The trainer's arguments for the folder GNN_BASE (its stats.npz: the normalization of its KAI and of the
    core), the grid's constants, and the years asked for (z-scored, on access)."""
    if DEV.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    ra = R.parser().parse_args(["--data", os.path.join(C.DATA, "kai6h"), "--cache", os.path.join(C.DATA, "kaiday"),
                                "--era5", os.path.join(C.DATA, "era5_data"), "--out", C.BASE, "--train-years",
                                *map(str, C.TRAIN_YEARS), "--val-year", str(C.VAL_YEAR), "--test-year",
                                str(C.TEST_YEAR), "--device", C.DEVICE])
    assert os.path.exists(os.path.join(C.BASE, "stats.npz")), \
        f"{C.BASE}/stats.npz is missing: GNN_BASE is the KAI run folder of the same training years"
    mean, std, inc, clim = R.stats(ra)
    data = R.load_years(ra, years_needed)
    y0 = years_needed[0]
    lat = R.lat_of(os.path.join(ra.data, f"{y0}.nc"), data[y0].shape[-2], ra.era5)
    oro, lsm, lon = R.constants_of(ra, lat)
    z = {}
    for y in years_needed:
        if isinstance(data[y], np.memmap):
            z[y] = ZDev(R.ZYear(data[y], mean, std, as_torch=True))
        else:
            z[y] = ZDev(torch.from_numpy(R.zscore(np.asarray(data[y]), mean, std)))
    return SimpleNamespace(ra=ra, mean=mean, std=std, inc=inc, clim=clim, lat=lat, lon=lon, z=z,
                           raw=data if raw else None)


_graph = {}


def graph_of(S):
    if "g" not in _graph:
        _graph["g"] = graph_to(build_graph(S.lat, S.lon, levels=A["levels"], k=A["k"]), DEV)
    return _graph["g"]


class MultiCoreBase:
    """Two frozen cores in the physical track (the multi core inside the GNN, 2026-12-07): both step the state they
    are given, each with its own memory, and their days are mixed per channel, c = c2 + w (c1 - c2), w from the
    day-1 least squares of the validation year (fitw2). In a rollout the mixed day is what the GNN reads and what
    both cores see next, as in the KAI loop of two cores (physical_guide_flowmatching docs/kai_tendency.md 7.8)."""

    def __init__(self, bases, w):
        self.bases, self.w = bases, w
        self.mem = max(b.mem for b in bases)
        self.core = bases[0].core

    def start(self, history, doy, x0):
        for b in self.bases:
            h = None if history is None or not b.mem else history[:, history.shape[1] - b.mem:]
            b.start(h, doy, x0)

    def __call__(self, x, doy, tisr_next=None, prev=None):
        c1 = self.bases[0](x, doy, tisr_next, prev)
        c2 = self.bases[1](x, doy, tisr_next, prev)
        return c2 + self.w * (c1 - c2)


def _base_core(S, tag):
    core = R.build_core(S.ra, S.mean, S.std, S.inc, S.lat, tag=tag)
    assert core.opts.get("gfeat"), f"{tag} has no physical terms (the owner's rule: a core WITH G(x))"
    core.grad_ckpt = C.CKPT  # a day's substeps are recomputed in the backward pass (rollout training)
    return CoreBase(core, stateful=True)


W2 = "core2_w.json"


def core_of(S, single=False):
    """The frozen tendency core of the folder (one instance: a memory core is stepped along one trajectory); with
    GNN_CORE2 the two-core track (MultiCoreBase). ``single``: the cores one by one, (core, core2 or None)."""
    if "core" not in _graph:
        _graph["core1"] = _base_core(S, CORE)
        _graph["core2"] = _base_core(S, C.CORE2) if C.CORE2 else None
        if C.CORE2 and os.path.exists(os.path.join(OUT, W2)):
            with open(os.path.join(OUT, W2)) as f:
                js = json.load(f)
            assert (js["core"], js["core2"]) == (CORE, C.CORE2), js
            w = torch.full((1, len(js["w67"]), 1, 1), 0.5)
            w[0, :, 0, 0] = torch.as_tensor(js["w67"])
            _graph["core"] = MultiCoreBase([_graph["core1"], _graph["core2"]], w.to(DEV))
        else:
            _graph["core"] = _graph["core1"]  # (fitw2 builds the weight from the two cores one by one)
    if single:
        return _graph["core1"], _graph["core2"]
    if C.CORE2:
        assert isinstance(_graph["core"], MultiCoreBase), f"GNN_CORE2 set: run `gnn_tend.py fitw2` first ({W2})"
    return _graph["core"]


def fitw2(a):
    """The two cores' per-channel weight in c2 + w (c1 - c2): day 1 of the validation year, area weights,
    w = sum (c1 - c2)(y - c2) / sum (c1 - c2)^2 clipped to [0, 1] -> GNN_OUT/core2_w.json."""
    torch.set_num_threads(a.threads)
    assert C.CORE2, "GNN_CORE2"
    S = setup([C.VAL_YEAR])
    z = S.z[C.VAL_YEAR]
    c1, c2 = core_of(S, single=True)
    w = torch.as_tensor(np.cos(np.deg2rad(S.lat)), dtype=torch.float32, device=DEV).view(1, 1, -1, 1)
    idx = np.arange(1, len(z) - 1, a.step)
    num, den, e1, e2 = (torch.zeros(65, dtype=torch.float64, device=DEV) for _ in range(4))
    with torch.no_grad():
        for i in range(0, len(idx), a.batch):
            j = idx[i:i + a.batch]
            x, tgt = z[j], z[j + 1]
            f = []
            for b in (c1, c2):
                b.start(hist_of(z, j, b.mem) if b.mem else None, days(j), x)
                f.append(b(x, days(j), tgt[:, TISR])[:, S65])
            y = tgt[:, S65]
            d = f[0] - f[1]
            num += (d * (y - f[1]) * w).sum((0, 2, 3)).double()
            den += (d ** 2 * w).sum((0, 2, 3)).double()
            e1 += ((y - f[0]) ** 2 * w).sum((0, 2, 3)).double()
            e2 += ((y - f[1]) ** 2 * w).sum((0, 2, 3)).double()
    g = (num / den.clamp_min(1e-12)).clamp(0, 1)
    mix = e2 - 2 * g * num + g ** 2 * den
    w67 = np.full(len(contract.CHANNEL_NAMES), 0.5)
    w67[np.asarray(S65)] = g.cpu().numpy()
    out = dict(core=CORE, core2=C.CORE2, w65=g.float().tolist(), w67=w67.tolist(), days=len(idx),
               mean_w_core1=float(g.mean()), core2_over_core1_mse_day1=float((e2 / e1).mean()),
               mix_over_core1_mse_day1=float((mix / e1).mean()))
    with open(os.path.join(OUT, W2), "w") as f:
        json.dump(out, f)
    print(json.dumps({k: v for k, v in out.items() if not isinstance(v, list)}), flush=True)


def new_gnn(cls, S, seed, **kw):
    """The GNN of class ``cls`` at the configured size on the data's grid."""
    graph, pools, shapes = graph_of(S)
    torch.manual_seed(seed)
    return cls(graph, pools, 65, 8, dim=A["dim"], heads=A["heads"], down=A["down"], up=A["up"],
               delta_std=torch.as_tensor(S.inc[S65], dtype=torch.float32), **kw), shapes


def make_model(S, arm, g0=0.0, seed=0):
    at, sg = ARMS[arm]
    gnn, _ = new_gnn(GNNT, S, seed, core_at=at, sgate=sg, g0=0.0)
    if sg:
        with torch.no_grad():
            gnn.g0.copy_(torch.as_tensor(g0, dtype=torch.float32).expand(65))
    return Model(gnn, core_of(S) if sg else None, S.inc, S.lat, S.lon, len(S.lat), len(S.lon)).to(DEV)


make_model_base = make_model  # gnn_cmb.py replaces make_model with the builder of every arm


def part_of(k):  # "g.core_proj.weight" -> "core_proj"; the wrapper's own buffers ("s", "coords") -> themselves
    return k.split(".")[1] if k.startswith("g.") else k


def load_init(m, tag):
    ck = torch.load(os.path.join(OUT, f"{tag}.pt"), map_location="cpu", weights_only=False)
    miss = m.load_state_dict(ck["state"], strict=False)
    new = {k for k in m.state_dict() if part_of(k) in NEW or k == "g.g0"}
    assert set(miss.missing_keys) <= new and not miss.unexpected_keys, miss
    return ck


def g0_of(spec):
    if spec is None:
        return 0.0
    try:
        return float(spec)
    except ValueError:
        with open(spec) as f:
            return np.asarray(json.load(f)["g0"], dtype=np.float32)


def val_idx(n):
    return np.arange(1, n - 1, max(1, (n - 1) // 64))[:64]


def hist_of(z, j, W):
    """The W days before each start j, oldest first (before the first day of the year: that day itself)."""
    return torch.stack([z[np.maximum(j - k, 0)] for k in range(W, 0, -1)], 1)


def val_loss(m, z, lp, bs=8):
    m.eval()
    idx, tot = val_idx(len(z)), 0.0
    with torch.no_grad():
        for i in range(0, len(idx), bs):
            j = idx[i:i + bs]
            tgt = z[j + 1]
            y = m.rollout(z[j], days(j), 1, tgt[:, None, TISR], z[j - 1],
                          hist_of(z, j, m.mem) if m.mem else None)[:, 0]
            tot += float(lp(y, tgt)) * len(j)
    m.train()
    return tot / len(idx)


def draw(rng, trz, years, batch, K, Wm):
    """A training batch: starts with Wm days of history and K days of truth inside one year."""
    ys = rng.choice(years, batch)
    ds = [int(rng.integers(Wm, len(trz[y]) - K)) for y in ys]
    seq = [trz[y][d - Wm:d + K + 1] for y, d in zip(ys, ds)]  # one read per sample: history, start, truth
    seq = torch.stack(seq)
    return seq[:, Wm], seq[:, Wm + 1:], seq[:, Wm - 1], seq[:, :Wm], days(ds)


def save_part(part, m, opt, sched, it, log, rng, t0):
    torch.save(dict(state=m.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(), it=it, log=log,
                    rng=rng.bit_generator.state, torch_rng=torch.get_rng_state(), sec=time.time() - t0),
               part + ".tmp")
    os.replace(part + ".tmp", part)


def load_part(part, m, opt, sched, rng):
    ck = torch.load(part, map_location="cpu", weights_only=False)
    m.load_state_dict(ck["state"])
    opt.load_state_dict(ck["opt"])
    sched.load_state_dict(ck["sched"])
    rng.bit_generator.state = ck["rng"]
    torch.set_rng_state(ck["torch_rng"])
    print(json.dumps(dict(resumed_at=ck["it"])), flush=True)
    return ck["log"], ck["it"], time.time() - ck["sec"]


def save_final(m, a, log, t0):
    torch.save(dict(state=m.state_dict(), arm=a.arm, arch=C.ARCH_NAME, core=CORE, train_years=C.TRAIN_YEARS,
                    log=log, args=vars(a), params=sum(q.numel() for q in m.parameters()),
                    train_seconds=time.time() - t0), os.path.join(OUT, f"{a.tag}.pt"))
    part = os.path.join(OUT, f"{a.tag}.part")
    if os.path.exists(part):
        os.remove(part)
    print(json.dumps(dict(done=a.tag, sec=round(time.time() - t0))), flush=True)


def gpu_gb():
    return round(torch.cuda.max_memory_allocated() / 2 ** 30, 1) if DEV.type == "cuda" else None


# ---------------------------------------------------------------------------------------------------- train
def train(a):
    torch.set_num_threads(a.threads)
    os.makedirs(OUT, exist_ok=True)
    rng = np.random.default_rng(a.seed)
    S = setup(C.TRAIN_YEARS + [C.VAL_YEAR])
    trz = {y: S.z[y] for y in C.TRAIN_YEARS}
    vaz = S.z[C.VAL_YEAR]
    g0 = g0_of(a.g0)
    m = make_model(S, a.arm, g0=g0, seed=a.seed)
    if a.init:
        load_init(m, a.init)
    cur = a.rollout
    m.core_grad = max(cur) > 1
    gate = [q for k, q in m.named_parameters() if k == "g.g0"]
    new = [q for k, q in m.named_parameters() if part_of(k) in NEW]
    rest = [q for k, q in m.named_parameters() if k != "g.g0" and part_of(k) not in NEW]
    groups = [dict(params=rest)] + ([dict(params=new, lr=a.new_lr)] if new else []) \
        + ([dict(params=gate, lr=a.gate_lr, weight_decay=0.0)] if gate else [])
    opt = torch.optim.AdamW(groups, lr=a.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.iters)
    lp = LpLoss(d=2, p=2, size_average=True, reduction=True)
    years = sorted(trz)
    Wm = max(8, m.mem)  # every arm draws the same starts: the days of history of the memory core
    part, it0, log, t0 = os.path.join(OUT, f"{a.tag}.part"), 0, [], time.time()
    if os.path.exists(part):
        log, it0, t0 = load_part(part, m, opt, sched, rng)
    else:
        print(json.dumps(dict(tag=a.tag, arm=a.arm, arch=C.ARCH_NAME, years=[years[0], years[-1], len(years)],
                              params=sum(q.numel() for q in m.parameters()),
                              new=sum(q.numel() for q in new) + sum(q.numel() for q in gate),
                              g0_mean=float(np.mean(g0)), val0=val_loss(m, vaz, lp) if a.init else None)), flush=True)
    m.train()
    for it in range(it0 + 1, a.iters + 1):
        K = cur[min(len(cur) - 1, (it - 1) * len(cur) // a.iters)]
        x, tg, pv, hist, doy = draw(rng, trz, years, a.batch, K, Wm)
        y = m.rollout(x, doy, K, tg[:, :, TISR], pv, hist[:, Wm - m.mem:] if m.mem else None)
        loss = sum(lp(y[:, k], tg[:, k]) for k in range(K)) / K
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
        sched.step()
        if it % a.log_every == 0 or it == a.iters:
            log.append(dict(it=it, K=K, loss=float(loss.detach()), val=val_loss(m, vaz, lp), sec=time.time() - t0,
                            gpu_gb=gpu_gb()))
            if gate:
                log[-1]["g0"] = round(float(m.g.g0.detach().mean()), 4)
            print(json.dumps(log[-1]), flush=True)
            if it < a.iters:
                save_part(part, m, opt, sched, it, log, rng, t0)
    save_final(m, a, log, t0)


# ---------------------------------------------------------------------------------------------------- g0
def fitg0(a):
    """The core's least-squares weight in o + g (c - o) per channel, day 1 of the validation year, area weights:
    g = sum w (c - o)(y - o) / sum w (c - o)^2, clipped to [0, 1]; o = the trained gnn, c = the memory core."""
    torch.set_num_threads(a.threads)
    S = setup([C.VAL_YEAR])
    z = S.z[C.VAL_YEAR]
    m = make_model(S, "gnn")  # the plain GNN: o
    load_init(m, a.base)
    m.eval()
    core = core_of(S)
    w = torch.as_tensor(np.cos(np.deg2rad(S.lat)), dtype=torch.float32, device=DEV).view(1, 1, -1, 1)
    idx = np.arange(1, len(z) - 1, a.step)
    num, den, eo, ec = (torch.zeros(65, dtype=torch.float64, device=DEV) for _ in range(4))
    with torch.no_grad():
        for i in range(0, len(idx), a.batch):
            j = idx[i:i + a.batch]
            x, tgt = z[j], z[j + 1]
            core.start(hist_of(z, j, core.mem), days(j), x)
            c = core(x, days(j), tgt[:, TISR])[:, S65]
            o = m(x, z[j - 1], days(j), tgt[:, TISR])[:, S65]
            y = tgt[:, S65]
            num += ((c - o) * (y - o) * w).sum((0, 2, 3)).double()
            den += ((c - o) ** 2 * w).sum((0, 2, 3)).double()
            eo += ((y - o) ** 2 * w).sum((0, 2, 3)).double()
            ec += ((y - c) ** 2 * w).sum((0, 2, 3)).double()
    g = (num / den.clamp_min(1e-12)).clamp(0, 1)
    mix = eo - 2 * g * num + g ** 2 * den  # day-1 MSE of o + g (c - o), exactly
    out = dict(g0=g.float().tolist(), names=[contract.CHANNEL_NAMES[i] for i in S65], days=len(idx),
               mean_g0=float(g.mean()), core_over_gnn_mse_day1=float((ec / eo).mean()),
               mix_gain_day1=float(1 - (mix / eo).mean()))
    with open(os.path.join(OUT, "g0.json"), "w") as f:
        json.dump(out, f)
    print(json.dumps({k: v for k, v in out.items() if not isinstance(v, list)}), flush=True)


# ---------------------------------------------------------------------------------------------------- score
def base_refs():
    """The scored models of the KAI folder (GNN_BASE): its newest raw score file -> the rows next to the GNN's
    (KAI, the fine-tuned KAI, the cores, their blends). The same test year, ICs and leads are checked in score()."""
    for f in ("score_pp_raw.npz", "score_plus2_raw.npz", "score_plus_raw.npz", "score_raw.npz"):
        p = os.path.join(C.BASE, f)
        if os.path.exists(p):
            return p
    return None


def score(a):
    """The test year, ICs every --ic-stride days, --leads days: the metrics of run_kai_tendency.score (mse, acc,
    the bias / amplitude / phase split, activity, regions, spectra), computed per batch of ICs (a fine grid does
    not fit in memory as a whole); raw npz + summary json (run_kai_tendency.summarize, pairs) for
    scripts/eval_kai_breakdown.py. The KAI folder's scored models are merged in as references."""
    torch.set_num_threads(a.threads)
    S = setup([C.TEST_YEAR], raw=True)
    te, tez = S.raw[C.TEST_YEAR], S.z[C.TEST_YEAR]
    std, mean, clim = S.std, S.mean, S.clim
    L = a.leads
    ics = np.arange(0, len(te) - L, a.ic_stride)
    w = np.cos(np.deg2rad(S.lat))
    w = (w / w.mean())[:, None].astype(np.float32)
    regions = [np.abs(S.lat) < 20, S.lat >= 20, S.lat <= -20]
    sd = (std + R.EPS).astype(np.float32)[None, None, :, None, None]
    mn = mean.astype(np.float32)[None, None, :, None, None]
    nc_ = len(clim) - 1
    MEAN = ("gbias", "sp_pred", "sp_true", "sp_err")  # means over the ICs; the others are per IC

    def metrics(pred, j, spectra):
        truth = np.stack([np.asarray(te[i + 1:i + 1 + L], dtype=np.float32) for i in j])
        cl = np.stack([clim[[min(i + k, nc_) for k in range(1, L + 1)]] for i in j])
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
        if spectra:
            P = lambda f: (np.abs(np.fft.rfft(f, axis=-1)) ** 2 * w).mean(-2)  # noqa: E731
            for k, f in (("sp_pred", pred), ("sp_true", truth), ("sp_err", err)):
                out[k] = P(f).sum(0)
        return out

    def run(m, spectra=True):
        acc = {}
        with torch.no_grad():
            for i in range(0, len(ics), a.batch):
                j = ics[i:i + a.batch]
                tis = torch.stack([tez[int(k) + 1:int(k) + 1 + L][:, TISR] for k in j])
                y = m.rollout(tez[j], days(j), L, tis, tez[np.maximum(j - 1, 0)],
                              hist_of(tez, j, m.mem) if m.mem else None)
                for k, v in metrics(y.cpu().numpy() * sd + mn, j, spectra).items():
                    acc.setdefault(k, []).append(v)
        return {k: (sum(v) / len(ics)).astype(np.float32) if k in MEAN else np.concatenate(v)
                for k, v in acc.items()}

    res = {}
    for tag in a.tags:
        ck = torch.load(os.path.join(OUT, f"{tag}.pt"), map_location="cpu", weights_only=False)
        m = make_model(S, ck["arm"])  # gnn_cmb replaces make_model: every arm is built through this name
        m.load_state_dict(ck["state"], strict=True)
        m.eval()
        t = time.time()
        if m.g.sgate:
            m.g.gate_log = []
        res[tag] = run(m)
        res[tag].update(train_seconds=ck["train_seconds"], params=ck["params"])
        if m.g.sgate:
            res[tag]["gate_used"] = torch.stack(m.g.gate_log).mean(0).cpu().numpy()
            m.g.gate_log = None
        abl = (("ablate",) if m.g.core_at else ()) + tuple(getattr(m.g, "extra_ablations", ()))
        for ab in (abl if a.ablations else ()):  # ablate = the reads off ("~notau"), then the arm's own switches
            setattr(m.g, ab, True)
            res[f"{tag}~{'notau' if ab == 'ablate' else ab}"] = run(m, spectra=False)
            setattr(m.g, ab, False)
        print("scored", tag, round(time.time() - t), "s", flush=True)
    ref = base_refs() if a.refs else None
    if ref:
        zr = np.load(ref)
        names = sorted({f.split("__", 1)[0] for f in zr.files})
        n0 = zr[f"{names[0]}__mse"].shape
        if n0[:2] == (len(ics), L):
            for k in names:
                if k not in res:
                    res[k] = {f.split("__", 1)[1]: zr[f] for f in zr.files if f.split("__", 1)[0] == k}
            print("references from", ref, len(names), flush=True)
        else:
            print(f"references skipped: {ref} has {n0[:2]} (ICs, leads), this score {(len(ics), L)}", flush=True)
    np.savez_compressed(os.path.join(OUT, f"{a.name}_raw.npz"),
                        **{f"{k}__{q}": v for k, d in res.items() for q, v in d.items() if isinstance(v, np.ndarray)})
    R.summarize(SimpleNamespace(out=OUT, leads=L, pairs=a.pairs), res, std, ics)
    os.replace(os.path.join(OUT, "score.json"), os.path.join(OUT, f"{a.name}.json"))
    with open(os.path.join(OUT, f"{a.name}.json")) as f:
        js = json.load(f)
    js["gates_used"] = {k: d["gate_used"].tolist() for k, d in res.items() if "gate_used" in d}
    js["setup"] = dict(arch=C.ARCH_NAME, core=CORE, train_years=[C.TRAIN_YEARS[0], C.TRAIN_YEARS[-1]],
                       test_year=C.TEST_YEAR, ics=len(ics), leads=L, references=ref)
    with open(os.path.join(OUT, f"{a.name}.json"), "w") as f:
        json.dump(js, f)


def score_args(p):
    p.add_argument("--tags", nargs="+", default=[])
    p.add_argument("--name", default="score_gnn")
    p.add_argument("--pairs", nargs="+", default=[])
    p.add_argument("--leads", type=int, default=10)
    p.add_argument("--ic-stride", type=int, default=3)
    p.add_argument("--no-refs", dest="refs", action="store_false", help="without the KAI folder's scored models")
    p.add_argument("--no-ablations", dest="ablations", action="store_false")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["train", "fitg0", "fitw2", "score"])
    p.add_argument("--tag")
    p.add_argument("--arm", choices=list(ARMS))
    p.add_argument("--init")
    p.add_argument("--base", default="gnn")
    p.add_argument("--iters", type=int, default=1000)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--new-lr", type=float, default=1e-3)
    p.add_argument("--gate-lr", type=float, default=1e-3)
    p.add_argument("--g0")
    p.add_argument("--rollout", type=int, nargs="+", default=[2, 3])
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--step", type=int, default=1, help="fitg0: every n-th day of the validation year")
    p.add_argument("--log-every", type=int, default=50)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--threads", type=int, default=4)
    score_args(p)
    a = p.parse_args()
    {"train": train, "fitg0": fitg0, "fitw2": fitw2, "score": score}[a.cmd](a)


if __name__ == "__main__":
    main()
