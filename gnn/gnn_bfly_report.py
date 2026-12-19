"""Report of the butterfly-effect benchmark (gnn_bfly.py): numbers (json) and figures (png) for one or more models.

    python gnn_bfly_report.py --names bfly_gnn_ro bfly_gnpS --out bfly_report

Reads <name>_twin.npz, <name>_sat.json, <name>_analog.npz from GNN_OUT (or --dir). Means over the ICs are taken of
the energies (DKE, variances) before any log, as in Selz & Craig 2023 (the ensemble DKE averaged over the globe)."""

import argparse
import json
import os

import numpy as np

LN2 = np.log(2.0)


def parse(labels):
    out = []
    for s in labels:
        k, al, mi = str(s).split("|")
        out.append((k, float(al), int(mi)))
    return out


def curves(tw, key):
    """{(kind, alpha): mean over ICs and members of tw[key] (IC, member, T[, ...])}."""
    lab = parse(tw["labels"])
    x = tw[key]
    out = {}
    for kind, al in sorted({(k, a) for k, a, _ in lab}):
        idx = [i for i, (k, a, _) in enumerate(lab) if k == kind and a == al]
        out[kind, al] = x[:, idx].mean((0, 1))
    return out


def growth(c):
    """per day growth rate ln(D(t+1)/D(t)) and doubling time ln2 / rate."""
    r = np.diff(np.log(np.maximum(c, 1e-30)))
    return r, np.where(r > 1e-6, LN2 / np.maximum(r, 1e-6), np.inf)


def butterfly_index(cs, cb):
    """BI(t) = 1 - ln(Ds(t)/Db(t)) / ln(Ds(0)/Db(0)); s = small, b = big initial amplitude."""
    return 1.0 - np.log(cs / cb) / np.log(cs[0] / cb[0])


def one(d, name):
    tw = np.load(os.path.join(d, f"{name}_twin.npz"), allow_pickle=True)
    sat = json.load(open(os.path.join(d, f"{name}_sat.json")))
    L = int(tw["leads"])
    groups = tw["groups"].tolist()
    dke = curves(tw, "dke")
    dk = curves(tw, "dke_k")
    pm = curves(tw, "pm_acc_z500")
    vz = curves(tw, "var_z500")
    err = {k: tw[f"err_{k}"].mean((0, 1)) for k in ("dke", "var_z500", "dke_k")}
    res = dict(name=name, tag=str(tw["tag"]), ics=int(len(tw["ics"])), leads=L, groups=groups,
               sat_dke=sat["dke"], sat_var_z500=sat["var_z500"])
    noise = [v for (k, a), v in dke.items() if a == 0.0]
    res["noise_floor_dke_max"] = float(np.max(noise[0])) if noise else None
    kinds = sorted({k for k, a in dke if a > 0})
    for kind in kinds:
        als = sorted(a for k, a in dke if k == kind and a > 0)
        R = res.setdefault(kind, {})
        R["alphas"] = als
        R["dke"] = {f"{a:g}": dke[kind, a].tolist() for a in als}
        R["growth_factor"] = {f"{a:g}": (dke[kind, a] / dke[kind, a][0]).tolist() for a in als}
        R["rate_per_day"] = {f"{a:g}": growth(dke[kind, a])[0].tolist() for a in als}
        t3 = min(3, L)
        R["doubling_days_d0_3"] = {f"{a:g}": float(t3 * LN2 / np.log(dke[kind, a][t3] / dke[kind, a][0]))
                                   for a in als}
        R["sat_fraction"] = {f"{a:g}": (dke[kind, a] / sat["dke"]).tolist() for a in als}
        R["butterfly_index"] = butterfly_index(dke[kind, als[0]], dke[kind, als[-1]]).tolist()
        R["bi_pair"] = [als[0], als[-1]]
        # how much faster the smallest amplitude grows than the largest over the first day (1 = the same rate)
        r = {a: growth(dke[kind, a])[0] for a in als}
        R["early_rate_ratio_small_vs_big"] = float(r[als[0]][0] / r[als[-1]][0])
        sh = {f"{a:g}": (dk[kind, a][:, :2].sum(-1) / dk[kind, a].sum(-1)).tolist() for a in als}
        R["large_scale_share_k0_3"] = sh
        R["peak_group"] = {f"{a:g}": [groups[int(i)] for i in dk[kind, a].argmax(-1)] for a in als}
        R["pm_acc_z500"] = {f"{a:g}": pm[kind, a].tolist() for a in als}
        R["diff_over_err_var_z500"] = {f"{a:g}": (vz[kind, a][1:] / err["var_z500"][1:]).tolist() for a in als}
    res["err_dke"] = err["dke"].tolist()
    res["err_rate_per_day"] = growth(err["dke"][1:])[0].tolist()
    p = os.path.join(d, f"{name}_analog.npz")
    if os.path.exists(p):
        an = np.load(p, allow_pickle=True)
        A = res["analog"] = dict(n=int(len(an["rows"])), init_rms_z500=float(an["rows"][:, 3].mean()))
        for k in ("dke", "var_z500_nh"):
            nat = an[f"nat_{k}"].mean(0)
            A[f"nat_{k}"] = nat.tolist()
            if f"mod_{k}" in an.files:
                mod = an[f"mod_{k}"].mean(0)
                A[f"mod_{k}"] = mod.tolist()
                A[f"growth_ratio_mod_over_nat_{k}"] = ((mod / mod[0]) / (nat / nat[0])).tolist()
    return res, dke, dk, err


def figures(all_, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    n = len(all_)
    fig, ax = plt.subplots(1, n, figsize=(5.2 * n, 4.2), squeeze=False)
    for i, (res, dke, dk, err) in enumerate(all_):
        a = ax[0, i]
        for kind, ls in (("full", "-"), ("small", "--")):
            als = sorted(x for k, x in dke if k == kind and x > 0)
            for j, al in enumerate(als):
                a.semilogy(dke[kind, al] / al ** 2, ls, color=plt.cm.viridis(j / max(len(als) - 1, 1)),
                           label=f"{kind} a={al:g}")
        a.set_title(f"{res['tag']}: DKE300 / alpha^2 (parallel lines = no butterfly)")
        a.set_xlabel("lead (days)")
        a.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(f"{out}_dke.png", dpi=110)
    plt.close(fig)

    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    for res, dke, dk, err in all_:
        for kind, ls in (("full", "-"), ("small", "--")):
            if kind in res:
                ax[0].plot(res[kind]["butterfly_index"], ls, label=f"{res['tag']} {kind}")
                al = res[kind]["alphas"][0]
                ax[1].semilogy(dke[kind, al], ls, label=f"{res['tag']} {kind} a={al:g}")
        ax[1].semilogy(range(1, len(err["dke"])), err["dke"][1:], ":", label=f"{res['tag']} control error")
        if "analog" in res:
            A = res["analog"]
            if "mod_dke" in A:
                ax[1].semilogy(A["mod_dke"], "-.", label=f"{res['tag']} analog pair (model)")
    if "analog" in all_[0][0]:
        ax[1].semilogy(all_[0][0]["analog"]["nat_dke"], "k-", lw=2, label="analog pair (nature, ERA5)")
    ax[0].axhline(1, color="k", lw=0.6)
    ax[0].axhline(0, color="k", lw=0.6)
    ax[0].set_title("butterfly index (1 = amplitude forgotten)")
    ax[1].set_title("DKE300 (m2/s2)")
    for a in ax:
        a.set_xlabel("lead (days)")
        a.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(f"{out}_bi.png", dpi=110)
    plt.close(fig)

    fig, ax = plt.subplots(1, n, figsize=(5.2 * n, 4), squeeze=False)
    for i, (res, dke, dk, err) in enumerate(all_):
        kind = "small" if "small" in res else "full"
        al = res[kind]["alphas"][0]
        s = dk[kind, al]
        for t in (0, 1, 2, 3, 5, 10):
            if t < len(s):
                ax[0, i].semilogy(range(len(s[t])), s[t] / s[t].sum(), "o-", label=f"day {t}")
        ax[0, i].set_xticks(range(len(res["groups"])))
        ax[0, i].set_xticklabels([f"k{a}-{b}" if a != b else f"k{a}" for a, b in res["groups"]])
        ax[0, i].set_title(f"{res['tag']}: DKE share by zonal k ({kind}, a={al:g})")
        ax[0, i].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(f"{out}_spec.png", dpi=110)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--names", nargs="+", required=True)
    p.add_argument("--dir", default=os.environ.get("GNN_OUT", "."))
    p.add_argument("--out", default="bfly_report")
    a = p.parse_args()
    all_ = [one(a.dir, n) for n in a.names]
    out = os.path.join(a.dir, a.out)
    with open(f"{out}.json", "w") as f:
        json.dump({r["name"]: r for r, *_ in all_}, f, indent=1)
    figures(all_, out)
    for r, *_ in all_:
        T = sorted({min(t, r["leads"]) for t in (1, 3, 5, 10)})
        T0 = sorted({min(t, r["leads"]) for t in (0, 3, 10)})
        print(f"== {r['name']} ({r['tag']}, {r['ics']} ICs), noise floor DKE {r['noise_floor_dke_max']}")
        for kind in ("full", "small"):
            if kind not in r:
                continue
            R = r[kind]
            print(f"  {kind}: BI {'/'.join(f'd{t}' for t in T)} = " + " / ".join(f"{R['butterfly_index'][t]:.3f}" for t in T),
                  f"| early-rate ratio small/big {R['early_rate_ratio_small_vs_big']:.2f}")
            for al in R["alphas"]:
                g = R["growth_factor"][f"{al:g}"]
                print(f"    a={al:g}: growth " + ", ".join(f"x{g[t]:.2f} d{t}" for t in T) + "; doubling d0-3 "
                      f"{R['doubling_days_d0_3'][f'{al:g}']:.2f} d; sat frac d{T[-1]} "
                      f"{R['sat_fraction'][f'{al:g}'][T[-1]]:.3g};"
                      f" k0-3 share {'/'.join(f'd{t}' for t in T0)} " + "/".join(f"{R['large_scale_share_k0_3'][f'{al:g}'][t]:.2f}"
                                                        for t in T0))
        if "analog" in r:
            A = r["analog"]
            g = A.get("growth_ratio_mod_over_nat_var_z500_nh")
            print(f"  analog ({A['n']} ICs, initial z500 rms {A['init_rms_z500']:.0f} m2/s2): model/nature growth "
                  f"z500 NH {'/'.join(f'd{t}' for t in T)} = " + ("/".join(f"{g[t]:.2f}" for t in T) if g else "-"))


if __name__ == "__main__":
    main()
