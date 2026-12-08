"""Maps of the geometry a manifold core has learned (gnn_d3.py geom -> geom_<core>.npz): per metric block one figure,
one row per metric tensor G = e^s (I + w w^T):

    local scale     the time mean of s (blue = finer, red = coarser than the round sphere; gray = the round sphere)
    anisotropy      the time mean of |w|^2 (G's long axis is 1 + |w|^2 times its short one) and, as ticks, the
                    direction space is stretched along (the leading axis of <w w^T>)
    flow dependence the time std of s (how much of the scale follows the state of the day)

    python plot_geom.py --npz <GNN_OUT>/geom_core_mfmz8.npz --lsm <era5_data>/constants/constants_5.625deg.nc
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

INK, INK2, GRID = "#191919", "#666666", "#e7e7e7"
SEQ = LinearSegmentedColormap.from_list("seq", ["#f7fafe", "#cce3fd", "#84b9f3", "#338ced", "#1757ac", "#0e3d7e"])
DIV = LinearSegmentedColormap.from_list("div", ["#0e3d7e", "#257de0", "#9dc8f7", "#efefef", "#f4a9a9", "#ec4647",
                                                 "#9c1f22"])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--npz", required=True)
    p.add_argument("--lsm", default=None, help="constants_*.nc of the grid: the coast line")
    p.add_argument("--out", default=None)
    a = p.parse_args()
    d = np.load(a.npz)
    lat, lon = d["lat"], d["lon"]
    coast = None
    if a.lsm and os.path.exists(a.lsm):
        import xarray as xr
        with xr.open_dataset(a.lsm) as c:
            coast = c["lsm"].values
    ext = [0, 360, lat[0] - 0.5 * (lat[1] - lat[0]), lat[-1] + 0.5 * (lat[1] - lat[0])]
    origin = "lower" if lat[0] < lat[-1] else "upper"
    lo, la = np.meshgrid(lon, lat)
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": "#c2c2c2", "axes.linewidth": 0.6, "text.color": INK,
                         "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2})
    nb = len([k for k in d.files if k.endswith("_s_mean")])
    for b in range(nb):
        s, sd, ww = d[f"b{b}_s_mean"], d[f"b{b}_s_std"], d[f"b{b}_ww"]
        M = s.shape[0]
        ani = ww[:, 0] + ww[:, 2]
        ang = 0.5 * np.arctan2(2 * ww[:, 1], ww[:, 0] - ww[:, 2])  # leading axis of <w w^T>, from east
        lam = 0.5 * (ani + np.sqrt((ww[:, 0] - ww[:, 2]) ** 2 + 4 * ww[:, 1] ** 2))  # its eigenvalue
        cols = [("local scale: mean of s", s, DIV, max(float(np.abs(s).max()), 1e-3), True),
                ("anisotropy: mean of |w|^2, ticks = stretch direction", ani, SEQ, max(float(ani.max()), 1e-3), False),
                ("flow dependence: day-to-day std of s", sd, SEQ, max(float(sd.max()), 1e-3), False)]
        fig, axs = plt.subplots(M, 3, figsize=(13.5, 1.95 * M + 1.1), squeeze=False, constrained_layout=True)
        for c, (title, v, cmap, vmax, div) in enumerate(cols):
            for m in range(M):
                ax = axs[m, c]
                im = ax.imshow(v[m], extent=ext, origin=origin, cmap=cmap, vmin=-vmax if div else 0, vmax=vmax,
                               aspect="auto", interpolation="nearest")
                if coast is not None:
                    ax.contour(lo, la, coast, levels=[0.5], colors="#474747", linewidths=0.5)
                if c == 1:
                    k = 2  # every 2nd cell
                    L = np.sqrt(lam[m] / max(float(lam[m].max()), 1e-9))
                    ax.quiver(lo[::k, ::k], la[::k, ::k], (L * np.cos(ang[m]))[::k, ::k], (L * np.sin(ang[m]))[::k, ::k],
                              headwidth=0, headlength=0, headaxislength=0, pivot="mid", color=INK, width=0.0022,
                              scale=38)
                ax.set_xticks([0, 90, 180, 270, 360])
                ax.set_yticks([-60, -30, 0, 30, 60])
                ax.tick_params(length=2, labelsize=7.5, labelbottom=m == M - 1, labelleft=c == 0)
                if c == 0:
                    ax.set_ylabel(f"metric {m + 1}", fontsize=9)
                if m == 0:
                    ax.set_title(title, fontsize=9.5, color=INK, loc="left")
            cb = fig.colorbar(im, ax=axs[:, c], orientation="horizontal", fraction=0.035, pad=0.02, aspect=45)
            cb.outline.set_visible(False)
            cb.ax.tick_params(labelsize=7.5, length=2)
        fig.suptitle(f"Learned geometry, block {b + 1}: G = e^s (I + w w^T), mean over {int(d['ics'])} forecasts",
                     fontsize=11, x=0.01, ha="left")
        out = (a.out or os.path.splitext(a.npz)[0]) + f"_block{b + 1}.png"
        fig.savefig(out, dpi=200, facecolor="#ffffff")
        plt.close(fig)
        print(out)


if __name__ == "__main__":
    main()
