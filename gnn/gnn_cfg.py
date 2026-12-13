"""Where the GNN arms run and at which size: read once from the environment (scripts: run_gnif_plus.sh).

    PGCFM_REPO       checkout of physical_guide_flowmatching (the tendency core, the trainer's data code and scores)
    GNN_DATA         the data folder (kai6h/, kaiday/<year>.npy, era5_data/constants)
    GNN_BASE         the KAI run folder of the same training years: stats.npz (normalization, climatology) and the
                     frozen tendency core's checkpoint (<GNN_CORE>.pt); its scores are the references of the scoring
    GNN_OUT          outputs of the GNN arms (checkpoints, logs, scores)
    GNN_CORE2        optional second core's tag (in GNN_BASE): the physical track mixes the two cores' days
    GNN_CORE         the tendency core's tag (a core WITH the physical terms: core + / its multi-scale variant)
    GNN_TRAIN_YEARS  "1980-2011" or "2012 2013 2014 2015";  GNN_VAL_YEAR, GNN_TEST_YEAR
    GNN_ARCH         1p5 (hidden 192, 6 heads, 4 levels, k 8/8/8/24: the uploaded configs/architecture/gnn/1p5_h192)
                     5p625 (hidden 96, 4 heads, 3 levels, k 8: the size of the 5.625 deg experiments)
                     1p5w288, 1p5w384 (the 1p5 net with hidden 288 / 384, 9 / 12 heads: the + version's widths)
                     smoke, smokew (tiny 4-level nets, hidden 24 / 32, for a run of the whole chain on a CPU)
    GNN_DEVICE       cuda | cpu
    GNN_CKPT         1 = the activations of an attention block are recomputed in the backward pass
    GNN_BANDS        latitude bands of the EM Gaussian (8, i.e. 22.5 deg each as at 5.625 deg)
"""
import os

REPO = os.environ.get("PGCFM_REPO", "/home/claude/physical_guide_flowmatching")


def _path(key, default):
    p = os.environ.get(key, default)
    return p if os.path.isabs(p) else os.path.join(REPO, p)


def _years(s):
    out = []
    for w in s.replace(",", " ").split():
        if "-" in w:
            a, b = w.split("-")
            out += list(range(int(a), int(b) + 1))
        else:
            out.append(int(w))
    return out


ARCHS = {"1p5": dict(dim=192, heads=6, levels=4, k=(8, 8, 8, 24), down=(2, 2, 1, 1), up=(1, 1, 1)),
         "5p625": dict(dim=96, heads=4, levels=3, k=(8, 8, 8), down=(2, 2, 1), up=(1, 1)),
         # width ladder at 5.625 deg (2026-12-12): the 5p625 net with more hidden channels, nothing else changed
         "5p625w128": dict(dim=128, heads=4, levels=3, k=(8, 8, 8), down=(2, 2, 1), up=(1, 1)),
         "5p625w192": dict(dim=192, heads=6, levels=3, k=(8, 8, 8), down=(2, 2, 1), up=(1, 1)),
         # the + version (1.5 deg, 32 years, 2026-12-14): the 1p5 net wider, head dim 32 as 1p5, nothing else changed
         "1p5w288": dict(dim=288, heads=9, levels=4, k=(8, 8, 8, 24), down=(2, 2, 1, 1), up=(1, 1, 1)),
         "1p5w384": dict(dim=384, heads=12, levels=4, k=(8, 8, 8, 24), down=(2, 2, 1, 1), up=(1, 1, 1)),
         "smoke": dict(dim=24, heads=2, levels=4, k=(8, 8, 8, 8), down=(1, 1, 1, 1), up=(1, 1, 1)),
         "smokew": dict(dim=32, heads=2, levels=4, k=(8, 8, 8, 8), down=(1, 1, 1, 1), up=(1, 1, 1))}

ARCH_NAME = os.environ.get("GNN_ARCH", "1p5")
ARCH = ARCHS[ARCH_NAME]
DATA = _path("GNN_DATA", "data/era5_1p5_daily")
BASE = _path("GNN_BASE", "runs/kaiplus_1p5_daily_32y")
OUT = _path("GNN_OUT", "runs/gnn_1p5_daily_32y")
CORE = os.environ.get("GNN_CORE", "core_plus_u64")
# a second frozen core in the physical track (2026-12-07, the multi core inside the GNN): both cores step the same
# state every day and their days are mixed per channel with the weight of core2_w.json (gnn_tend.py fitw2)
CORE2 = os.environ.get("GNN_CORE2", "")
TRAIN_YEARS = _years(os.environ.get("GNN_TRAIN_YEARS", "1980-2011"))
VAL_YEAR = int(os.environ.get("GNN_VAL_YEAR", 2016))
TEST_YEAR = int(os.environ.get("GNN_TEST_YEAR", 2017))
DEVICE = os.environ.get("GNN_DEVICE", "cuda")
CKPT = os.environ.get("GNN_CKPT", "1") == "1"
NB = int(os.environ.get("GNN_BANDS", 8))
