#!/usr/bin/env bash
# Width ladder of the GNN at 5.625 deg, 4 training years (2026-12-12): the whole chain of the best combination
# rebuilt on a wider GNN (GNN_ARCH=5p625w128 / 5p625w192), everything else as run_mix_5p625.sh / README_fm.md:
#   g2k (2000 it, lr 1e-3) -> g8k (+6000, lr 5e-4) -> gnn (+8000, lr 5e-4) = the strong GNN of 16,000 iterations
#   gnn_ro (1000 it on 2-3 day rollouts) -> gnpS (g0, gnf0, check, 1000 it)
#   fms resid (2016 one-day errors of gnpS) -> m7a, m7b (libv x0.7, 8 antithetic members each) -> m7_16
#   d3B: day-5 measurement gnn_ro, core B's gain table, the second stage core_s2B (kept, not retrained)
#   d3m: day-5 measurement m7_16, its gain table, the second stage core_s2g (kept)
#   the Kalman graph (N-core BLUE) of d3m, d3B, m7_16 + the N-core cores nc2, nc6 + climatology, fit 2016, test 2017
#   W=128 GNN_BASE=<runs>/k128 bash run_width_5p625.sh     (GNN_BASE: stats.npz, core_gngmz8, core_mfmz8,
#                                                           core_s2g, core_s2B; NC_DIR: nc2/nc6 forecasts)
# Every step is skipped when its result exists; training steps resume from their .part checkpoints.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
W=${W:?width: 128 or 192}
export GNN_ARCH=5p625w$W GNN_BASE=${GNN_BASE:?} GNN_OUT=$GNN_BASE/gnn   # never an inherited GNN_OUT
export GNN_TRAIN_YEARS=${GNN_TRAIN_YEARS:-"2012 2013 2014 2015"} GNN_VAL_YEAR=2016 GNN_TEST_YEAR=2017
export GNN_CORE=${GNN_CORE:-core_gngmz8} GNN_DEVICE=cpu GNN_CKPT=0 EMF_LAM=${EMF_LAM:-0.01}
PY=${PY:-python}; TH=${THREADS:-4}; BATCH=8; O=$GNN_OUT
NC_DIR=${NC_DIR:-}; KG=${KG:-}
# core B (manifold core) is built by the physical_guide_flowmatching checkout that has make_core(sfno_width=...)
PGCFM_B=${PGCFM_B:-$PGCFM_REPO}
mkdir -p "$O"
[ ! -L "$O/gnn.pt" ] && [ ! -L "$O/gnpS.pt" ] || { echo "GNN_OUT holds links to other runs: refusing to write"; exit 1; }
step() {
    local name=$1 mark=$2; shift 2
    if [ -e "$mark" ]; then echo "[w$W] $name: done, skipped"; return; fi
    echo "[w$W] $name: start $(TZ=Asia/Seoul date '+%m-%d %H:%M KST')"
    "$@" >> "$O/$name.log" 2>&1 || { echo "[w$W] $name FAILED, see $O/$name.log"; exit 1; }
    echo "[w$W] $name: end $(TZ=Asia/Seoul date '+%m-%d %H:%M KST')"
}
T="$PY $HERE/gnn_tend.py"; E="$PY $HERE/gnn_emf.py"; P="$PY $HERE/gnn_prj.py"; D="$PY $HERE/gnn_d3.py"
step g2k "$O/g2k.pt" $T train --tag g2k --arm gnn --iters 2000 --lr 1e-3 --rollout 1 --batch $BATCH --log-every 100 --threads $TH
step g8k "$O/g8k.pt" $T train --tag g8k --arm gnn --init g2k --iters 6000 --lr 5e-4 --rollout 1 --batch $BATCH --log-every 250 --threads $TH
step gnn "$O/gnn.pt" $T train --tag gnn --arm gnn --init g8k --iters 8000 --lr 5e-4 --rollout 1 --batch $BATCH --log-every 250 --threads $TH
[ -e "$O/gnnS.pt" ] || cp "$O/gnn.pt" "$O/gnnS.pt"
step gnn_ro "$O/gnn_ro.pt" $T train --tag gnn_ro --arm gnn --init gnn --iters 1000 --rollout 2 3 --batch $BATCH --log-every 100 --threads $TH
step g0        "$O/g0.json"        $T fitg0 --batch $BATCH --threads $TH
step gnf0      "$O/gnf0.pt"        $E init --nbatch 64 --batch $BATCH --threads $TH
step check_gnp "$O/check_gnp.json" $P check --arm gnp --batch $BATCH --threads $TH
step gnpS      "$O/gnpS.pt"        $P train --tag gnpS --arm gnp --iters 1000 --batch $BATCH --log-every 50 --threads $TH
step resid "$O/fms_res_gnpS_2016.npy" $PY "$HERE/gnn_fms.py" resid --tag gnpS --threads $TH
if [ ! -e "$O/m7_16_2017.npy" ]; then   # two member groups side by side, two threads each
    F="$PY $HERE/gnn_fmo.py fore --tag gnpS --sampler libv --members 8 --anti --alpha 0.7 --years 2016 2017 --threads 2"
    ( [ -e "$O/m7a_2017.npy" ] || $F --seed 0 --name m7a >> "$O/m7a.log" 2>&1 ) &
    ( [ -e "$O/m7b_2017.npy" ] || $F --seed 1 --name m7b >> "$O/m7b.log" 2>&1 ) &
    wait
    $PY - "$O" <<'PY'
import sys, shutil, numpy as np
G = sys.argv[1]
for y in (2016, 2017):
    a, b = (np.load(f"{G}/{n}_{y}.npy").astype(np.float32) for n in ("m7a", "m7b"))
    np.save(f"{G}/m7_16_{y}.npy", ((a + b) / 2).astype(np.float16)); shutil.copy(f"{G}/m7a_{y}_ics.npy", f"{G}/m7_16_{y}_ics.npy")
PY
fi
step meas  "$GNN_BASE/meas5_gnn_ro_2017.npy" $D meas --tag gnn_ro --threads $TH
GNN_CORE=core_mfmz8 PGCFM_REPO=$PGCFM_B step tableB "$GNN_BASE/kal_tab_d3_core_mfmz8_gnn_ro_5_2016.npz" $D table --meas gnn_ro --threads $TH
GNN_CORE=core_mfmz8 PGCFM_REPO=$PGCFM_B step foreB "$O/d3B_2017.npy" $D fore --meas gnn_ro --stage2 core_s2B --name d3B --threads $TH
step measm  "$GNN_BASE/meas5_m7_16_2017.npy" $PY "$HERE/gnn_fmk.py" meas --src m7_16 --threads $TH
step tablem "$O/tablem.done" bash -c "$PY $HERE/gnn_fmk.py table --meas m7_16 --threads $TH && touch $O/tablem.done"
step forem  "$O/d3m_2017.npy" $PY "$HERE/gnn_fmk.py" fore --meas m7_16 --name d3m --threads $TH
if [ -n "$NC_DIR" ] && [ -n "$KG" ]; then
    for f in "$NC_DIR"/nc2_201[67]*.npy "$NC_DIR"/nc6_201[67]*.npy; do ln -sf "$f" "$O/"; done
    step kg "$O/kalman_graph_w$W.json" bash -c "cd $KG && KG_DIR=$O $PY -I /home/user/scripts/kg_check.py d3m,d3B,m7_16,nc2,nc6 nc6 > $O/kalman_graph_w$W.json"
fi
echo "[w$W] chain done $(TZ=Asia/Seoul date '+%m-%d %H:%M KST')"
