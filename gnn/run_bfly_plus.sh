#!/usr/bin/env bash
# Butterfly-effect benchmark (gnn_bfly.py) on the + version (run_kg_plus.sh: 1.5 deg daily means, 32 training years,
# GNN widths WIDTHS). Run after the "gnn" and "gnp" steps of run_kg_plus.sh, with the same KGP / data / repos.
# Per width W it tests gnn_ro and gnpS of $KGP/w$W (twin: identical-twin amplitude ladder; analog: nature's reference
# from the 32 training years), then one report of all of them next to the 5.625 deg / 4-year results if BFLY_REF
# points at that folder (the project folder kfc5_5p625/bfly: bfly_gnn_ro, bfly_gnpS, ...).
#
#   PGCFM_REPO=... FPK_REPO=... KGP=runs/kgplus_1p5_32y bash gnn/run_bfly_plus.sh
#   TAGS="gnpS" WIDTHS="384" IC_STRIDE=15 bash gnn/run_bfly_plus.sh       # one model only
#
# ARCH=<gnn_cfg arch> forces one net size for every width (a test on another grid).
# Cost: a twin run = ICs x (2 + 2 kinds x 4 amplitudes x 2 members) 10-day rollouts (24 ICs: 432 rollouts per model);
# analog = 2 rollouts per IC. On one GPU minutes per model; the 32-year analog library reads z500 of every training day.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
abs() { case "$1" in /*) echo "$1" ;; *) echo "$PWD/$1" ;; esac; }
export PGCFM_REPO=${PGCFM_REPO:?the checkout of physical_guide_flowmatching (branch claude/project-thread-7ur17n)}
export FPK_REPO=${FPK_REPO:?the checkout of flow_p_kenel_model (branch claude/project-thread-7ur17n)}
KGP=$(abs "${KGP:-runs/kgplus_1p5_32y}")
export GNN_DATA=$(abs "${GNN_DATA:-data/era5_1p5_daily}") GNN_BASE=$KGP
export GNN_TRAIN_YEARS=${GNN_TRAIN_YEARS:-1980-2011} GNN_VAL_YEAR=${GNN_VAL_YEAR:-2016} GNN_TEST_YEAR=${GNN_TEST_YEAR:-2017}
export GNN_DEVICE=${GNN_DEVICE:-cuda} GNN_CKPT=0 EMF_LAM=${EMF_LAM:-0.01}
export GNN_CORE=${CORE:-core_kgp_u96}
WIDTHS=${WIDTHS:-"192 384"}
TAGS=${TAGS:-"gnn_ro gnpS"}
IC_STRIDE=${IC_STRIDE:-15}; ANALOG_STRIDE=${ANALOG_STRIDE:-5}; BATCH=${BATCH:-18}; TH=${THREADS:-8}
ALPHAS=${ALPHAS:-"0.1 0.01 0.001 0.0001"}
PY=${PY:-python}
arch_of() { [ -n "${ARCH:-}" ] && { echo "$ARCH"; return; }; [ "$1" = 192 ] && echo 1p5 || echo "1p5w$1"; }
REP=$KGP/bfly; mkdir -p "$REP"
NAMES=""
for W in $WIDTHS; do
    export GNN_ARCH=$(arch_of "$W") GNN_OUT=$KGP/w$W
    for T in $TAGS; do
        [ -f "$GNN_OUT/$T.pt" ] || { echo "skip $T (w$W): no $GNN_OUT/$T.pt"; continue; }
        N=bfly_${T}_w$W
        [ -f "$GNN_OUT/${N}_twin.npz" ] || $PY "$HERE/gnn_bfly.py" twin --tag "$T" --name "$N" --ic-stride "$IC_STRIDE" \
            --alphas $ALPHAS --batch "$BATCH" --threads "$TH" 2>&1 | tee -a "$REP/$N.log"
        [ -f "$GNN_OUT/${N}_analog.npz" ] || $PY "$HERE/gnn_bfly.py" analog --tag "$T" --name "$N" \
            --ic-stride "$ANALOG_STRIDE" --threads "$TH" 2>&1 | tee -a "$REP/$N.log"
        for f in "$GNN_OUT/${N}"_*; do ln -sf "$f" "$REP/"; done
        NAMES="$NAMES $N"
    done
done
if [ -n "${BFLY_REF:-}" ]; then  # the 5.625 deg / 4-year results next to these
    for f in "$BFLY_REF"/bfly_*_twin.npz "$BFLY_REF"/best/bfly_*_twin.npz; do
        [ -f "$f" ] || continue
        n=$(basename "$f" _twin.npz)
        d=$(dirname "$f")
        for s in _twin.npz _sat.json _analog.npz; do [ -f "$d/$n$s" ] && ln -sf "$d/$n$s" "$REP/"; done
        NAMES="$n $NAMES"
    done
fi
$PY "$HERE/gnn_bfly_report.py" --dir "$REP" --names $NAMES --out bfly_plus | tee "$REP/bfly_plus.txt"
echo "report: $REP/bfly_plus.{txt,json,_dke.png,_bi.png,_spec.png}"
