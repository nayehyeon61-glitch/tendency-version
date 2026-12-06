#!/usr/bin/env bash
# best + : the best model of the 5.625 deg experiments (2026-12-05, "gnph+결합") at KAI's own resolution (1.5 deg
# daily means) on the 32 training years 1980-2011, on top of run_gnif_plus.sh (the same folders and variables).
#
#   gnph+결합 = gnif (two tracks, stations, EM output)
#             + the projection write at L0 trained inside rollouts      (gnp,  gnn_prj.py)
#             + the tendency core trained along on an information-weighted spectral loss (gnph, gnn_hot.py)
#             + the scale-by-scale blend after the 10-day rollout, outside the model      (msf_sb, gnn_msf.py)
#
#   0. gnif+   run_gnif_plus.sh: gnn, gnn_ro, g0, gnf0, check, gnif, score_gnif (steps already done are skipped)
#   1. gnp     check one batch, then train from gnn (rollouts 2 3, ARM_ITERS)
#   2. msf_gnp the scale blend on gnp: its weights and the information per scale (the loss weights of step 3)
#   3. gnph    check one batch, then train from gnp with the core trained along (rollouts 2 3 5, HOT_ITERS)
#      gnpc    (only with CONTROL=1) the same training with the core frozen: what the loss alone gives
#   4. score   gnp, gnph (gnpc) on the test year, with gnn, gnn_ro, gnif and the KAI folder's rows as references
#   5. msf     the scale blend on gnph = the final forecast "gnph+결합"; breakdowns and the reports
# Every step is skipped when its output exists; a training that was cut off resumes from its .part file.
#
#   bash gnn/run_best_plus.sh                        # everything (gnif+ first when it is not done)
#   CONTROL=1 bash gnn/run_best_plus.sh              # also the control gnpc
#   STEPS="gnp msf_gnp" bash gnn/run_best_plus.sh    # some steps (gnif gnp msf_gnp gnph gnpc score msf)
#   HOT_MEM_KB=16 bash gnn/run_best_plus.sh          # GPU memory: rollout days x batch chunk <= 16 (the same step)
#   DRYRUN=1 / SMOKE=1 as in run_gnif_plus.sh
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
export PGCFM_REPO=${PGCFM_REPO:?set PGCFM_REPO to the checkout of physical_guide_flowmatching}
export GNN_DATA=${GNN_DATA:-data/era5_1p5_daily}
export GNN_BASE=${GNN_BASE:-runs/kaiplus_1p5_daily_32y}
export GNN_OUT=${GNN_OUT:-runs/gnn_1p5_daily_32y}
export GNN_CORE=${GNN_CORE:-core_plus_u64}
export GNN_TRAIN_YEARS=${GNN_TRAIN_YEARS:-1980-2011}
export GNN_VAL_YEAR=${GNN_VAL_YEAR:-2016}
export GNN_TEST_YEAR=${GNN_TEST_YEAR:-2017}
export GNN_DEVICE=${GNN_DEVICE:-cuda}
export GNN_ARCH=${GNN_ARCH:-1p5}
export EMF_LAM=${EMF_LAM:-0.01}
PY=${PY:-python}
THREADS=${THREADS:-8}
BATCH=${BATCH:-8}
ARM_ITERS=${ARM_ITERS:-1000}               # gnp: gnif's budget
HOT_ITERS=${HOT_ITERS:-1000}               # gnph / gnpc
HOT_MEM_KB=${HOT_MEM_KB:-0}                # > 0: K x chunk <= this inside a step of gnph / gnpc
LOGR=${LOGR:-50}
SCORE_BATCH=${SCORE_BATCH:-4}; IC_STRIDE=${IC_STRIDE:-3}; LEADS=${LEADS:-10}
CHECK=${CHECK:-1}; CONTROL=${CONTROL:-0}
STEPS=${STEPS:-"gnif gnp msf_gnp gnph gnpc score msf"}
if [ "${SMOKE:-0}" = 1 ]; then
    export GNN_ARCH=smoke
    THREADS=${THREADS_SMOKE:-4}; BATCH=2; ARM_ITERS=4; HOT_ITERS=4; LOGR=2; SCORE_BATCH=2; IC_STRIDE=6; LEADS=4
fi
MSF_SMOKE=$([ "${SMOKE:-0}" = 1 ] && echo "--smoke 4" || echo "")
case "$GNN_OUT" in /*) O=$GNN_OUT ;; *) O=$PGCFM_REPO/$GNN_OUT ;; esac
case "$GNN_BASE" in /*) B=$GNN_BASE ;; *) B=$PGCFM_REPO/$GNN_BASE ;; esac
[ "${DRYRUN:-0}" = 1 ] || mkdir -p "$O"
has() { case " $STEPS " in *" $1 "*) return 0 ;; *) return 1 ;; esac; }
step() {  # step <name> <done file> <command...>: skipped when the done file exists, log to $O/<name>.log
    local name=$1 mark=$2; shift 2
    if [ -e "$mark" ]; then echo "[best+] $name: done, skipped"; return; fi
    if [ "${DRYRUN:-0}" = 1 ]; then echo "[dry] $name: $(printf '%q ' "$@")"; return; fi
    echo "[best+] $name: start $(date '+%m-%d %H:%M'), log $O/$name.log"
    "$@" >> "$O/$name.log" 2>&1 || { echo "[best+] $name FAILED, see $O/$name.log"; exit 1; }
    echo "[best+] $name: end $(date '+%m-%d %H:%M')"
}
P="$PY $HERE/gnn_prj.py"; H="$PY $HERE/gnn_hot.py"; F="$PY $HERE/gnn_msf.py"
SC=score_gnif                              # run_gnif_plus.sh's score (gnn, gnn_ro, gnif and the KAI rows)

# 0. gnif + (its own steps are skipped when done)
if has gnif; then
    STEPS="gnn gnn_ro g0 gnf0 check gnif score" ARM=gnif TAG=gnif bash "$HERE/run_gnif_plus.sh"
fi

# 1. gnp
if [ "$CHECK" = 1 ] && has gnp; then
    step check_gnp "$O/check_gnp.json" $P check --arm gnp --batch "$BATCH" --threads "$THREADS"
fi
has gnp && step gnp "$O/gnp.pt" $P train --tag gnp --arm gnp --iters "$ARM_ITERS" --batch "$BATCH" \
                                  --log-every "$LOGR" --threads "$THREADS"

# 2. the scale blend on gnp: the information per lead and scale (gnph's loss weights)
has msf_gnp && step msf_gnp "$O/score_msf_gnp.json" $F --tag gnp --name score_msf_gnp --refs "${SC}_raw.npz" \
                                  --batch "$SCORE_BATCH" --ic-stride "$IC_STRIDE" --threads "$THREADS" $MSF_SMOKE

# 3. gnph (and the control gnpc)
if [ "$CHECK" = 1 ] && has gnph; then
    step check_gnph "$O/check_gnph.json" $H check --batch "$BATCH" --threads "$THREADS"
fi
has gnph && step gnph "$O/gnph.pt" $H train --tag gnph --hot --iters "$HOT_ITERS" --batch "$BATCH" \
                                  --mem-kb "$HOT_MEM_KB" --log-every "$LOGR" --threads "$THREADS"
TAGS="gnp gnph"
if [ "$CONTROL" = 1 ]; then
    TAGS="gnp gnph gnpc"
    has gnpc && step gnpc "$O/gnpc.pt" $H train --tag gnpc --iters "$HOT_ITERS" --batch "$BATCH" \
                                  --mem-kb "$HOT_MEM_KB" --log-every "$LOGR" --threads "$THREADS"
fi

# 4. the raw arms on the test year (gains A over B, + = A better)
PP="blend_core_plus_u64+core_plus_u64_s1@kai_ro"
PAIRS="gnph:gnp gnph:gnif gnph:gnn gnph:gnn_ro gnp:gnif gnp:gnn gnph:kai gnph:kai_ro gnph:$PP"
[ "$CONTROL" = 1 ] && PAIRS="$PAIRS gnph:gnpc gnpc:gnp"
has score && step score_best "$O/score_best.json" $H score --name score_best --tags $TAGS --pairs $PAIRS \
    --merge "${SC}_raw.npz" --no-ablations --batch "$SCORE_BATCH" --ic-stride "$IC_STRIDE" --leads "$LEADS" \
    --threads "$THREADS"

# 5. the final forecast: the scale blend on gnph (gnp's blend joins as a row)
has msf && step msf_gnph "$O/score_msf_gnph.json" $F --tag gnph --name score_msf_gnph \
    --refs score_best_raw.npz score_msf_gnp_raw.npz --batch "$SCORE_BATCH" --ic-stride "$IC_STRIDE" \
    --threads "$THREADS" $MSF_SMOKE
[ "${DRYRUN:-0}" = 1 ] && exit 0
has msf || exit 0
report() {  # report <score name> <tag> <pairs with titles...>: breakdown (information / amplitude) and the table
    local sc=$1 tag=$2; shift 2
    local have
    have=$($PY -c "import json,sys; print(' '.join(json.load(open(sys.argv[1]))['arms']))" "$O/$sc.json")
    local keep=()
    for p in "$@"; do
        ab=${p%%=*}; a=${ab%%:*}; b=${ab##*:}
        case " $have " in *" $a "*) case " $have " in *" $b "*) keep+=("$p") ;; esac ;; esac
    done
    mkdir -p "$O/breakdown_$sc"
    (cd "$PGCFM_REPO" && $PY scripts/eval_kai_breakdown.py "$O/$sc.json" "$O/${sc}_raw.npz" "$O/breakdown_$sc" \
        --stats "$B/stats.npz" "${keep[@]}" > "$O/breakdown_$sc/breakdown.txt" 2>&1) \
        || echo "[best+] breakdown failed, see $O/breakdown_$sc/breakdown.txt"
    $PY "$HERE/report.py" "$O/$sc.json" "$tag" | tee "$O/report_$sc.txt"
}
report score_best gnph "gnph:gnp=gnph + (core trained along) vs gnp +" "gnph:gnif=gnph + vs gnif +" \
    "gnph:gnn=gnph + vs the KAI GNN" "gnp:gnif=gnp + (projection write) vs gnif +"
report score_msf_gnph gnph_msf_sb "gnph_msf_sb:gnn=gnph+blend (final) vs the KAI GNN" \
    "gnph_msf_sb:gnif=gnph+blend vs gnif +" "gnph_msf_sb:gnp_msf_sb=gnph+blend vs gnp+blend (both blended)" \
    "gnph_msf_sb:gnph=the blend's own gain on gnph" "gnph_msf_sb:kai=gnph+blend vs KAI" \
    "gnph_msf_sb:kai_ro=gnph+blend vs the fine-tuned KAI"
echo "[best+] done: $O/report_score_best.txt, $O/report_score_msf_gnph.txt, $O/breakdown_score_msf_gnph/"
