#!/usr/bin/env bash
# gnif + : the KAI GNN and the gnif arm (GNN + tendency core on two tracks, EM output) at KAI's own resolution
# (1.5 deg daily means) on the 32 training years 1980-2011, then the score of both (test year 2017).
#
# Needs (they exist after the 32-year KAI run, docs/kai_tendency_plusplus_1p5_daily_32y.md of
# physical_guide_flowmatching):
#   PGCFM_REPO   a checkout of physical_guide_flowmatching (branch claude/project-thread-wjjayb)
#   GNN_DATA     the daily means, <GNN_DATA>/kaiday/<year>.npy for 1980-2011, 2016, 2017     (data/era5_1p5_daily)
#   GNN_BASE     the 32-year KAI folder: stats.npz, core_plus_u64.pt, score_pp_raw.npz   (runs/kaiplus_1p5_daily_32y)
# Relative paths are taken inside PGCFM_REPO. Outputs: GNN_OUT (runs/gnn_1p5_daily_32y).
#
#   1. gnn      the KAI GNN alone, single step, GNN_ITERS iterations (160000: the schedule of the folder's KAI)
#   2. gnn_ro   the same GNN fine-tuned on 2 to 3 day rollouts, RO_ITERS (the control without a core)
#   3. g0       the core's least-squares weight per channel against the GNN (validation year, day 1)
#   4. gnf0     the start of the EM output (moments of the GNN's forecast and the core's day)
#   5. check    one batch of the arm at full size: the start, the gradients, seconds and GPU memory (CHECK=0: skip)
#   6. gnif     the + version of gnif from gnn, ARM_ITERS on rollouts [2, 3] (the budget of gnn_ro)
#   7. score    gnn, gnn_ro, gnif (+ ablations) on the test year, next to the folder's KAI / fine-tuned KAI / blends;
#               paired bootstrap, term split (information / amplitude), per-variable figures
# Every step is skipped when its output exists; a training that was cut off resumes from its .part file.
#
#   bash gnn/run_gnif_plus.sh                       # everything
#   STEPS="gnn gnn_ro" bash gnn/run_gnif_plus.sh    # only some steps (gnn gnn_ro g0 gnf0 check gnif score)
#   ARM=gnvf TAG=gnvf bash gnn/run_gnif_plus.sh     # another arm (gnf, gnvf); TRK=1.0 TAG=gnift: with the track loss
#   BATCH=4 bash gnn/run_gnif_plus.sh               # a smaller batch (GPU memory: see "gpu_gb" in the logs)
#   DRYRUN=1 bash gnn/run_gnif_plus.sh              # print the commands only
#   SMOKE=1 GNN_DEVICE=cpu GNN_DATA=... GNN_BASE=... GNN_OUT=... GNN_TRAIN_YEARS=2015 bash gnn/run_gnif_plus.sh
#                                                   # a few iterations of a tiny net: does every step run?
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
export EMF_LAM=${EMF_LAM:-0.01}            # the ridge of the matrix gain (the value of the 5.625 deg runs)
PY=${PY:-python}
THREADS=${THREADS:-8}
BATCH=${BATCH:-8}
GNN_ITERS=${GNN_ITERS:-160000}; GNN_LR=${GNN_LR:-1e-3}
RO_ITERS=${RO_ITERS:-1000}
ARM_ITERS=${ARM_ITERS:-1000}
ARM=${ARM:-gnif}; TAG=${TAG:-$ARM}; TRK=${TRK:-0}
LOGK=${LOGK:-1000}                         # single step: validation and a save every LOGK iterations
LOGR=${LOGR:-50}                           # rollout arms
INIT_BATCHES=${INIT_BATCHES:-64}
SCORE_BATCH=${SCORE_BATCH:-4}; IC_STRIDE=${IC_STRIDE:-3}; LEADS=${LEADS:-10}
CHECK=${CHECK:-1}
SC=${SC:-score_$TAG}
STEPS=${STEPS:-"gnn gnn_ro g0 gnf0 check gnif score"}
if [ "${SMOKE:-0}" = 1 ]; then
    export GNN_ARCH=smoke
    THREADS=${THREADS_SMOKE:-4}; BATCH=2; GNN_ITERS=4; RO_ITERS=2; ARM_ITERS=4; LOGK=2; LOGR=2; INIT_BATCHES=2
    SCORE_BATCH=2; IC_STRIDE=6; LEADS=4
fi
case "$GNN_OUT" in /*) O=$GNN_OUT ;; *) O=$PGCFM_REPO/$GNN_OUT ;; esac
case "$GNN_BASE" in /*) B=$GNN_BASE ;; *) B=$PGCFM_REPO/$GNN_BASE ;; esac
[ "${DRYRUN:-0}" = 1 ] || mkdir -p "$O"
has() { case " $STEPS " in *" $1 "*) return 0 ;; *) return 1 ;; esac; }
step() {  # step <name> <done file> <command...>: skipped when the done file exists, log to $O/<name>.log
    local name=$1 mark=$2; shift 2
    if [ -e "$mark" ]; then echo "[gnif+] $name: done, skipped"; return; fi
    if [ "${DRYRUN:-0}" = 1 ]; then echo "[dry] $name: $(printf '%q ' "$@")"; return; fi
    echo "[gnif+] $name: start $(date '+%m-%d %H:%M'), log $O/$name.log"
    "$@" >> "$O/$name.log" 2>&1 || { echo "[gnif+] $name FAILED, see $O/$name.log"; exit 1; }
    echo "[gnif+] $name: end $(date '+%m-%d %H:%M')"
}
if [ "${DRYRUN:-0}" != 1 ]; then
    for f in "$B/stats.npz" "$B/$GNN_CORE.pt"; do
        [ -e "$f" ] || { echo "$f is missing: GNN_BASE must be the KAI run folder of the training years $GNN_TRAIN_YEARS"; exit 1; }
    done
fi
T="$PY $HERE/gnn_tend.py"; E="$PY $HERE/gnn_emf.py"; M="$PY $HERE/gnn_cmb.py"

has gnn    && step gnn    "$O/gnn.pt"    $T train --tag gnn --arm gnn --iters "$GNN_ITERS" --lr "$GNN_LR" --rollout 1 \
                                          --batch "$BATCH" --log-every "$LOGK" --threads "$THREADS"
has gnn_ro && step gnn_ro "$O/gnn_ro.pt" $T train --tag gnn_ro --arm gnn_ro --init gnn --iters "$RO_ITERS" \
                                          --batch "$BATCH" --log-every "$LOGR" --threads "$THREADS"
has g0     && step g0     "$O/g0.json"   $T fitg0 --batch "$BATCH" --threads "$THREADS"
has gnf0   && step gnf0   "$O/gnf0.pt"   $E init --nbatch "$INIT_BATCHES" --batch "$BATCH" --threads "$THREADS"
if has check && [ "$CHECK" = 1 ]; then
    step "check_$ARM" "$O/check_$ARM.json" $M check --arm "$ARM" --trk "$TRK" --batch "$BATCH" --threads "$THREADS"
    [ "${DRYRUN:-0}" = 1 ] || { echo "[gnif+] check: $(tr -d '\n' < "$O/check_$ARM.json" | cut -c1-600)"; }
fi
has gnif   && step "$TAG" "$O/$TAG.pt"   $M train --tag "$TAG" --arm "$ARM" --trk "$TRK" --iters "$ARM_ITERS" \
                                          --batch "$BATCH" --log-every "$LOGR" --threads "$THREADS"
has score || exit 0

# 7. score: gains are written A over B (+ = A better). The references of the KAI folder join when its raw score has
#    the same ICs and leads (IC_STRIDE=3, LEADS=10 of scripts/run_kai_plusplus.sh).
PP="blend_core_plus_u64+core_plus_u64_s1@kai_ro"
PAIRS="$TAG:gnn $TAG:gnn_ro gnn_ro:gnn gnn:kai gnn_ro:kai_ro $TAG:kai $TAG:kai_ro $TAG:$PP gnn:$GNN_CORE $TAG:$GNN_CORE"
step "$SC" "$O/$SC.json" $M score --name "$SC" --tags gnn gnn_ro "$TAG" --pairs $PAIRS --batch "$SCORE_BATCH" \
    --ic-stride "$IC_STRIDE" --leads "$LEADS" --threads "$THREADS"
[ "${DRYRUN:-0}" = 1 ] && exit 0
BP=("$TAG:gnn=$TAG + (GNN + tendency core, two tracks, EM output) vs the KAI GNN"
    "$TAG:gnn_ro=$TAG + vs the GNN with the same rollout fine-tuning (no core)"
    "gnn_ro:gnn=GNN with rollout fine-tuning vs the GNN"
    "gnn:kai=KAI GNN vs KAI (both single step, the same years)"
    "$TAG:kai=$TAG + vs KAI"
    "$TAG:kai_ro=$TAG + vs the fine-tuned KAI"
    "$TAG:$PP=$TAG + vs the ++ blend (fine-tuned KAI mixed with two cores)")
HAVE=$($PY - "$O/$SC.json" <<'PYEOF'
import json, sys
print(" ".join(json.load(open(sys.argv[1]))["arms"]))
PYEOF
)
KEEP=()
for p in "${BP[@]}"; do  # only the pairs whose two models are in the score (no references: the GNN rows alone)
    ab=${p%%=*}; a=${ab%%:*}; b=${ab##*:}
    case " $HAVE " in *" $a "*) case " $HAVE " in *" $b "*) KEEP+=("$p") ;; esac ;; esac
done
mkdir -p "$O/breakdown_$SC"
(cd "$PGCFM_REPO" && $PY scripts/eval_kai_breakdown.py "$O/$SC.json" "$O/${SC}_raw.npz" "$O/breakdown_$SC" \
    --stats "$B/stats.npz" "${KEEP[@]}" > "$O/breakdown_$SC/breakdown.txt" 2>&1) \
    || echo "[gnif+] breakdown failed, see $O/breakdown_$SC/breakdown.txt"
$PY "$HERE/report.py" "$O/$SC.json" "$TAG" | tee "$O/report_$SC.txt"
echo "[gnif+] done: $O/$SC.json, $O/breakdown_$SC/, $O/report_$SC.txt"
