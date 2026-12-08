#!/usr/bin/env bash
# gnp_kmsf_sb at 5.625 deg, 4 training years, CPU: the whole chain from the data to the score (2026-12-07).
#
#   0. data      ERA5 5.625 deg daily means 2012-2017 from WeatherBench2 (scripts/wb2_to_kai.py --daily-mean)
#   1. core      the FPK tendency core core_gngmz8 (flow_p_kenel_model: G(x) + Mori-Zwanzig memory 8 days, 2000 it);
#                its folder is GNN_BASE (stats.npz of 2012-2015 + the core)
#   2. gnn       the GNN alone, single step, 2000 it
#   3. g0, gnf0  the core's per-channel weight and the EMFlow output's start
#   4. gnp       two tracks (information-geometric read/write at the U-Net stations) + EMFlow + L0 projected write,
#                with the FPK core in the physical track, rollout [2, 3], 1000 it
#   5. score_gnn the GNN's 2017 rollouts (reference rows)
#   6. msf_gnp   gnp_msf_sb (gnn_msf.py, the reference blend)
#   7. kmsf_gnp  gnp_kmsf_sb (gnn_kmsf.py: + the kernel core = the record's transfer kernel on the forecast)
#   8. isl_gnp   the Kalman island between gnp and the core at day 5 (gnn_isl.py), blended the same way
#
#   FPK_REPO=../flow_p_kenel_model PGCFM_REPO=../physical_guide_flowmatching bash run_kmsf_5p625.sh
# Every step is skipped when its result exists; DRYRUN=1 prints the commands.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
export PGCFM_REPO=${PGCFM_REPO:?checkout of physical_guide_flowmatching (claude/project-thread-wjjayb)}
export FPK_REPO=${FPK_REPO:?checkout of flow_p_kenel_model (claude/project-thread-67xp1t)}
RUNS=${RUNS:-$PGCFM_REPO/runs}
export GNN_DATA=${GNN_DATA:-data/era5_5p625}
export GNN_BASE=${GNN_BASE:-$RUNS/kfc5}
export GNN_OUT=${GNN_OUT:-$GNN_BASE/gnn}
export GNN_CORE=${GNN_CORE:-core_gngmz8}
export GNN_TRAIN_YEARS=${GNN_TRAIN_YEARS:-"2012 2013 2014 2015"}
export GNN_VAL_YEAR=${GNN_VAL_YEAR:-2016} GNN_TEST_YEAR=${GNN_TEST_YEAR:-2017}
export GNN_ARCH=${GNN_ARCH:-5p625} GNN_DEVICE=${GNN_DEVICE:-cpu} GNN_CKPT=${GNN_CKPT:-0} EMF_LAM=${EMF_LAM:-0.01}
PY=${PY:-python}
THREADS=${THREADS:-4}; BATCH=${BATCH:-8}
CORE_ITERS=${CORE_ITERS:-2000}; GNN_ITERS=${GNN_ITERS:-2000}; ARM_ITERS=${ARM_ITERS:-1000}
SCORE_BATCH=${SCORE_BATCH:-4}; IC_STRIDE=${IC_STRIDE:-3}
KMSF_ARGS=${KMSF_ARGS:-}
STEPS=${STEPS:-"data core gnn g0 gnf0 gnp score_gnn msf_gnp kmsf_gnp isl_gnp"}
case "$GNN_DATA" in /*) D=$GNN_DATA ;; *) D=$PGCFM_REPO/$GNN_DATA ;; esac
O=$GNN_OUT; B=$GNN_BASE
[ "${DRYRUN:-0}" = 1 ] || mkdir -p "$O"
has() { case " $STEPS " in *" $1 "*) return 0 ;; *) return 1 ;; esac; }
step() {
    local name=$1 mark=$2; shift 2
    if [ -e "$mark" ]; then echo "[kmsf] $name: done, skipped"; return; fi
    if [ "${DRYRUN:-0}" = 1 ]; then echo "[dry] $name: $(printf '%q ' "$@")"; return; fi
    echo "[kmsf] $name: start $(date '+%m-%d %H:%M'), log $O/$name.log"
    "$@" >> "$O/$name.log" 2>&1 || { echo "[kmsf] $name FAILED, see $O/$name.log"; exit 1; }
    echo "[kmsf] $name: end $(date '+%m-%d %H:%M')"
}
YEARS="$GNN_TRAIN_YEARS $GNN_VAL_YEAR $GNN_TEST_YEAR"

has data && step data "$D/kaiday/$GNN_TEST_YEAR.npy" \
    $PY "$PGCFM_REPO/scripts/wb2_to_kai.py" --out "$D" --daily-mean --no-climode --years $YEARS
has core && step core "$B/$GNN_CORE.pt" $PY "$FPK_REPO/scripts/run_fpk.py" core --core-tag "$GNN_CORE" \
    --data-root "$D" --out "$B" --train-years $GNN_TRAIN_YEARS --iters "$CORE_ITERS" --threads "$THREADS" \
    -- --core-mem 8 --core-mz --curriculum 1 2 3 4 6 8 --resume
T="$PY $HERE/gnn_tend.py"; E="$PY $HERE/gnn_emf.py"; P="$PY $HERE/gnn_prj.py"
has gnn  && step gnn  "$O/gnn.pt"   $T train --tag gnn --arm gnn --iters "$GNN_ITERS" --lr 1e-3 --rollout 1 \
                                     --batch "$BATCH" --log-every 100 --threads "$THREADS"
has g0   && step g0   "$O/g0.json"  $T fitg0 --batch "$BATCH" --threads "$THREADS"
has gnf0 && step gnf0 "$O/gnf0.pt"  $E init --nbatch 64 --batch "$BATCH" --threads "$THREADS"
has gnp  && step check_gnp "$O/check_gnp.json" $P check --arm gnp --batch "$BATCH" --threads "$THREADS"
has gnp  && step gnp  "$O/gnp.pt"   $P train --tag gnp --arm gnp --iters "$ARM_ITERS" --batch "$BATCH" \
                                     --log-every 50 --threads "$THREADS"
has score_gnn && step score_gnn "$O/score_gnn.json" $T score --name score_gnn --tags gnn --no-refs --no-ablations \
                                     --batch "$SCORE_BATCH" --ic-stride "$IC_STRIDE" --threads "$THREADS"
has msf_gnp && step msf_gnp "$O/score_msf_gnp.json" $PY "$HERE/gnn_msf.py" --tag gnp --name score_msf_gnp \
                                     --refs score_gnn_raw.npz --batch "$SCORE_BATCH" --ic-stride "$IC_STRIDE" --threads "$THREADS"
has kmsf_gnp && step kmsf_gnp "$O/score_kmsf_gnp.json" $PY "$HERE/gnn_kmsf.py" --tag gnp --name score_kmsf_gnp \
                                     --refs score_gnn_raw.npz score_msf_gnp_raw.npz --batch "$SCORE_BATCH" \
                                     --ic-stride "$IC_STRIDE" --threads "$THREADS" $KMSF_ARGS
has isl_gnp && step isl_gnp "$O/score_isl_gnp.json" $PY "$HERE/gnn_isl.py" --tag gnp --name score_isl_gnp \
                                     --refs score_gnn_raw.npz score_kmsf_gnp_raw.npz --batch "$SCORE_BATCH" \
                                     --ic-stride "$IC_STRIDE" --threads "$THREADS"
echo "[kmsf] done: $O/score_kmsf_gnp.json, $O/score_isl_gnp.json"
