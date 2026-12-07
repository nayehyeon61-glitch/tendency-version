#!/usr/bin/env bash
# The combination of the experiments on the GNN version of KAI (gnp) at 5.625 deg, 4 training years, CPU (2026-12-07).
# Starts from the folder of run_kmsf_5p625.sh (GNN_BASE: stats.npz, the FPK core core_gngmz8; its gnn/gnn.pt = the
# GNN of 2000 iterations) and writes into GNN_OUT = GNN_BASE/gs.
#
#   1. gnn        the strong GNN: + GNN_MORE single-step iterations from the 2000-iteration GNN
#   2. coreB      the manifold core core_mfmz8 (flow_p_kenel_model pgcfm.manifold_core: exact spherical geometry of the
#                 data's rows, winds as tangent vectors, the generator on a learned metric), 2000 it
#   3. coreA      the functional core core_sfmz8 (pgcfm.sfno_core: L u + SFNO(u)), 2000 it, the control of 2.
#   4. gnn_ro     the strong GNN fine-tuned on 2- and 3-day rollouts (the measurement of the island, a blend ingredient)
#   5. gnpS       gnp (two tracks + EMFlow + projected write, the FPK core in the physical track) on the strong GNN
#   6. scores     the GNNs alone, gnpS blended (gnn_kmsf.py: msf_sb, kmsf_sb)
#   7. d3         the D3 Kalman island with the GNN as measurement (gnn_d3.py): the day-5 forecasts of gnn_ro for
#                 every day of the six years, the gain table on 2016, the second-stage core trained behind the island
#                 (1200 it), the chain's 10-day forecasts of 2016 / 2017
#   8. rolls      gnn_ro and the cores A, B alone, as blend ingredients; the cores alone scored (winds poleward of 60
#                 degrees apart), and on the 2.8125 degree grid with the same weights (GNN_DATA_FINE, test year only)
#   9. mix        every ingredient in one scale blend, and the arms without one of them (gnn_kmsf.py --extra / --arm)
#
#   FPK_REPO=../flow_p_kenel_model PGCFM_REPO=../physical_guide_flowmatching GNN_BASE=<runs>/kfc5 bash run_mix_5p625.sh
# Every step is skipped when its result exists; DRYRUN=1 prints the commands.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
export PGCFM_REPO=${PGCFM_REPO:?checkout of physical_guide_flowmatching (claude/project-thread-kpyvqu)}
export FPK_REPO=${FPK_REPO:?checkout of flow_p_kenel_model (claude/project-thread-kpyvqu)}
export GNN_DATA=${GNN_DATA:-data/era5_5p625}
GNN_DATA_FINE=${GNN_DATA_FINE:-data/era5_2p8125}
export GNN_BASE=${GNN_BASE:?the folder of run_kmsf_5p625.sh (stats.npz, core_gngmz8.pt, gnn/gnn.pt)}
export GNN_OUT=${GNN_OUT:-$GNN_BASE/gs}
export GNN_CORE=${GNN_CORE:-core_gngmz8}
export GNN_TRAIN_YEARS=${GNN_TRAIN_YEARS:-"2012 2013 2014 2015"}
export GNN_VAL_YEAR=${GNN_VAL_YEAR:-2016} GNN_TEST_YEAR=${GNN_TEST_YEAR:-2017}
export GNN_ARCH=${GNN_ARCH:-5p625} GNN_DEVICE=${GNN_DEVICE:-cpu} GNN_CKPT=${GNN_CKPT:-0} EMF_LAM=${EMF_LAM:-0.01}
PY=${PY:-python}
THREADS=${THREADS:-4}; BATCH=${BATCH:-8}
GNN_MORE=${GNN_MORE:-6000}; RO_ITERS=${RO_ITERS:-1000}; ARM_ITERS=${ARM_ITERS:-1000}
CORE_ITERS=${CORE_ITERS:-2000}; S2_ITERS=${S2_ITERS:-1200}
OLD=${OLD:-$GNN_BASE/gnn}   # the folder of run_kmsf_5p625.sh's GNN chain (the reference rows)
STEPS=${STEPS:-"gnn coreB coreA gnn_ro gnpS scores d3 rolls mix"}
O=$GNN_OUT; B=$GNN_BASE
[ "${DRYRUN:-0}" = 1 ] || mkdir -p "$O"
has() { case " $STEPS " in *" $1 "*) return 0 ;; *) return 1 ;; esac; }
step() {
    local name=$1 mark=$2; shift 2
    if [ -e "$mark" ]; then echo "[mix] $name: done, skipped"; return; fi
    if [ "${DRYRUN:-0}" = 1 ]; then echo "[dry] $name: $(printf '%q ' "$@")"; return; fi
    echo "[mix] $name: start $(date '+%m-%d %H:%M'), log $O/$name.log"
    "$@" >> "$O/$name.log" 2>&1 || { echo "[mix] $name FAILED, see $O/$name.log"; exit 1; }
    echo "[mix] $name: end $(date '+%m-%d %H:%M')"
}
T="$PY $HERE/gnn_tend.py"; E="$PY $HERE/gnn_emf.py"; P="$PY $HERE/gnn_prj.py"; D="$PY $HERE/gnn_d3.py"
core() {  # core <tag> <iterations> <options of run_kai_tendency.py ...>
    local tag=$1 it=$2; shift 2
    (cd "$FPK_REPO" && $PY scripts/run_fpk.py core --core-tag "$tag" --out "$B" --train-years $GNN_TRAIN_YEARS \
        --iters "$it" --threads "$THREADS" -- --core-mem 8 --core-mz "$@")
}

if has gnn && [ ! -e "$O/gnn.pt" ] && [ "${DRYRUN:-0}" != 1 ]; then cp "$OLD/gnn.pt" "$O/gnn_w.pt"; fi
has gnn    && step gnn    "$O/gnn.pt" $T train --tag gnn --arm gnn --init gnn_w --iters "$GNN_MORE" --lr 5e-4 \
                              --rollout 1 --batch "$BATCH" --log-every 250 --threads "$THREADS"
has coreB  && step coreB  "$B/core_mfmz8.pt" core core_mfmz8 "$CORE_ITERS" --curriculum 1 2 3 4 6 8 \
                              --core-trunk mfno --core-sfno-layers 3 --resume
has coreA  && step coreA  "$B/core_sfmz8.pt" core core_sfmz8 "$CORE_ITERS" --curriculum 1 2 3 4 6 8 \
                              --core-trunk sfno --resume
has gnn_ro && step gnn_ro "$O/gnn_ro.pt" $T train --tag gnn_ro --arm gnn --init gnn --iters "$RO_ITERS" \
                              --rollout 2 3 --batch "$BATCH" --log-every 100 --threads "$THREADS"
if has gnpS; then
    step g0        "$O/g0.json"        $T fitg0 --batch "$BATCH" --threads "$THREADS"
    step gnf0      "$O/gnf0.pt"        $E init --nbatch 64 --batch "$BATCH" --threads "$THREADS"
    step check_gnp "$O/check_gnp.json" $P check --arm gnp --batch "$BATCH" --threads "$THREADS"
    step gnpS      "$O/gnpS.pt"        $P train --tag gnpS --arm gnp --iters "$ARM_ITERS" --batch "$BATCH" \
                                           --log-every 50 --threads "$THREADS"
fi
if has scores; then
    [ -e "$O/gnnS.pt" ] || [ "${DRYRUN:-0}" = 1 ] || cp "$O/gnn.pt" "$O/gnnS.pt"   # the strong GNN's row name
    step score_gnn "$O/score_gnn.json" $T score --name score_gnn --tags gnnS gnn_ro --no-refs --no-ablations \
        --batch 4 --ic-stride 3 --threads "$THREADS"
    step kmsf_gnpS "$O/score_kmsf_gnpS.json" $PY "$HERE/gnn_kmsf.py" --tag gnpS --name score_kmsf_gnpS \
        --refs score_gnn_raw.npz "$OLD/score_kmsf_gnp_raw.npz" "$OLD/score_gnn_raw.npz" \
        --pairs gnpS_kmsf_sb:gnp_kmsf_sb gnpS_msf_sb:gnp_msf_sb gnpS:gnp gnnS:gnn gnn_ro:gnnS gnpS_kmsf_sb:gnnS \
                gnpS_kmsf_sb:gnn_ro --batch 4 --ic-stride 3 --threads "$THREADS"
fi
if has d3; then
    TAB="$B/kal_tab_d3_${GNN_CORE}_gnn_ro_5_${GNN_VAL_YEAR}.npz"
    step meas  "$B/meas5_gnn_ro_${GNN_TEST_YEAR}.npy" $D meas --tag gnn_ro \
        --years $GNN_TRAIN_YEARS $GNN_VAL_YEAR $GNN_TEST_YEAR --threads "$THREADS"
    step table "$TAB" $D table --meas gnn_ro --threads "$THREADS"
    # the first stage is saved under --core-tag (a copy of the frozen core), the trained second stage under --joint-tag
    step s2    "$B/core_s2g.pt" core core_s1keep "$S2_ITERS" --init "$GNN_CORE" --joint "$GNN_CORE" \
        --joint-tag core_s2g --joint-freeze --joint-kalman meas --kal-fixed --kal-table "$TAB" \
        --kal-meas "$B/meas5_gnn_ro" --curriculum 2 4 5 5 --core-lr 3e-4
    step fore  "$O/d3g_${GNN_TEST_YEAR}.npy" $D fore --meas gnn_ro --stage2 core_s2g --name d3g --threads "$THREADS"
fi
if has rolls; then
    step roll_gro "$O/gro_${GNN_TEST_YEAR}.npy" $D roll --tag gnn_ro --name gro --threads "$THREADS"
    step roll_cA  "$O/cA_${GNN_TEST_YEAR}.npy"  $D roll --core core_sfmz8 --name cA --threads "$THREADS"
    step roll_cB  "$O/cB_${GNN_TEST_YEAR}.npy"  $D roll --core core_mfmz8 --name cB --threads "$THREADS"
    for c in "$GNN_CORE" core_sfmz8 core_mfmz8; do
        step "xfer_${c}_32" "$O/xfer_${c}_32.json" $D xfer --core "$c" --years "$GNN_TEST_YEAR" --threads "$THREADS"
        GNN_DATA=$GNN_DATA_FINE step "xfer_${c}_64" "$O/xfer_${c}_64.json" $D xfer --core "$c" \
            --years "$GNN_TEST_YEAR" --batch 4 --threads "$THREADS"
    done
fi
has mix && step mix "$O/score_mix_gnpS.json" $PY "$HERE/gnn_kmsf.py" --tag gnpS --name score_mix_gnpS \
    --extra d3=d3g gro=gro cA=cA cB=cB \
    --arm mix_sb=g,c,k0,kT,d3,gro,cA,cB mix_nod3=g,c,k0,kT,gro,cA,cB mix_nogro=g,c,k0,kT,d3,cA,cB \
          mix_noAB=g,c,k0,kT,d3,gro mix_nok=g,c,d3,gro,cA,cB mix_d3=g,c,k0,kT,d3 mix_B=g,c,k0,kT,cB mix_A=g,c,k0,kT,cA \
    --refs score_gnn_raw.npz "$OLD/score_kmsf_gnp_raw.npz" "$OLD/score_gnn_raw.npz" \
    --pairs gnpS_mix_sb:gnp_kmsf_sb gnpS_mix_sb:gnpS_mix_nod3 gnpS_mix_sb:gnpS_mix_nogro gnpS_mix_sb:gnpS_mix_noAB \
            gnpS_mix_sb:gnpS_mix_nok gnpS_mix_B:gnpS_mix_A cB:cA cB:${GNN_CORE}_alone d3g:${GNN_CORE}_alone \
    --batch 4 --ic-stride 3 --threads "$THREADS"
echo "[mix] done: $O/score_mix_gnpS.json"
