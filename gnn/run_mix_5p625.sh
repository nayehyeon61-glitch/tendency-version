#!/usr/bin/env bash
# The combination of the experiments on the GNN version of KAI (gnp) at 5.625 deg, 4 training years, CPU (2026-12-07).
# Starts from the folder of run_kmsf_5p625.sh (GNN_BASE: stats.npz, the FPK core core_gngmz8; its gnn/gnn.pt = the
# GNN of 2000 iterations) and writes into GNN_OUT = GNN_BASE/gs (the two-core gnp into GNN_OUT2 = GNN_BASE/gs2).
#
#   1. gnn        the strong GNN: + GNN_MORE single-step iterations from the 2000-iteration GNN (8,000 in all)
#   2. coreB      the manifold core core_mfmz8 (flow_p_kenel_model pgcfm.manifold_core: exact spherical geometry of the
#                 data's rows, winds as tangent vectors, the generator on a learned metric), 2000 it
#   3. coreBchk   the cores alone (winds poleward of 60 degrees apart), the same weights on the 2.8125 degree grid
#                 (GNN_DATA_FINE, test year only), the learned geometry (gnn_d3.py geom, plot_geom.py), B's rollouts
#   4. gnn16      the strong GNN extended by GNN_MORE2 iterations (16,000 in all, the 8x of the strong KAI);
#                 gnn.pt becomes the extended GNN, the 8,000-iteration one is kept as gnn8k.pt
#   5. gnn_ro     the strong GNN fine-tuned on 2- and 3-day rollouts (the measurement of the island, a blend ingredient)
#   6. gnpS       gnp (two tracks + EMFlow + projected write, the FPK core in the physical track) on the strong GNN
#   7. scores     the GNNs alone, gnpS blended (gnn_kmsf.py: msf_sb, kmsf_sb)
#   8. d3         the D3 Kalman island with the GNN as measurement (gnn_d3.py): the day-5 forecasts of gnn_ro for
#                 every day of the six years, the gain table on 2016, the second-stage core trained behind the island
#                 (1200 it), the chain's 10-day forecasts of 2016 / 2017
#   9. mix1       gnn_ro's rollouts; every ingredient in one scale blend and the arms without one of them
#                 (gnn_kmsf.py --extra / --arm)
#  10. lag        the lagged ensemble: gnpS and the D3 chain from the ICs 1-4 days earlier for the same valid days
#                 (gnn_d3.py --lag), each and their means as blend ingredients
#  11. ens        members at the island (gnn_d3.py ens: x_a +- alpha e, e = analysis errors of other days of the
#                 validation year; the second stage carries each, days 6-10 = the members' mean): what a sampler
#                 of the analysis error (e.g. flow matching) placed at the island could add at most; alone and
#                 in the blend
#  12. gnp2       gnp with two cores in the physical track (GNN_CORE2 = core_mfmz8: gnn_tend.py fitw2), trained and
#                 blended with the same ingredients
#  13. d3B        the D3 island built on the manifold core (B -> island -> a second stage of B trained behind it),
#                 blended next to the CNN core's island
#  14. pers       persistence ingredients (gnn_d3.py pers: the IC's anomaly, the mean anomaly of the last 5 / 15 / 30
#                 days, kept for 10 days), in the blend
#  15. s2L        the second stage trained against the large scales only (run_kai_tendency.py --joint-lk 3 0.1: the
#                 zonal wavenumbers 0-3 of its error + 0.1 x the full MSE; the day-10 diagnosis: the unpredictable
#                 small scales act as label noise), its chain and the blend
#  16. coreA      the functional core core_sfmz8 (pgcfm.sfno_core: L u + SFNO(u)), 2000 it, the control of 2.; alone,
#                 on the fine grid, its rollouts
#  17. mix2       the blend with both functional cores (the share of A against B)
#  (diagnostics, not steps: ../../diag10.py-like gnn_scale.py --names d3g gL0 gro, the skill by wavenumber group;
#   gnn_fma.py, the large-scale adapter, see README_mix.md result 8)
#
#   FPK_REPO=../flow_p_kenel_model PGCFM_REPO=../physical_guide_flowmatching GNN_BASE=<runs>/kfc5 bash run_mix_5p625.sh
# Every step is skipped when its result exists; DRYRUN=1 prints the commands. One job at a time: a core's training
# takes 6-8 GB, and a second job next to a training slows it several times (4 CPUs).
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
GNN_MORE=${GNN_MORE:-6000}; GNN_MORE2=${GNN_MORE2:-8000}; RO_ITERS=${RO_ITERS:-1000}; ARM_ITERS=${ARM_ITERS:-1000}
CORE_ITERS=${CORE_ITERS:-2000}; S2_ITERS=${S2_ITERS:-1200}
OLD=${OLD:-$GNN_BASE/gnn}   # the folder of run_kmsf_5p625.sh's GNN chain (the reference rows)
O2=${GNN_OUT2:-$GNN_BASE/gs2}; CORE2=${CORE2:-core_mfmz8}
STEPS=${STEPS:-"gnn coreB coreBchk gnn16 gnn_ro gnpS scores d3 mix1 lag ens gnp2 pers s2L d3B coreA mix2"}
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
xfer() {  # a core alone on the training grid and, with the same weights, on the fine grid
    step "xfer_${1}_32" "$O/xfer_${1}_32.json" $D xfer --core "$1" --years "$GNN_TEST_YEAR" --threads "$THREADS"
    GNN_DATA=$GNN_DATA_FINE step "xfer_${1}_64" "$O/xfer_${1}_64.json" $D xfer --core "$1" \
        --years "$GNN_TEST_YEAR" --batch 4 --threads "$THREADS"
}
if has coreBchk; then
    xfer "$GNN_CORE"; xfer core_mfmz8
    step geom    "$O/geom_core_mfmz8.npz" $D geom --core core_mfmz8 --years "$GNN_TEST_YEAR" --ic-stride 6 \
        --threads "$THREADS"
    step roll_cB "$O/cB_${GNN_TEST_YEAR}.npy" $D roll --core core_mfmz8 --name cB --threads "$THREADS"
fi
if has gnn16; then
    step gnn16 "$O/gnn16.pt" $T train --tag gnn16 --arm gnn --init gnn --iters "$GNN_MORE2" --lr 5e-4 \
        --rollout 1 --batch "$BATCH" --log-every 250 --threads "$THREADS"
    if [ "${DRYRUN:-0}" != 1 ] && [ ! -e "$O/gnn16.done" ]; then
        [ -e "$O/gnn8k.pt" ] || cp "$O/gnn.pt" "$O/gnn8k.pt"
        cp "$O/gnn16.pt" "$O/gnn.pt.tmp" && mv "$O/gnn.pt.tmp" "$O/gnn.pt" && touch "$O/gnn16.done"
    fi
fi
has gnn_ro && step gnn_ro "$O/gnn_ro.pt" $T train --tag gnn_ro --arm gnn --init gnn --iters "$RO_ITERS" \
                              --rollout 2 3 --batch "$BATCH" --log-every 100 --threads "$THREADS"
gnp() {  # gnp <tag>: the EMFlow start and the projected-write arm in GNN_OUT (the cores of the environment)
    step g0        "$GNN_OUT/g0.json"        $T fitg0 --batch "$BATCH" --threads "$THREADS"
    step gnf0      "$GNN_OUT/gnf0.pt"        $E init --nbatch 64 --batch "$BATCH" --threads "$THREADS"
    step check_gnp "$GNN_OUT/check_gnp.json" $P check --arm gnp --batch "$BATCH" --threads "$THREADS"
    step "$1"      "$GNN_OUT/$1.pt"          $P train --tag "$1" --arm gnp --iters "$ARM_ITERS" --batch "$BATCH" \
                                                 --log-every 50 --threads "$THREADS"
}
has gnpS && gnp gnpS
REFS="score_gnn_raw.npz $OLD/score_kmsf_gnp_raw.npz $OLD/score_gnn_raw.npz"
if has scores; then
    [ -e "$O/gnnS.pt" ] || [ "${DRYRUN:-0}" = 1 ] || cp "$O/gnn.pt" "$O/gnnS.pt"   # the strong GNN's row name
    step score_gnn "$O/score_gnn.json" $T score --name score_gnn --tags gnnS gnn_ro --no-refs --no-ablations \
        --batch 4 --ic-stride 3 --threads "$THREADS"
    step kmsf_gnpS "$O/score_kmsf_gnpS.json" $PY "$HERE/gnn_kmsf.py" --tag gnpS --name score_kmsf_gnpS \
        --refs $REFS \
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
        --kal-meas "$B/meas5_gnn_ro" --curriculum 2 4 5 5 --core-lr 3e-4 --resume
    step fore  "$O/d3g_${GNN_TEST_YEAR}.npy" $D fore --meas gnn_ro --stage2 core_s2g --name d3g --threads "$THREADS"
fi
MIX="mix_sb=g,c,k0,kT,d3,gro,cB mix_nod3=g,c,k0,kT,gro,cB mix_nogro=g,c,k0,kT,d3,cB mix_noB=g,c,k0,kT,d3,gro"
MIX="$MIX mix_nok=g,c,d3,gro,cB mix_d3=g,c,k0,kT,d3"
if has mix1; then
    step roll_gro "$O/gro_${GNN_TEST_YEAR}.npy" $D roll --tag gnn_ro --name gro --threads "$THREADS"
    step mix1 "$O/score_mix1_gnpS.json" $PY "$HERE/gnn_kmsf.py" --tag gnpS --name score_mix1_gnpS \
        --extra d3=d3g gro=gro cB=cB --arm $MIX mix_B=g,c,k0,kT,cB --refs $REFS \
        --pairs gnpS_mix_sb:gnp_kmsf_sb gnpS_mix_sb:gnpS_mix_nod3 gnpS_mix_sb:gnpS_mix_nogro gnpS_mix_sb:gnpS_mix_noB \
                gnpS_mix_sb:gnpS_mix_nok cB:${GNN_CORE}_alone d3g:${GNN_CORE}_alone d3g:gro \
        --batch 4 --ic-stride 3 --threads "$THREADS"
fi
KM="$PY $HERE/gnn_kmsf.py --tag gnpS"
if has lag; then
    LB="g,c,k0,kT,d3,cB"
    for m in 1 2 3 4; do
        step "fore_dL$m" "$O/dL${m}_${GNN_TEST_YEAR}.npy" $D fore --meas gnn_ro --stage2 core_s2g --lag $m \
            --name "dL$m" --threads "$THREADS"
        step "roll_gL$m" "$O/gL${m}_${GNN_TEST_YEAR}.npy" $D roll --tag gnpS --lag $m --name "gL$m" \
            --threads "$THREADS"
    done
    step avg_dLa "$O/dLa_${GNN_TEST_YEAR}.npy" $D avg --names dL1 dL2 dL3 dL4 --name dLa
    step avg_gLa "$O/gLa_${GNN_TEST_YEAR}.npy" $D avg --names gL1 gL2 gL3 gL4 --name gLa
    step lag "$O/score_lag_gnpS.json" $KM --name score_lag_gnpS \
        --extra d3=d3g cB=cB gL1=gL1 gL2=gL2 gL3=gL3 gL4=gL4 dL1=dL1 dL2=dL2 dL3=dL3 dL4=dL4 gLa=gLa dLa=dLa \
        --arm lag_sb=$LB,gL1,gL2,gL3,gL4,dL1,dL2,dL3,dL4 laga_sb=$LB,gLa,dLa lag1_sb=$LB,gL1,dL1 \
              lag13_sb=$LB,gL1,gL3,dL1,dL3 lagd_sb=$LB,dL1,dL2,dL3,dL4 lagg_sb=$LB,gL1,gL2,gL3,gL4 \
        --refs score_mix1_gnpS_raw.npz $REFS \
        --pairs gnpS_lag_sb:gnpS_mix_sb gnpS_laga_sb:gnpS_mix_sb gnpS_lag1_sb:gnpS_mix_sb \
                gnpS_lag13_sb:gnpS_mix_sb gnpS_lagd_sb:gnpS_mix_sb gnpS_lagg_sb:gnpS_mix_sb \
                gnpS_lag_sb:gnpS_laga_sb gnpS_lag_sb:gnp_kmsf_sb \
        --batch 4 --ic-stride 3 --threads "$THREADS"
fi
if has ens; then
    EN="$D ens --meas gnn_ro --stage2 core_s2g --threads $THREADS"
    step ens0 "$O/d3E0_${GNN_TEST_YEAR}.npy" $EN --alpha 0 --pairs 1 --name d3E0 --years "$GNN_TEST_YEAR"  # = d3g
    step ens1 "$O/d3E_${GNN_TEST_YEAR}.npy"  $EN --alpha 1 --pairs 8 --name d3E
    step ensh "$O/d3Eh_${GNN_TEST_YEAR}.npy" $EN --alpha 0.5 --pairs 8 --name d3Eh
    step mixens "$O/score_ens_gnpS.json" $KM --name score_ens_gnpS \
        --extra d3=d3g gro=gro cB=cB d3E=d3Eh d3E1=d3E \
        --arm mixr_sb=g,c,k0,kT,d3,gro,cB ens_sb=g,c,k0,kT,d3E,gro,cB ensx_sb=g,c,k0,kT,d3,d3E,gro,cB \
              ens1_sb=g,c,k0,kT,d3E1,gro,cB \
        --refs score_mix1_gnpS_raw.npz $REFS \
        --pairs gnpS_ens_sb:gnpS_mix_sb gnpS_ensx_sb:gnpS_mix_sb gnpS_ens1_sb:gnpS_mix_sb \
                gnpS_mixr_sb:gnpS_mix_sb d3Eh:d3g d3E:d3g \
        --batch 4 --ic-stride 3 --threads "$THREADS"
fi
if has gnp2; then  # the same chain with two cores in the physical track, in its own folder
    if [ "${DRYRUN:-0}" != 1 ]; then
        mkdir -p "$O2"
        for f in gnn.pt gnn_ro.pt score_gnn_raw.npz score_mix1_gnpS_raw.npz; do ln -sf "$O/$f" "$O2/$f"; done
        for f in "$O"/kernel_rec_*.pt "$O"/d3g_*.npy "$O"/gro_*.npy "$O"/cB_*.npy; do ln -sf "$f" "$O2/"; done
    fi
    (
        export GNN_OUT=$O2 GNN_CORE2=$CORE2; O=$O2
        step fitw2 "$O2/core2_w.json" $T fitw2 --batch "$BATCH" --threads "$THREADS"
        gnp gnp2
        step mix_gnp2 "$O2/score_mix_gnp2.json" $PY "$HERE/gnn_kmsf.py" --tag gnp2 --name score_mix_gnp2 \
            --extra d3=d3g gro=gro cB=cB --arm $MIX --refs score_mix1_gnpS_raw.npz $REFS \
            --pairs gnp2_mix_sb:gnpS_mix_sb gnp2_kmsf_sb:gnpS_kmsf_sb gnp2_msf_sb:gnpS_msf_sb gnp2:gnpS \
                    gnp2_mix_sb:gnp_kmsf_sb gnp2_mix_sb:gnp2_mix_nod3 gnp2_mix_sb:gnp2_mix_nogro \
                    gnp2_mix_sb:gnp2_mix_noB gnp2_mix_sb:gnp2_mix_nok \
                    "${GNN_CORE}+${CORE2}_alone:${GNN_CORE}_alone" \
            --batch 4 --ic-stride 3 --threads "$THREADS"
    )
fi
if has pers; then
    step pers "$O/p30_${GNN_TEST_YEAR}.npy" $D pers --win 1 5 15 30 --name p
    step mixpers "$O/score_pers_gnpS.json" $KM --name score_pers_gnpS --extra d3=d3g gro=gro cB=cB p1=p1 p5=p5 p15=p15 p30=p30 \
        --arm per_sb=g,c,k0,kT,d3,gro,cB,p1,p5,p15,p30 per1_sb=g,c,k0,kT,d3,gro,cB,p1 per5_sb=g,c,k0,kT,d3,gro,cB,p5 \
              per30_sb=g,c,k0,kT,d3,gro,cB,p30 per530_sb=g,c,k0,kT,d3,gro,cB,p5,p30 \
        --refs score_mix1_gnpS_raw.npz $REFS \
        --pairs gnpS_per_sb:gnpS_mix_sb gnpS_per1_sb:gnpS_mix_sb gnpS_per5_sb:gnpS_mix_sb gnpS_per30_sb:gnpS_mix_sb \
                gnpS_per530_sb:gnpS_mix_sb \
        --batch 4 --ic-stride 3 --threads "$THREADS"
fi
if has s2L; then  # the second stage against the large scales only
    step s2L "$B/core_s2L.pt" core core_s1keepL "$S2_ITERS" --init "$GNN_CORE" --joint "$GNN_CORE" \
        --joint-tag core_s2L --joint-freeze --joint-kalman meas --kal-fixed \
        --kal-table "${TAB:-$B/kal_tab_d3_${GNN_CORE}_gnn_ro_5_${GNN_VAL_YEAR}.npz}" \
        --kal-meas "$B/meas5_gnn_ro" --curriculum 2 4 5 5 --core-lr 3e-4 --joint-lk 3 0.1 --resume
    step foreL "$O/d3L_${GNN_TEST_YEAR}.npy" $D fore --meas gnn_ro --stage2 core_s2L --name d3L --threads "$THREADS"
    step mixL "$O/score_mixL_gnpS.json" $KM --name score_mixL_gnpS --extra d3=d3g gro=gro cB=cB d3L=d3L \
        --arm mixL_sb=g,c,k0,kT,d3,gro,cB,d3L mixLr_sb=g,c,k0,kT,d3L,gro,cB \
        --refs score_mix1_gnpS_raw.npz $REFS --pairs gnpS_mixL_sb:gnpS_mix_sb gnpS_mixLr_sb:gnpS_mix_sb d3L:d3g \
        --batch 4 --ic-stride 3 --threads "$THREADS"
fi
if has d3B; then  # the island on the manifold core: B's own gain table, a second stage of B trained behind it
    TABB="$B/kal_tab_d3_core_mfmz8_gnn_ro_5_${GNN_VAL_YEAR}.npz"
    GNN_CORE=core_mfmz8 step tableB "$TABB" $D table --meas gnn_ro --threads "$THREADS"
    step s2B "$B/core_s2B.pt" core core_s1keepB "$S2_ITERS" --core-trunk mfno --core-sfno-layers 3 \
        --init core_mfmz8 --joint core_mfmz8 --joint-tag core_s2B --joint-freeze --joint-kalman meas --kal-fixed \
        --kal-table "$TABB" --kal-meas "$B/meas5_gnn_ro" --curriculum 2 4 5 5 --core-lr 3e-4 --resume
    GNN_CORE=core_mfmz8 step foreB "$O/d3B_${GNN_TEST_YEAR}.npy" $D fore --meas gnn_ro --stage2 core_s2B \
        --name d3B --threads "$THREADS"
    step mix3 "$O/score_mix3_gnpS.json" $KM --name score_mix3_gnpS --extra d3=d3g d3B=d3B cB=cB \
        --arm mix3_sb=g,c,k0,kT,d3,d3B,cB mix3_nod3B=g,c,k0,kT,d3,cB mix3_nod3=g,c,k0,kT,d3B,cB \
              mix3_noB=g,c,k0,kT,d3,d3B mix3_d=g,c,d3,d3B \
        --refs score_mix1_gnpS_raw.npz $REFS \
        --pairs gnpS_mix3_sb:gnpS_mix_sb gnpS_mix3_sb:gnpS_mix3_nod3B gnpS_mix3_sb:gnpS_mix3_nod3 \
                gnpS_mix3_sb:gnpS_mix3_noB d3B:d3g gnpS_mix3_sb:gnp_kmsf_sb \
        --batch 4 --ic-stride 3 --threads "$THREADS"
fi
if has coreA; then
    step coreA   "$B/core_sfmz8.pt" core core_sfmz8 "$CORE_ITERS" --curriculum 1 2 3 4 6 8 --core-trunk sfno --resume
    xfer core_sfmz8
    step roll_cA "$O/cA_${GNN_TEST_YEAR}.npy" $D roll --core core_sfmz8 --name cA --threads "$THREADS"
fi
has mix2 && step mix2 "$O/score_mix2_gnpS.json" $PY "$HERE/gnn_kmsf.py" --tag gnpS --name score_mix2_gnpS \
    --extra d3=d3g d3B=d3B gro=gro cA=cA cB=cB \
    --arm mix2_sb=g,c,k0,kT,d3,gro,cA,cB mix2_noA=g,c,k0,kT,d3,gro,cB mix2_noB=g,c,k0,kT,d3,gro,cA \
          mix2_noAB=g,c,k0,kT,d3,gro mix_A=g,c,k0,kT,cA mix_B=g,c,k0,kT,cB \
          mix3_noB=g,c,k0,kT,d3,d3B mix4_A=g,c,k0,kT,d3,d3B,cA \
    --refs score_mix1_gnpS_raw.npz $REFS \
    --pairs gnpS_mix2_sb:gnpS_mix_sb gnpS_mix2_sb:gnpS_mix2_noA gnpS_mix2_sb:gnpS_mix2_noB gnpS_mix2_sb:gnpS_mix2_noAB \
            gnpS_mix_B:gnpS_mix_A cB:cA cA:${GNN_CORE}_alone cB:${GNN_CORE}_alone gnpS_mix4_A:gnpS_mix3_noB \
    --batch 4 --ic-stride 3 --threads "$THREADS"
echo "[mix] done: $O/score_mix1_gnpS.json $O/score_lag_gnpS.json $O/score_ens_gnpS.json $O2/score_mix_gnp2.json $O/score_mix3_gnpS.json $O/score_mix2_gnpS.json"
