#!/usr/bin/env bash
# kg + : the best combination of the 5.625 deg / 4-year experiments (Kalman graph 687.7 / ACC 0.453, 2026-12-14)
# rebuilt with WIDER networks at KAI's resolution (1.5 deg daily means, 121 x 240) on the 32 training years 1980-2011
# (validation 2016 = the blend's fit year, test 2017). README_kg_plus.md has the commands from git clone on.
#
#   the worlds of the Kalman graph (each a stored 10-day forecast of the same initial days)
#     m<W>   for every GNN width W of WIDTHS: GNN (GNN_ITERS) -> gnn_ro (rollouts 2-3) -> gnpS (GNN + the tendency
#            core on two tracks, projected write) -> 16 antithetic members (2016 one-day errors x 0.7) -> their mean
#     d3m    the island of the tendency core CORE: core days 1-5 -> Kalman analysis at day 5 with the widest m<W> as
#            the measurement -> the trained second stage CORE_s2 days 6-10
#     d3B    the same island on the manifold core COREB with the widest gnn_ro as the measurement (COREB_s2 behind it)
#     nc2, nc6   N-core's pure dynamical cores (E2; v6 = 4 members with its Pi field fitted on training years)
#     clim   climatology
#   kgp = the Kalman graph of them all: per lead, spherical-harmonic band and channel, the ridged BLUE weights
#         fitted on 2016 (gnn_kg.py), applied to 2017 on all 67 channels.
#   EXTRA_YEARS="2012 2013 2014 2015": every world also forecasts these out-of-sample years (one step a year, the
#         2016 / 2017 results untouched) and the graph is fitted on them and 2016 (KG_FIT_YEARS): ~600 forecasts
#         instead of ~120, for the graph and for gnn_tfb.py (TFB_FIT_YEARS).
#
#   wider than the 5.625 deg best:  GNN hidden 192 and 384 (the 1.5 deg KAI GNN is 192: 1p5, 1p5w384)
#                                   tendency core U-Net 96/160/224 (the 32-year core_plus_u64 is 64/128/192)
#                                   manifold core width 64, degrees < 64 (5.625 deg: 32, 32)
#
# Steps (STEPS, in this order; every step is skipped when its result exists, trainings resume from .part files):
#   core    the tendency core CORE (FPK_REPO's run_fpk.py core = PG-CFM's trainer)   CORE_ITERS
#   coreB   the manifold core COREB                                                COREB_ITERS
#   gnn     per width: gnn, gnn_ro (no core needed: can run next to core / coreB)
#   gnp     per width: g0, gnf0, check_gnp, gnpS, resid, members m7a + m7b -> m7_16
#   islands meas (the widest gnn_ro's day 5 for every day of the training, validation and test years), the gain
#           tables, the second stages CORE_s2 / COREB_s2 (S2_ITERS), d3m, d3B
#   ncore   (NCORE_REPO set) N-core's data at 5.625 deg, the Pi-field fit, nc2, nc6
#   kg      the Kalman graph: fit (KG_FIT_YEARS, default 2016), apply (2017), score; the leave-one-out sets on z500
#   timing  (only when named) 20 iterations of every training at full size: s/it, GPU memory, the hours they mean
#
#   PGCFM_REPO=... FPK_REPO=... bash gnn/run_kg_plus.sh                 # everything
#   STEPS="core coreB" bash ...  /  STEPS="gnn ncore" bash ...           # two sessions side by side, then the rest
#   STEPS=timing bash ...                                                # how long will it take?
#   SMOKE=1 GNN_DEVICE=cpu GNN_DATA=<tiny 1.5 deg data> KGP=<folder> ... # tiny nets, a few iterations: every step
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
export PGCFM_REPO=${PGCFM_REPO:?the checkout of physical_guide_flowmatching (branch claude/project-thread-7ur17n)}
export FPK_REPO=${FPK_REPO:?the checkout of flow_p_kenel_model (branch claude/project-thread-7ur17n)}
abs() { case "$1" in /*) echo "$1" ;; *) echo "$PGCFM_REPO/$1" ;; esac; }
export GNN_DATA=$(abs "${GNN_DATA:-data/era5_1p5_daily}")
KAI32=${KAI32-runs/kaiplus_1p5_daily_32y}         # its stats.npz is the normalization (empty: made by step core)
KGP=$(abs "${KGP:-runs/kgplus_1p5_32y}")
export GNN_BASE=$KGP
export GNN_TRAIN_YEARS=${GNN_TRAIN_YEARS:-1980-2011} GNN_VAL_YEAR=${GNN_VAL_YEAR:-2016} GNN_TEST_YEAR=${GNN_TEST_YEAR:-2017}
export GNN_DEVICE=${GNN_DEVICE:-cuda} GNN_CKPT=${GNN_CKPT:-1} EMF_LAM=${EMF_LAM:-0.01}
PY=${PY:-python}
TH=${THREADS:-8}; BATCH=${BATCH:-8}; CORE_BATCH=${CORE_BATCH:-8}
WIDTHS=${WIDTHS:-"192 384"}
CORE=${CORE:-core_kgp_u96}
CORE_OPTS=${CORE_OPTS:-"--core-trunk unet --core-unet-dims 96 160 224 --core-mem-ch 48 --core-mem-enc 128"}
COREB=${COREB:-core_kgp_mf64}
COREB_OPTS=${COREB_OPTS:-"--core-trunk mfno --core-sfno-layers 3 --core-sfno-width 64 --core-sfno-lmax 64"}
CORE_ITERS=${CORE_ITERS:-24000}; COREB_ITERS=${COREB_ITERS:-12000}; S2_ITERS=${S2_ITERS:-1200}
GNN_ITERS=${GNN_ITERS:-160000}; GNN_LR=${GNN_LR:-1e-3}; RO_ITERS=${RO_ITERS:-1000}; ARM_ITERS=${ARM_ITERS:-1000}
MEMBERS=${MEMBERS:-8}                              # per group (two groups, antithetic pairs): 16 in all
LOGK=${LOGK:-1000}; LOGR=${LOGR:-50}; LOGC=${LOGC:-250}; INIT_BATCHES=${INIT_BATCHES:-64}
NCORE_REPO=${NCORE_REPO:-}                         # empty: no N-core worlds
NC_DATA=${NC_DATA:-${NCORE_REPO:+$NCORE_REPO/data/era5_5p625_daily}}
NC_FIT_YEARS=${NC_FIT_YEARS:-2008-2011}; NC_CLIM_YEARS=${NC_CLIM_YEARS:-2008-2011}; NC_LIMIT=${NC_LIMIT:-0}
NC_PI_STRIDE=${NC_PI_STRIDE:-2}; NC_PI_LIMIT=${NC_PI_LIMIT:-0}  # Pi field samples: day pairs every 2*stride days
EXTRA_YEARS=${EXTRA_YEARS:-}  # e.g. "2012 2013 2014 2015": every world also forecasts these years (outside the training,
# validation and test years), one step a year, and the Kalman graph is fitted on them with the validation year
KG_FIT_YEARS=${KG_FIT_YEARS:-$(echo $EXTRA_YEARS $GNN_VAL_YEAR)}
STEPS=${STEPS:-"core coreB gnn gnp islands ncore kg"}
if [ "${SMOKE:-0}" = 1 ]; then
    WIDTHS=${SMOKE_WIDTHS:-"24 32"}
    CORE_OPTS="--core-trunk unet --core-unet-dims 16 24 32 --core-mem-ch 12 --core-mem-enc 24"
    COREB_OPTS="--core-trunk mfno --core-sfno-layers 1 --core-sfno-width 8 --core-sfno-lmax 16 --core-mf-blocks 1"
    CORE_ITERS=2; COREB_ITERS=2; S2_ITERS=2; GNN_ITERS=4; RO_ITERS=2; ARM_ITERS=4; MEMBERS=2
    BATCH=2; CORE_BATCH=1; LOGK=2; LOGR=2; LOGC=1; INIT_BATCHES=2; TH=${THREADS_SMOKE:-4}; GNN_CKPT=1
    NC_PI_STRIDE=30; NC_PI_LIMIT=12  # 12 days spread over the year: the annual cycle fit needs more than 2 days
    export GNN_KG_NAN_TO_CLIM=1  # members of 4-iteration nets overflow by day 7: the graph uses climatology there
    export GNN_FM_BUF=3  # the member sampler skips +-12 days around the valid day: a 24-day smoke year has none
fi
if [ "${SMOKE:-0}" = 1 ]; then  # the GNN net of a width (gnn_cfg.ARCHS)
    arch_of() { [ "$1" = "$(echo $WIDTHS | awk '{print $1}')" ] && echo smoke || echo smokew; }
else
    arch_of() { [ "$1" = 192 ] && echo 1p5 || echo "1p5w$1"; }
fi
WM=$(echo $WIDTHS | tr ' ' '\n' | sort -n | tail -1)  # the widest width: the islands' measurement
YEARS=$($PY -c "import sys; sys.path.insert(0, sys.argv[1]); import gnn_cfg as C; print(*C.TRAIN_YEARS)" "$HERE")
for y in $EXTRA_YEARS; do
    case " $YEARS $GNN_VAL_YEAR $GNN_TEST_YEAR " in
        *" $y "*) echo "[kg+] EXTRA_YEARS: $y is a training, validation or test year"; exit 1 ;;
    esac
done
mkdir -p "$KGP"
O=$KGP
step() {  # step <name> <done file> <command...>: skipped when the done file exists, log to $O/<name>.log
    local name=$1 mark=$2; shift 2
    if [ -e "$mark" ]; then echo "[kg+] $name: done, skipped"; return; fi
    if [ "${DRYRUN:-0}" = 1 ]; then echo "[dry] $name: $(printf '%q ' "$@")"; return; fi
    echo "[kg+] $name: start $(date '+%m-%d %H:%M'), log $O/$name.log"
    "$@" >> "$O/$name.log" 2>&1 || { echo "[kg+] $name FAILED, see $O/$name.log"; exit 1; }
    echo "[kg+] $name: end $(date '+%m-%d %H:%M')"
}
has() { case " $STEPS " in *" $1 "*) return 0 ;; *) return 1 ;; esac; }
mean16() {  # mean16 <folder> <year...>: the member mean m7_16 of the two groups m7a, m7b
    $PY - "$@" <<'PY'
import os, shutil, sys
import numpy as np
G = sys.argv[1]
for y in sys.argv[2:]:  # the mean of the two groups, row by row (a year at 1.5 deg is 4.6 GB a group)
    a, b = (np.load(f"{G}/{n}_{y}.npy", mmap_mode="r") for n in ("m7a", "m7b"))
    p = f"{G}/m7_16_{y}.npy"
    out = np.lib.format.open_memmap(p + ".tmp.npy", "w+", np.float16, a.shape)
    for i in range(len(a)):
        out[i] = ((a[i].astype(np.float32) + b[i].astype(np.float32)) / 2).astype(np.float16)
    out.flush(); del out
    shutil.copy(f"{G}/m7a_{y}_ics.npy", f"{G}/m7_16_{y}_ics.npy")
    os.replace(p + ".tmp.npy", p)
PY
}
# the normalization: the 32-year KAI folder's (the GNN, the cores and the scores share it)
if [ ! -e "$KGP/stats.npz" ] && [ -n "$KAI32" ] && [ "${DRYRUN:-0}" != 1 ]; then
    cp "$(abs "$KAI32")/stats.npz" "$KGP/stats.npz"
fi
core() {  # core <tag> <iterations> <options of PG-CFM's run_kai_tendency.py ...>: trained by FPK_REPO's vendored copy
    local tag=$1 it=$2; shift 2
    (cd "$FPK_REPO" && $PY scripts/run_fpk.py core --data-root "$GNN_DATA" --out "$KGP" --train-years $YEARS \
        --val-year "$GNN_VAL_YEAR" --test-year "$GNN_TEST_YEAR" --device "$GNN_DEVICE" --threads "$TH" \
        --core-tag "$tag" --iters "$it" --resume -- --core-mem 8 --core-mz --batch "$CORE_BATCH" --log-every "$LOGC" "$@")
}
CA="--core-substeps 4 --core-ckpt --core-blocks 2 2 $CORE_OPTS"   # the recipe of the 32-year core_plus_u64
CB="--curriculum 1 2 3 4 6 8 $COREB_OPTS"                         # the recipe of the 5.625 deg manifold core
T="$PY $HERE/gnn_tend.py"; E="$PY $HERE/gnn_emf.py"; P="$PY $HERE/gnn_prj.py"; D="$PY $HERE/gnn_d3.py"
K="$PY $HERE/gnn_fmk.py"; G="$PY $HERE/gnn_kg.py"; N="$PY $HERE/gnn_ncp.py"
wenv() { export GNN_ARCH=$(arch_of "$1") GNN_OUT=$KGP/w$1 GNN_CORE=$CORE; O=$GNN_OUT; mkdir -p "$O"; }

# timing: 20 iterations of every training at full size (own folder), then s/it, GPU GB and the hours of the plan
if has timing; then
    TO=$KGP/timing; mkdir -p "$TO"; [ -e "$TO/stats.npz" ] || cp "$KGP/stats.npz" "$TO/"
    (export GNN_BASE=$TO; O=$TO; KGP=$TO
     step t_core "$TO/t_core.pt" core t_core 20 $CA --curriculum 4 --log-every 10
     step t_coreB "$TO/t_coreB.pt" core t_coreB 20 --curriculum 8 $COREB_OPTS --log-every 10
     for W in $WIDTHS; do
         GNN_ARCH=$(arch_of "$W") GNN_OUT=$TO step "t_gnn$W" "$TO/t_gnn$W.pt" $T train --tag "t_gnn$W" --arm gnn \
             --iters 20 --lr "$GNN_LR" --rollout 1 --batch "$BATCH" --log-every 10 --threads "$TH"
     done)
    $PY - "$TO" "$CORE_ITERS" "$COREB_ITERS" "$GNN_ITERS" $WIDTHS <<'PY'
import json, sys
TO, ci, bi, gi = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
def rate(log):
    rows = [json.loads(l) for l in open(f"{TO}/{log}.log") if l.startswith('{"it"')]
    a, b = rows[0], rows[-1]
    return (b["sec"] - a["sec"]) / max(b["it"] - a["it"], 1), b.get("gpu_gb")
plan = [("t_core", ci, (1 + 2 + 3 + 4) / 4 / 4, "tendency core (curriculum 1-4; timed at 4 days: x 0.63)"),
        ("t_coreB", bi, (1 + 2 + 3 + 4 + 6 + 8) / 6 / 8, "manifold core (curriculum 1-8; timed at 8 days: x 0.5)")]
plan += [(f"t_gnn{w}", gi, 1.0, f"GNN {w}") for w in sys.argv[5:]]
tot = 0.0
for log, it, f, what in plan:
    s, g = rate(log)
    h = s * it * f / 3600
    tot += h
    print(f"{what:58s} {s:6.2f} s/it  GPU {g} GB  ->  {it} it ~ {h:6.1f} h")
print(f"{'sum of these trainings (one after another)':58s} {tot:6.1f} h; + gnn_ro, gnpS, members, islands ~ 10-20 % more")
PY
    exit 0
fi

# 1. the cores
has core  && step core  "$KGP/$CORE.pt"  core "$CORE" "$CORE_ITERS" $CA
has coreB && step coreB "$KGP/$COREB.pt" core "$COREB" "$COREB_ITERS" $CB

# 2. the GNNs (no core)
if has gnn; then
    for W in $WIDTHS; do
        wenv "$W"
        step gnn "$O/gnn.pt" $T train --tag gnn --arm gnn --iters "$GNN_ITERS" --lr "$GNN_LR" --rollout 1 \
            --batch "$BATCH" --log-every "$LOGK" --threads "$TH"
        [ -e "$O/gnnS.pt" ] || [ "${DRYRUN:-0}" = 1 ] || cp "$O/gnn.pt" "$O/gnnS.pt"
        step gnn_ro "$O/gnn_ro.pt" $T train --tag gnn_ro --arm gnn --init gnn --iters "$RO_ITERS" --rollout 2 3 \
            --batch "$BATCH" --log-every "$LOGR" --threads "$TH"
    done
fi

# 3. gnpS and its members, per width
if has gnp; then
    for W in $WIDTHS; do
        wenv "$W"
        step g0        "$O/g0.json"        $T fitg0 --batch "$BATCH" --threads "$TH"
        step gnf0      "$O/gnf0.pt"        $E init --nbatch "$INIT_BATCHES" --batch "$BATCH" --threads "$TH"
        step check_gnp "$O/check_gnp.json" $P check --arm gnp --batch "$BATCH" --threads "$TH"
        step gnpS      "$O/gnpS.pt"        $P train --tag gnpS --arm gnp --iters "$ARM_ITERS" --batch "$BATCH" \
                                               --log-every "$LOGR" --threads "$TH"
        step resid "$O/fms_res_gnpS_$GNN_VAL_YEAR.npy" $PY "$HERE/gnn_fms.py" resid --tag gnpS --threads "$TH"
        F="$PY $HERE/gnn_fmo.py fore --tag gnpS --sampler libv --members $MEMBERS --anti --alpha 0.7"
        F="$F --batch $((2 * MEMBERS)) --threads $TH"
        step m7a "$O/m7a_$GNN_TEST_YEAR.npy" $F --years $GNN_VAL_YEAR $GNN_TEST_YEAR --seed 0 --name m7a
        step m7b "$O/m7b_$GNN_TEST_YEAR.npy" $F --years $GNN_VAL_YEAR $GNN_TEST_YEAR --seed 1 --name m7b
        step m7_16 "$O/m7_16_$GNN_TEST_YEAR.npy" mean16 "$O" "$GNN_VAL_YEAR" "$GNN_TEST_YEAR"
        for y in $EXTRA_YEARS; do  # a year at a time (the 2016 and 2017 members stay as they were)
            step "m7a_$y" "$O/m7a_$y.npy" $F --years "$y" --seed 0 --name m7a
            step "m7b_$y" "$O/m7b_$y.npy" $F --years "$y" --seed 1 --name m7b
            step "m7_16_$y" "$O/m7_16_$y.npy" mean16 "$O" "$y"
        done
    done
fi

# 4. the islands, measured with the widest GNN
if has islands; then
    wenv "$WM"
    for y in $YEARS $GNN_VAL_YEAR $GNN_TEST_YEAR $EXTRA_YEARS; do  # a year at a time (a year of day-5 forecasts: 1.4 GB)
        step "meas_$y" "$KGP/meas5_gnn_ro_$y.npy" $D meas --tag gnn_ro --years "$y" --threads "$TH"
    done
    TAB="$KGP/kal_tab_d3_${CORE}_gnn_ro_5_$GNN_VAL_YEAR.npz"
    TABB="$KGP/kal_tab_d3_${COREB}_gnn_ro_5_$GNN_VAL_YEAR.npz"
    step table "$TAB" $D table --meas gnn_ro --threads "$TH"
    S2="--joint-freeze --joint-kalman meas --kal-fixed --kal-meas $KGP/meas5_gnn_ro --curriculum 2 4 5 5 --core-lr 3e-4"
    step s2 "$KGP/${CORE}_s2.pt" core "${CORE}_s1keep" "$S2_ITERS" --init "$CORE" --joint "$CORE" \
        --joint-tag "${CORE}_s2" --kal-table "$TAB" $S2 --core-substeps 4 --core-ckpt --core-blocks 2 2 $CORE_OPTS
    step measm "$KGP/meas5_m7_16_$GNN_TEST_YEAR.npy" $K meas --src m7_16 --threads "$TH"
    step tablem "$O/tablem.done" bash -c "$K table --meas m7_16 --threads $TH && touch $O/tablem.done"
    step forem "$O/d3m_$GNN_TEST_YEAR.npy" $K fore --meas m7_16 --stage2 "${CORE}_s2" --name d3m --threads "$TH"
    GNN_CORE=$COREB step tableB "$TABB" $D table --meas gnn_ro --threads "$TH"
    step s2B "$KGP/${COREB}_s2.pt" core "${COREB}_s1keep" "$S2_ITERS" --init "$COREB" --joint "$COREB" \
        --joint-tag "${COREB}_s2" --kal-table "$TABB" $S2 $COREB_OPTS
    GNN_CORE=$COREB step foreB "$O/d3B_$GNN_TEST_YEAR.npy" $D fore --meas gnn_ro --stage2 "${COREB}_s2" --name d3B \
        --threads "$TH"
    for y in $EXTRA_YEARS; do  # the same islands on the extra years, a year at a time
        step "measm_$y" "$KGP/meas5_m7_16_$y.npy" $K meas --src m7_16 --years "$y" --threads "$TH"
        step "forem_$y" "$O/d3m_$y.npy" $K fore --meas m7_16 --stage2 "${CORE}_s2" --name d3m --years "$y" \
            --threads "$TH"
        GNN_CORE=$COREB step "foreB_$y" "$O/d3B_$y.npy" $D fore --meas gnn_ro --stage2 "${COREB}_s2" --name d3B \
            --years "$y" --threads "$TH"
    done
fi

# 5. N-core's cores (5.625 deg, their own data), as worlds on this grid
KG=$KGP/kg; mkdir -p "$KG"
NCW=""
if [ -n "$NCORE_REPO" ]; then
    NCW="nc2=$KG/nc2 nc6=$KG/nc6"
    if has ncore; then
        O=$KG; export GNN_OUT=$KG
        NY=$($PY -c "import sys; sys.path.insert(0, sys.argv[1]); import gnn_cfg as C
print(*sorted(set(C._years(sys.argv[2]) + C._years(sys.argv[3]) + [C.VAL_YEAR, C.TEST_YEAR]
                 + [int(y) for y in sys.argv[4:]])))" "$HERE" "$NC_FIT_YEARS" "$NC_CLIM_YEARS" $EXTRA_YEARS)
        NC6H=${NC6H:-$(dirname "$NC_DATA")/era5_5p625_6h}
        MISS=""; for y in $NY; do [ -d "$NC_DATA/$y" ] || MISS="$MISS $y"; done
        if [ -n "$MISS" ]; then
            step "ncdata" "$KG/ncdata.done" bash -c "cd $NCORE_REPO && $PY -m ncore.data.wb2_download --out $NC6H \
                --years$MISS && $PY -m ncore.data.daily_mean --src $NC6H --out $NC_DATA --years$MISS && touch $KG/ncdata.done"
        fi
        NA="--ncore $NCORE_REPO --data $NC_DATA --clim-years $NC_CLIM_YEARS --threads $TH"
        LIM=$([ "$NC_LIMIT" -gt 0 ] && echo "--limit $NC_LIMIT" || echo "")
        PLIM=$([ "$NC_PI_LIMIT" -gt 0 ] && echo "--limit $NC_PI_LIMIT" || echo "")
        step pifit "$KG/ncore/spec_v6.txt" $N pifit $NA --out "$KG/ncore" --fit-years $NC_FIT_YEARS \
            --stride "$NC_PI_STRIDE" $PLIM
        step nc2 "$KG/nc2_$GNN_TEST_YEAR.npy" $N fore $NA --spec core --name nc2 $LIM
        step nc6 "$KG/nc6_$GNN_TEST_YEAR.npy" $N fore $NA --spec "@$KG/ncore/spec_v6.txt" --ensemble --name nc6 \
            $LIM
        for y in $EXTRA_YEARS; do
            step "nc2_$y" "$KG/nc2_$y.npy" $N fore $NA --spec core --name nc2 --years "$y" $LIM
            step "nc6_$y" "$KG/nc6_$y.npy" $N fore $NA --spec "@$KG/ncore/spec_v6.txt" --ensemble --name nc6 \
                --years "$y" $LIM
        done
    fi
fi

# 6. the Kalman graph of all the worlds: fit on the validation year, the final forecast kgp_<test>.npy, the scores
if has kg; then
    O=$KG; export GNN_OUT=$KG
    WS="d3m=$KGP/w$WM/d3m d3B=$KGP/w$WM/d3B"
    for W in $WIDTHS; do WS="$WS m$W=$KGP/w$W/m7_16"; done
    WS="$WS $NCW"
    NAMES=$(for w in $WS; do echo "${w%%=*}"; done | tr '\n' ' ')
    if [ -e "$KG/kgp.pt" ] && [ "${DRYRUN:-0}" != 1 ]; then  # a graph fitted on other years is refitted only on purpose
        FY=$($PY -c "import sys, torch; k = torch.load(sys.argv[1], weights_only=False)
print(*k.get('fit_years', [k['fit_year']]))" "$KG/kgp.pt")
        if [ "$FY" != "$(echo $KG_FIT_YEARS)" ]; then
            echo "[kg+] $KG/kgp.pt was fitted on $FY, KG_FIT_YEARS is $(echo $KG_FIT_YEARS): to refit, move"
            echo "      $KG/kgp* $KG/score_kgp* $KG/kg_sets* into another folder and run again"; exit 1
        fi
    fi
    step kg_fit   "$KG/kgp.pt"                    $G fit --name kgp --worlds $WS --fit-years $KG_FIT_YEARS \
        --threads "$TH"
    step kg_apply "$KG/kgp_$GNN_TEST_YEAR.npy"     $G apply --name kgp --threads "$TH"
    step kg_score "$KG/score_kgp.json"            $G score --name score_kgp --worlds kgp=$KG/kgp $WS \
        --pairs kgp:m$WM kgp:d3m --threads "$TH"
    LOO=$(for n in $NAMES; do echo "$NAMES" | tr ' ' '\n' | grep -vx "$n" | grep . | paste -sd+; done | tr '\n' ' ')
    ALL=$(echo "$NAMES" | tr ' ' '\n' | grep . | paste -sd+)
    step kg_sets "$KG/kg_sets.json" $G sets --name kg_sets --worlds $WS --sets "$ALL" $LOO --fit-years $KG_FIT_YEARS \
        --threads "$TH"
    [ "${DRYRUN:-0}" = 1 ] || { cat "$KG/kg_score.log" | grep -v '^{' | tail -n 30; cat "$KG/kg_sets.log" | tail -n 20; }
fi
# 7. (opt-in: STEPS="... tfb") the transformer blender on top of the Kalman graph (gnn_tfb.py): per-forecast Gram
#    matrices of the same worlds, CV of a small grid on the fit years, fit, test vs the KG, fields tfb_<test>.npy.
#    TFB_FIT_YEARS: the years the blender is fitted on (default EXTRA_YEARS + GNN_VAL_YEAR); each needs every world's forecasts
#    (<world>_<year>.npy), e.g. 2012-2016 when the worlds were also run on 2012-2015 (outside 1980-2011).
if has tfb; then
    O=$KG; export GNN_OUT=$KG
    WS="d3m=$KGP/w$WM/d3m d3B=$KGP/w$WM/d3B"
    for W in $WIDTHS; do WS="$WS m$W=$KGP/w$W/m7_16"; done
    WS="$WS $NCW"
    TFY=${TFB_FIT_YEARS:-"${EXTRA_YEARS:-} $GNN_VAL_YEAR"}; TFC=${TFB_CHANNELS:-"z500 t850"}
    T="$PY $HERE/gnn_tfb.py"
    for y in $TFY $GNN_TEST_YEAR; do
        step "tfb_grams_$y" "$KG/grams_$y.npz" $T grams --worlds $WS --years "$y" --channels $TFC --threads "$TH"
    done
    step tfb_cv   "$KG/tfb_cv.json" $T cv --fit-years $TFY --grid ${TFB_GRID:-lam=0.01,0.1 steps=200,600} --seeds 2 \
        --threads "$TH"
    # the CV's pick (lowest z500 day-10 RMSE) is the fit's config
    PICK=""; [ "${DRYRUN:-0}" = 1 ] || PICK=$($PY -c "import json, sys; r = min(json.load(open(sys.argv[1]))['runs'], key=lambda r: r['rmse'][-1][0])['cfg']
print(f\"--d {r['d']} --layers {r['layers']} --lam {r['lam']} --steps {r['steps']}\")" "$KG/tfb_cv.json")
    step tfb_fit  "$KG/tfb.pt" $T fit --fit-years $TFY $PICK --seeds 4 --threads "$TH"
    step tfb_test "$KG/tfb_test_$GNN_TEST_YEAR.json" $T test --threads "$TH"
    step tfb_apply "$KG/tfb_$GNN_TEST_YEAR.npy" $T apply --years "$GNN_TEST_YEAR" --all-channels --threads "$TH"
fi
echo "[kg+] done $(date '+%m-%d %H:%M'): the final forecast $KG/kgp_$GNN_TEST_YEAR.npy, scores $KG/score_kgp.json"
