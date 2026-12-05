# best + : gnph+결합, 1.5° · 32년 학습

5.625° 실험(2026-12-05)에서 가장 좋았던 모델 **gnph+결합**을 KAI 해상도(1.5° 일평균, 121×240)와 32년 학습
(1980–2011)으로 옮긴 버전입니다. `run_gnif_plus.sh`(gnif +) 위에 쌓이며, 같은 폴더와 환경변수를 씁니다.

| 단계 | 무엇을 더하나 | 파일 | 5.625°에서 GNN 대비 1/3/5/7/10일 |
|---|---|---|---|
| gnif + | 두 track, 정보 사영 정거장, EM 출력 결합 | `gnn_cmb.py` | +8.4 / +11.3 / +10.8 / +9.6 / +8.4 % |
| gnp | L0의 사영 쓰기 a → E[d \| a, h], rollout 안에서 모멘트로 학습 | `gnn_prj.py` | +8.6 / +11.5 / +10.8 / +9.7 / +8.5 % |
| gnph | 코어도 함께 학습, 리드·파수별 정보(nats) 가중 스펙트럼 손실, rollout 2·3·5일 | `gnn_hot.py` | +8.2 / +12.7 / +13.1 / +12.8 / +12.2 % |
| +결합 | 10일 예보가 끝난 뒤 모델 밖 규모별 blend (되먹임 없음) | `gnn_msf.py` | +9.6 / +14.5 / +16.7 / +19.2 / +22.7 % |

규모별 blend: ① 모델의 10일 예보와 ② 같은 코어를 혼자 돌린 10일 예보에서 ③ 기후값을 빼고, 위도 줄마다 경도 방향
FFT로 파수 무리(k0, 1–3, 4–8, 9–16, 17–32, 1.5°에서는 33–64, 65–120 추가)로 나눈 뒤, 리드 × 채널 × 위도 띠 8 ×
무리마다 a = w₁ a₁ + w₂ a₂를 검증 연도(2016)의 최소제곱으로 맞춥니다. 역 FFT 하고 기후값을 더하면 최종 예보입니다.

## 명령어 (git 받기부터 평가까지)

```bash
# 1. 코드 받기 (이 브랜치에 gnif +와 best +가 모두 있습니다)
git clone -b claude/project-thread-wobi5k https://github.com/nayehyeon61-glitch/tendency-version.git
git clone -b claude/project-thread-wjjayb https://github.com/nayehyeon61-glitch/physical_guide_flowmatching.git
cd physical_guide_flowmatching
pip install -r requirements.txt          # 기존 환경(.venv)이 있으면 그것을 켜면 됩니다

# 2. 32년 KAI 실행의 자료와 폴더 연결 (OLD = 32년 KAI를 돌린 기존 checkout 경로)
OLD=/path/to/기존/physical_guide_flowmatching
mkdir -p data runs
ln -s $OLD/data/era5_1p5_daily data/era5_1p5_daily
ln -s $OLD/runs/kaiplus_1p5_daily_32y runs/kaiplus_1p5_daily_32y
export PGCFM_REPO=$PWD

# 3. 시작 전 확인: 실행될 명령 출력, 그리고 GNN을 실제 크기로 20 it만 돌려 it당 시간과 GPU 메모리 보기
DRYRUN=1 bash ../tendency-version/gnn/run_best_plus.sh
GNN_OUT=runs/gnn_time_test STEPS=gnn GNN_ITERS=20 LOGK=10 bash ../tendency-version/gnn/run_gnif_plus.sh
grep '"it"' runs/gnn_time_test/gnn.log      # "sec" = 누적 초, "gpu_gb" = 최대 GPU 메모리

# 4. 전체 (gnif +가 안 끝났으면 그것부터, 끝난 단계는 건너뜀; tmux 안에서)
tmux new -s best32
CUDA_VISIBLE_DEVICES=0 bash ../tendency-version/gnn/run_best_plus.sh 2>&1 | tee -a runs/best32_driver.out
```

이미 tendency-version을 PR 1 브랜치(`claude/project-thread-1ai7w0`)로 받아 두셨다면 1번 대신
`cd tendency-version && git fetch origin claude/project-thread-wobi5k && git checkout claude/project-thread-wobi5k`.
gnif +를 같은 `runs/gnn_1p5_daily_32y`에서 이미 돌렸다면 그 단계들은 건너뜁니다.
기존 checkout 안에서 바로 돌려도 됩니다(2번 생략): `cd $OLD && export PGCFM_REPO=$PWD` 후 4번.

차례로 하는 일 (결과는 `runs/gnn_1p5_daily_32y/`, 끊긴 학습은 `.part`에서 이어짐):

| 단계 | 내용 | 결과 파일 |
|---|---|---|
| `gnif` | `run_gnif_plus.sh` 전체 (gnn 160,000 it, gnn_ro, g0, gnf0, check, gnif, score_gnif) | `gnif.pt`, `score_gnif.json` |
| `check_gnp` | gnp 한 batch: 시작이 gnf0과 같은지, 기울기, it당 초, GPU 메모리 | `check_gnp.json` |
| `gnp` | gnn에서 시작, rollout [2, 3]일 1,000 it, 사영 쓰기는 20 step 뒤부터 100 step에 걸쳐 들어옴 | `gnp.pt`, `gnp.log` |
| `msf_gnp` | gnp에 규모별 blend: 무게와 리드·무리별 정보 (검증 연도 2016의 정보가 gnph 손실 가중치의 출처) | `score_msf_gnp.json` |
| `check_gnph` | gnph 한 batch: 가중 손실(가중치 1이면 LpLoss와 같음), 시작이 gnp와 같은지, 코어까지 기울기 | `check_gnph.json` |
| `gnph` | gnp에서 시작, 코어의 학습 부분도 함께 학습, rollout [2, 3, 5]일 1,000 it | `gnph.pt` (core_state 포함) |
| `score` | 2017년 IC 119개: gnp, gnph와 gnn, gnn_ro, gnif, KAI 행 | `score_best.json`, `report_score_best.txt` |
| `msf` | gnph에 규모별 blend = 최종 예보 (gnp+결합도 같은 표에) | `score_msf_gnph.json`, `report_score_msf_gnph.txt` |

나눠 돌리기와 자주 바꾸는 값:

```bash
STEPS="gnp msf_gnp" bash ../tendency-version/gnn/run_best_plus.sh      # 단계: gnif gnp msf_gnp gnph gnpc score msf
CONTROL=1 bash ../tendency-version/gnn/run_best_plus.sh                 # 대조군 gnpc (코어 고정, 같은 학습)도
HOT_MEM_KB=16 bash ../tendency-version/gnn/run_best_plus.sh             # gnph GPU 메모리가 모자라면 (배치를 나눠 누적, 전체 batch와 같은 step)
```

`ARM_ITERS`(gnp, 1000), `HOT_ITERS`(gnph, 1000), `BATCH`(8), `SCORE_BATCH`(4), `THREADS`(8), `LOGR`(50).
gnp의 사영 쓰기: `PW_LAM`(0.1), `PW_WARM`(20), `PW_RAMP`(100).

결과 보기:

```bash
cat runs/gnn_1p5_daily_32y/report_score_msf_gnph.txt    # 최종 gnph+결합: GNN, gnif, gnp+결합, KAI 대비 (+가 좋음)
cat runs/gnn_1p5_daily_32y/report_score_best.txt        # blend 없는 gnp, gnph
less runs/gnn_1p5_daily_32y/breakdown_score_msf_gnph/breakdown.txt   # 정보 / 진폭 분리
```

## 확인한 것 (2026-12-06, GPU 없는 환경)

- **5.625° 실험 코드와 같은 계산인지**: `GNN_ARCH=5p625`로 5.625° 실험의 `gnp.pt`, `gnph.pt`(학습된 코어 포함)를 그대로 넣고 비교했습니다.
  - 학습 한 번(3일 rollout, 사영 쓰기의 온라인 모멘트, EM 갱신, 정보 가중 손실, 코어까지 가는 기울기)과 평가 rollout: 차이 0.
  - 2017년 평가(IC 119개, 10일): gnph, gnp의 mse, ACC, 오차 분해가 기존 점수와 같습니다(mse 차이 0, 더하는 순서만 다른 bias와 스펙트럼은 상대 2e-7 이하).
    gnph 다음에 gnp를 같은 프로세스에서 평가해도 원래 코어로 돌아갑니다.
  - gnp에 규모별 blend: 다섯 blend(uni, band, scale, sb, sbf)의 점수가 기존과 상대 2e-6 이하, 정보(rho, nats)와 Z500 무게는 4e-6 이하로 같습니다
    (IC batch마다 합을 쌓는 방식이라 더하는 순서만 다름).
    gnph에 대한 blend는 같은 코드라 따로 비교하지 않았습니다.
- **1.5° 실제 격자에서 끝까지 도는지**: 121×240 격자(WeatherBench2 일평균 24일 × 2015–2017, 작은 GNN, 2 it만 학습한 `core_plus_u64`, CPU)에서
  `SMOKE=1 CONTROL=1`로 gnif + 단계부터 check_gnp, gnp, msf_gnp, check_gnph, gnph, gnpc, score, msf, 분해와 보고서까지 통과했습니다.
  파수 무리 7개(33–64, 65–120 포함)도 이 격자에서 확인했습니다. 이 실행의 점수는 의미가 없고 경로 확인용입니다.
- **확인하지 못한 것**: GPU(cuda) 실행, 실제 크기의 속도와 메모리, 32년 KAI 폴더의 실제 점수 파일과의 결합(같은 형식의 가짜 파일로만 확인).
  gnph는 5일 rollout에 코어 기울기까지 있어 가장 무겁습니다. `check_gnp.json`, `check_gnph.json`의 `sec_*`, `gpu_gb`를 먼저 보시고,
  메모리가 모자라면 `HOT_MEM_KB=16`(또는 8)로 다시 돌리면 됩니다.
- **`HOT_MEM_KB`로 나눠 돌려도 같은 step인지**(12/6 추가): 5.625°에서 batch 4를 2개로 나눈 step과 한 번에 돈 step을 비교해
  기울기 차이 2e-7(전체 크기 대비), EM과 사영 쓰기의 버퍼 차이 1e-12 이하였습니다.

## 5.625° 코드와 달라진 점

- 위도 band는 행을 8개 범위로 나눈 것(gnn_emf와 같음)이라 121행에서 band마다 15~16행입니다. 5.625°(32행)에서는 이전과 같은 계산입니다.
- 규모별 blend의 파수 무리를 격자에 맞춰 늘립니다(240경도 → 파수 0~120: 33–64, 65–120 두 무리 추가).
- 규모별 blend는 장(field)을 한꺼번에 들지 않고 IC batch 단위로 스펙트럼 곱의 합을 쌓아 무게를 맞추고, 시험 연도도 batch마다 섞고 평가합니다(1.5° 10일 rollout 1년치는 수십 GB).
- gnph의 손실 가중치는 같은 폴더에서 gnp에 돌린 규모별 blend(`score_msf_gnp.json`)의 **검증 연도(2016)** 정보 표(`eff_res_val`)에서 옵니다.
  5.625° 실험은 시험 연도(2017)의 표(`eff_res`)를 썼습니다. 리드 × 파수 무리의 상관 50개 정도라 영향은 작겠지만 시험 연도의 통계가
  학습에 들어간 것이라, 여기서는 검증 연도로 바꿨습니다(그래서 이 가중치만은 5.625°의 값과 다릅니다). 시험 연도 표는 보고용으로 그대로 씁니다.
- 한 평가 안에서 gnp와 gnph를 함께 평가할 수 있게, gnph가 아닌 모델을 만들 때는 원래 코어(GNN_CORE)로 되돌립니다(코어는 한 객체를 공유).
- gnph 학습에 `--mem-kb`(배치를 나눠 기울기 누적)를 넣었습니다. 학습 rollout 안의 온라인 갱신(EM 출력의 모멘트, 사영 쓰기의 모멘트)은
  chunk마다 하지 않고 batch 전체가 끝난 뒤 한 번, chunk 크기로 가중 평균한 통계로 합니다: 나눠도 전체 batch와 같은 step입니다.
