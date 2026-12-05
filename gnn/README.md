# gnif + : KAI GNN + tendency core, 1.5° · 32년 학습

5.625° 실험(2026-11-26~28)의 `gnif`를 KAI 해상도(1.5° 일평균, 121×240)와 32년 학습(1980–2011)으로 옮긴 버전입니다.
같은 폴더에서 KAI GNN 단독(`gnn`, `gnn_ro`)도 같은 자료로 학습하고, 둘을 2017년으로 평가해 비교합니다.

- `gnn` : KAI GNN 단독, 1일 예측 학습 (업로드된 `configs/architecture/gnn/1p5_h192` 크기: hidden 192, 6 heads, 4 levels, k 8/8/8/24)
- `gnn_ro` : 같은 GNN을 2~3일 롤아웃으로 미세조정한 대조군 (core 없음)
- `gnif` + : GNN의 latent track 옆에 tendency core의 physical track을 두고, gni의 역방향 사상(z = W r, W⁻¹로 되쓰기)과
  EM 출력(두 예측의 채널 간 공분산으로 판단)을 붙인 모델. core는 물리항 G(x)가 있는 32년 학습 core(`core_plus_u64`)를 고정해서 씁니다.

> 12/5 실험에서 가장 좋았던 **gnph+결합**의 + 버전(이 gnif + 위에 gnp, gnph, 모델 밖 규모별 blend)은 [`README_best.md`](README_best.md), 실행은 `run_best_plus.sh`입니다.

## 필요한 것

32년 KAI 실행(`docs/kai_tendency_plusplus_1p5_daily_32y.md`)이 끝난 서버에 이미 있는 것들입니다.

| 변수 | 내용 | 기본값 (`PGCFM_REPO` 안의 상대 경로) |
|---|---|---|
| `PGCFM_REPO` | `physical_guide_flowmatching` checkout (`claude/project-thread-wjjayb`) | 필수 |
| `GNN_DATA` | 일평균 자료 `kaiday/<연도>.npy` (1980–2011, 2016, 2017), `era5_data/constants` | `data/era5_1p5_daily` |
| `GNN_BASE` | 32년 KAI 폴더: `stats.npz`, `core_plus_u64.pt`, `score_pp_raw.npz` | `runs/kaiplus_1p5_daily_32y` |
| `GNN_OUT` | 결과 폴더 | `runs/gnn_1p5_daily_32y` |

## 명령어 (git 받기부터 평가까지)

```bash
# 1. 코드 받기
git clone -b claude/project-thread-1ai7w0 https://github.com/nayehyeon61-glitch/tendency-version.git
git clone -b claude/project-thread-wjjayb https://github.com/nayehyeon61-glitch/physical_guide_flowmatching.git
cd physical_guide_flowmatching
pip install -r requirements.txt          # 기존 환경(.venv)이 있으면 그것을 켜면 됩니다

# 2. 32년 실행의 자료와 폴더 연결 (OLD = 32년 KAI를 돌린 기존 checkout 경로)
OLD=/path/to/기존/physical_guide_flowmatching
mkdir -p data runs
ln -s $OLD/data/era5_1p5_daily data/era5_1p5_daily
ln -s $OLD/runs/kaiplus_1p5_daily_32y runs/kaiplus_1p5_daily_32y
export PGCFM_REPO=$PWD

# 3. 시작 전 확인: 실행될 명령 출력, 그리고 실제 크기로 20 it만 돌려 it당 시간과 GPU 메모리 보기
DRYRUN=1 bash ../tendency-version/gnn/run_gnif_plus.sh
GNN_OUT=runs/gnn_time_test STEPS=gnn GNN_ITERS=20 LOGK=10 bash ../tendency-version/gnn/run_gnif_plus.sh
grep '"it"' runs/gnn_time_test/gnn.log      # "sec" = 누적 초 (검증 포함), "gpu_gb" = 최대 GPU 메모리

# 4. 학습과 평가 전체 (tmux 안에서)
tmux new -s gnif32
CUDA_VISIBLE_DEVICES=0 bash ../tendency-version/gnn/run_gnif_plus.sh 2>&1 | tee -a runs/gnif32_driver.out
```

기존 checkout 안에서 바로 돌려도 됩니다(2번 생략): `cd $OLD && export PGCFM_REPO=$PWD` 후 4번.

4번이 차례로 하는 일 (끝난 단계는 건너뛰고, 끊긴 학습은 `.part`에서 이어집니다):

| 단계 | 내용 | 결과 파일 (`runs/gnn_1p5_daily_32y/`) |
|---|---|---|
| `gnn` | KAI GNN 1일 예측 학습, 160,000 it (같은 폴더 KAI의 일정), lr 1e-3, batch 8 | `gnn.pt`, `gnn.log` |
| `gnn_ro` | 롤아웃 [2, 3]일 미세조정 1,000 it | `gnn_ro.pt` |
| `g0` | core와 GNN의 채널별 최소제곱 혼합 가중 (2016년 1일 예측) | `g0.json` |
| `gnf0` | EM 출력의 시작값 (GNN 예측과 core 예측의 모멘트) | `gnf0.pt` |
| `check` | gnif 한 batch: 시작 일치, 기울기, it당 초, GPU 메모리 | `check_gnif.json` |
| `gnif` | gnif + 학습: `gnn`에서 시작, 롤아웃 [2, 3]일 1,000 it | `gnif.pt`, `gnif.log` |
| `score` | 2017년 IC 119개, 선행 1–10일. `gnn`, `gnn_ro`, `gnif`와 ablation, 32년 KAI·미세조정 KAI·++ blend와 비교 | `score_gnif.json`, `report_score_gnif.txt`, `breakdown_score_gnif/` |

단계별로 나눠 돌리기:

```bash
STEPS="gnn" bash ../tendency-version/gnn/run_gnif_plus.sh                    # KAI GNN만 학습
STEPS="gnn_ro g0 gnf0 check gnif" bash ../tendency-version/gnn/run_gnif_plus.sh   # gnif + 학습까지
STEPS="score" bash ../tendency-version/gnn/run_gnif_plus.sh                  # 평가만
```

자주 바꾸는 값: `GNN_ITERS`(160000), `RO_ITERS`(1000), `ARM_ITERS`(1000), `BATCH`(8), `THREADS`(8), `LOGK`(1000),
`GNN_CORE`(core_plus_u64), `ARM`/`TAG`(gnif; gnvf, gnf), `TRK`(track loss 가중, 0).
GPU 메모리가 모자라면 `BATCH=4`. 로그의 `sec`(누적 초)와 `gpu_gb`로 속도와 메모리를 볼 수 있습니다.

결과 보기:

```bash
cat runs/gnn_1p5_daily_32y/report_score_gnif.txt        # nRMSE 표, A 대 B 개선율(+가 좋음)과 95 % 구간, ablation
less runs/gnn_1p5_daily_32y/breakdown_score_gnif/breakdown.txt   # 정보 / 진폭 분리, 변수·규모·지역별
```

## 확인한 것 (2026-11-29, GPU 없는 환경)

- 이전 5.625° 실험 코드와 같은 계산인지: `GNN_ARCH=5p625`로 gnn, gnf, gnvf, gnif를 같은 가중치·같은 입력으로 돌려
  예측, likelihood, KL, EM 갱신 뒤의 gain, 모든 파라미터의 기울기를 비교했고 차이가 0이었습니다.
- 1.5° 실제 격자(121×240, WeatherBench2 일평균 24일 × 3년)에서 `SMOKE=1`로 전체 단계가 끝까지 도는지: 통과
  (작은 GNN, 2 it만 학습한 작은 core, CPU). 이 실행의 점수는 의미가 없고 경로 확인용입니다.
- **확인하지 못한 것**: GPU(cuda) 실행, 실제 크기(h192)의 속도와 메모리, 실제 32년 폴더의 `score_pp_raw.npz`와의 결합
  (같은 형식의 가짜 파일로만 확인). 그래서 3번의 20 it 시험과 `check` 단계를 먼저 보시는 것을 권합니다.

## 5.625° 코드와 달라진 점

- 격자·연도·장치·크기를 환경변수로 받습니다(`gnn_cfg.py`). `GNN_ARCH=5p625`면 이전 실험의 크기(h96, 3 levels)입니다.
- 1.5°는 U-Net이 4단(121×240 → 61×120 → 31×60 → 16×30)이라 station이 4곳입니다(쓰기 3곳). 5.625°는 3곳(쓰기 2곳).
- 홀수 행 격자라서 coarse → fine 올리기를 위도는 크기 맞춤 bilinear, 경도는 주기 bilinear로 합니다(짝수 격자에서는 이전과 같은 연산).
- EM Gaussian의 위도 band는 8개로 같습니다(band당 22.5°, 1.5°에서는 15행 안팎).
- 1.5°의 한 해는 2.9 GB라 디스크에서 batch만 읽고, 평가 지표도 IC batch 단위로 계산합니다.
- attention block과 core의 substep은 역전파 때 다시 계산합니다(`GNN_CKPT=1`, 메모리 절약).
- 정규화는 32년 KAI 폴더의 `stats.npz`를 그대로 씁니다(core와 KAI가 쓴 것과 같은 값).
- 옮기지 않은 것: 업로드된 1.5° 설정의 L0 refine residual scale(일반 block 사용), 6시간 간격 학습(여기는 일평균 1일 간격).

## 파일

`gnn_cfg.py` 설정 · `gnn_port.py` GNN 본체(업로드된 KAI_alpha의 layer 이식) · `gnn_tend.py` 학습/g0/평가 ·
`gnn_em.py` 두 track과 station(gnx, gnem, gnv, gni 형태) · `gnn_emf.py` EM 출력과 시작값 · `gnn_cmb.py` gnf/gnvf/gnif 학습, check, 평가 ·
`run_gnif_plus.sh` 전체 실행 · `report.py` 결과 표 ·
`gnn_prj.py` gnp · `gnn_hot.py` gnph · `gnn_msf.py` 규모별 blend · `run_best_plus.sh` gnph+결합 전체 실행 (`README_best.md`)
