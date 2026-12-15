# kg + : 687.7 결합을 넓힌 폭으로, 1.5° · 32년 학습

5.625° · 4년 실험에서 가장 좋았던 결합(2026-12-14, 2017 z500 10일 **687.7**, ACC **0.453**)을
KAI 해상도(1.5° 일평균, 121×240, 극 포함)와 32년 학습(1980–2011)으로 옮기고, 망의 폭을 넓힌 버전입니다.
검증 연도 2016은 결합 가중치를 맞추는 해, 시험 연도는 2017입니다(5.625°와 같음).

## 1. 무엇을 섞나 (Kalman graph의 세계들)

| 세계 | 만드는 법 | 5.625° (4년) | + 버전 (1.5°, 32년) |
|---|---|---|---|
| m⟨W⟩ (GNN 폭마다) | GNN → gnn_ro(2–3일 rollout) → gnpS(GNN + tendency core 두 track, 사영 쓰기) → 2016 하루 오차 ×0.7 멤버 16개의 평균 | 폭 96 / 128 / 192, 16,000 it | **폭 192 / 384** (`1p5` 5.5 M, `1p5w384` 21.9 M), 160,000 it |
| d3m | tendency core 1–5일 → 5일에 Kalman 분석(측정 = 가장 넓은 m⟨W⟩) → 학습한 2단계 core 6–10일 | core 48 hidden | **U-Net core 96/160/224** (4.3 M; 32년 core_plus_u64는 64/128/192, 2.9 M) |
| d3B | manifold core B 1–5일 → 5일 분석(측정 = 가장 넓은 gnn_ro) → B의 2단계 | 폭 32, 차수 < 32 (0.6 M) | **폭 64, 차수 < 64** (3.1 M), 극 행 처리 추가 |
| nc2, nc6 | N-core 순수 역학 코어 (E2; v6 = Π 장 4멤버) | 5.625° 그대로 | 5.625°에서 돌려 1.5°로 보간 |
| clim | 기후값 | | |

**kgp** = 이 세계들의 Kalman graph입니다. 예보일 × 구면조화 띠(1.5°에서 T 40/20/10과 그 위 세부) × 채널마다
2016년 오차 공분산으로 ridge BLUE 가중치(음수 없음, 합 1)를 맞추고, 2017년 67채널 전부에 적용합니다(`gnn_kg.py`).
5.625°에서 이 코드로 다시 계산하면 693.3과 687.7이 그대로 나옵니다.

5.625°에서 넓힐수록 좋아진 것은 GNN 폭을 **섞는** 데서 왔습니다(96만 702.4 → +128 693.3 → +192 687.7).
그래서 + 버전도 폭 두 개(192, 384)를 함께 넣습니다. `WIDTHS="192 288 384"`처럼 더 넣을 수 있습니다.

## 2. 명령어 (git 받기부터 평가까지)

```bash
# 1. 코드 받기 (세 저장소 모두 같은 브랜치 이름)
git clone -b claude/project-thread-7ur17n https://github.com/nayehyeon61-glitch/tendency-version.git
git clone -b claude/project-thread-7ur17n https://github.com/nayehyeon61-glitch/physical_guide_flowmatching.git
git clone -b claude/project-thread-7ur17n https://github.com/nayehyeon61-glitch/flow_p_kenel_model.git
# N-core는 결합을 잰 판(efc8d40)으로: 기존 checkout 옆에 worktree
git -C N-core worktree add ../N-core-efc8d40 efc8d40

# 2. 환경: fpk + 실행의 .venv를 그대로 쓰고, 빠진 것만
source flow_p_kenel_model/.venv/bin/activate
pip install -r physical_guide_flowmatching/requirements.txt
pip install neuraloperator torch-harmonics          # manifold core (이미 있으면 건너뜀)

# 3. 32년 KAI 실행의 자료와 폴더 연결 (OLD = 32년 KAI를 돌린 기존 physical_guide_flowmatching)
cd physical_guide_flowmatching
OLD=/path/to/기존/physical_guide_flowmatching
mkdir -p data runs
ln -s $OLD/data/era5_1p5_daily data/era5_1p5_daily              # kaiday/1980..2017.npy, era5_data/constants
ln -s $OLD/runs/kaiplus_1p5_daily_32y runs/kaiplus_1p5_daily_32y  # stats.npz (정규화)를 가져옴
export PGCFM_REPO=$PWD FPK_REPO=$PWD/../flow_p_kenel_model
export NCORE_REPO=$PWD/../N-core-efc8d40 NC_DATA=$PWD/../N-core/data/era5_5p625_daily

# 4. 시작 전: 명령 확인, 그리고 학습마다 20 it만 돌려 it당 초, GPU 메모리, 전체 시간 추정
DRYRUN=1 bash ../tendency-version/gnn/run_kg_plus.sh
STEPS=timing bash ../tendency-version/gnn/run_kg_plus.sh

# 5. 실행 (tmux 두 개를 동시에: core 둘과 GNN 둘은 서로 기다리지 않음)
tmux new -s kgA   # core, manifold core
STEPS="core coreB" bash ../tendency-version/gnn/run_kg_plus.sh 2>&1 | tee -a runs/kgA.out
tmux new -s kgB   # GNN 192, 384 (+ N-core는 CPU)
STEPS="gnn ncore" bash ../tendency-version/gnn/run_kg_plus.sh 2>&1 | tee -a runs/kgB.out
# 둘 다 끝나면 나머지 (끝난 단계는 건너뜀)
bash ../tendency-version/gnn/run_kg_plus.sh 2>&1 | tee -a runs/kgC.out
```

결과: `runs/kgplus_1p5_32y/kg/score_kgp.json`(표와 짝 부트스트랩), `kg_score.log`, `kg_sets.log`
(세계를 하나씩 뺀 결합의 z500: 각 세계의 몫), 최종 예보 `kg/kgp_2017.npy`(z-score, 67채널).

### 맞춤 해 늘리기: `EXTRA_YEARS` (2012–2015)

학습이 1980–2011이라 2012–2015는 어느 망도 보지 않은 해입니다. `EXTRA_YEARS="2012 2013 2014 2015"`를 주면 모든 세계
(폭마다 멤버 평균, d3m, d3B, nc2, nc6)가 그 해들도 예보하고, Kalman graph를 2012–2016 다섯 해(예보 약 600개, 2016만일 때
약 120개)로 맞춥니다. Transformer 블렌더(`gnn_tfb.py`, `STEPS=tfb`)도 `TFB_FIT_YEARS="2012 2013 2014 2015 2016"`로 같은 예보를
씁니다. 4년 실험에서 결합을 막은 것이 맞출 예보 수(한 해 약 120개)였기 때문입니다.

```bash
export EXTRA_YEARS="2012 2013 2014 2015"      # kgp_env.sh에 넣어 두면 세 창 모두 같은 값
bash ../tendency-version/gnn/run_kg_plus.sh 2>&1 | tee -a runs/kgC.out
```

- 해마다 따로 된 단계(`m7a_2012`, `forem_2012`, `nc6_2012` …)라 2016·2017 결과는 바뀌지 않고, 이미 끝난 실행 뒤에 주면
  빠진 해만 돕니다. 해들은 학습·검증·시험 연도와 겹치면 시작 전에 멈춥니다.
- 이미 2016만으로 맞춘 `kg/kgp.pt`가 있으면 kg 단계가 멈추고 안내합니다. `kg/kgp*`, `kg/score_kgp*`, `kg/kg_sets*`를 다른
  폴더로 옮기고 다시 돌리면 다섯 해로 다시 맞춥니다(`KG_FIT_YEARS`로 해를 직접 정할 수도 있음).
- 비용: 멤버와 섬의 예보가 해 2개에서 6개로 늘어 그 시간이 약 3배, N-core는 CPU로 약 8시간 더, 디스크는 약 190 GB 더
  (해 평균을 만든 뒤 `w*/m7a_*`, `w*/m7b_*`를 지우면 약 115 GB).
- 실행 중인 `run_kg_plus.sh`는 bash가 조금씩 읽으므로, git pull은 실행과 실행 사이에 해 주세요.

## 3. 단계와 결과 파일 (`runs/kgplus_1p5_32y/`)

| 단계 | 내용 | 결과 |
|---|---|---|
| `core` | tendency core U-Net 96/160/224, core_plus_u64의 조리법(G(x), 메모리 8일, substep 4, 곡선 1–4일), `CORE_ITERS` | `core_kgp_u96.pt` |
| `coreB` | manifold core, 폭 64, 차수 < 64, SFNO 3층 + metric block 2, 곡선 1–8일, `COREB_ITERS` | `core_kgp_mf64.pt` |
| `gnn` | 폭마다 GNN `GNN_ITERS`(160,000, KAI 일정), gnn_ro 1,000 it | `w192/gnn.pt`, `w384/gnn_ro.pt` … |
| `gnp` | 폭마다 g0, gnf0, check, gnpS 1,000 it, 2016 하루 오차, 멤버 8+8 → 평균 | `w⟨W⟩/m7_16_2017.npy` |
| `islands` | 가장 넓은 gnn_ro의 5일 예보(34년 매일, 연도별), 이득표, 2단계 core 둘(`S2_ITERS` 1,200), d3m, d3B | `w384/d3m_2017.npy`, `d3B_…` |
| `ncore` | N-core 5.625° 자료(빠진 연도만 받음), Π 장 맞춤(2008–2011), nc2, nc6 | `kg/nc2_2017.npy` … |
| `kg` | Kalman graph 맞춤(2016, `EXTRA_YEARS`가 있으면 그 해들과 2016) → 적용(2017) → 점수, 하나씩 뺀 결합 | `kg/kgp.pt`, `kg/score_kgp.json` |

자주 바꾸는 값: `WIDTHS`("192 384"), `CORE_ITERS`(24000), `COREB_ITERS`(12000), `GNN_ITERS`(160000),
`S2_ITERS`(1200), `BATCH`(8), `CORE_BATCH`(8), `THREADS`(8), `CORE_OPTS`, `COREB_OPTS`(폭),
`NC_FIT_YEARS` / `NC_CLIM_YEARS`(N-core가 학습 연도에서 읽는 두 가지, 기본 2008–2011), `NCORE_REPO`를 비우면 N-core 없이,
`EXTRA_YEARS`(세계가 더 예보할 해, 기본 없음), `KG_FIT_YEARS`(Kalman graph를 맞출 해, 기본 `EXTRA_YEARS` + 2016).

## 4. 시간과 자원 (추정, `STEPS=timing`으로 먼저 재 주세요)

| 학습 | 근거 | 추정 |
|---|---|---|
| tendency core u96, 24,000 it | 32년 core_plus_u64: 8.1 s/it(48,000 it 108.7 h), 연산량 ×1.5 | 약 80 h |
| manifold core, 12,000 it | 잰 적 없음 | 30–60 h |
| GNN 192, 160,000 it | KAI 7.6 M가 0.62 s/it | 30–40 h |
| GNN 384, 160,000 it | 192의 약 4배 매개변수 | 70–100 h |
| gnn_ro, gnpS, 멤버, 5일 예보 34년, 2단계 core 둘 | | 20–30 h |
| N-core (CPU) | 5.625°: nc2 8 s/IC, nc6 50 s/IC, Π 맞춤 약 1.5 h | 약 5 h |

한 장으로 차례로 돌리면 약 10–13일, tmux 두 개로 core와 GNN을 함께 돌리면 약 6–8일로 봅니다.
GNN 384가 가장 길고, 줄이려면 `GNN_ITERS=80000`(절반)이나 `WIDTHS="192 288"`.

디스크: 세계 하나가 한 해 4.6 GB(f16)입니다. 멤버 그룹, 섬, N-core, 결합까지 약 100 GB, 5일 예보 34년이 48 GB,
합쳐 약 150 GB입니다. 다 끝난 뒤 `w*/m7a_*`, `w*/m7b_*`, `meas5_gnn_ro_19*`, `meas5_gnn_ro_200*`는 지워도 됩니다.

## 5. 확인한 것 (2026-12-14, GPU 없는 환경)

- **Kalman graph를 옮긴 코드가 같은 계산인지**: 5.625°의 세계 파일로 `gnn_kg.py sets`를 돌려
  d3m, d3B, m96, nc2, nc6, m128 = 693.3 / ACC 0.440, + m192 = 687.7 / 0.453으로 N-core의 KalmanBlend 결과와 같습니다.
- **N-core 세계를 다른 격자로 옮기는 코드**: 같은 5.625° 격자로 돌리면 보간이 항등이고, 기존 nc2와 z500 차이가
  0.002 z-단위 이하(f16 반올림 크기)입니다.
- **manifold core의 극 행**: 1.5° 격자(극 포함 121행)에서 이전 코드는 `SVD did not converge`로 멈췄습니다
  (sin θ = 0으로 나눔). 극 행을 극에서 1e-6 rad 떨어진 곳의 극한값으로 계산하게 고쳤습니다. 121행에서 변환 왕복 오차
  6e-5, 강체 회전이 l = 1에 100 %, 극 행 오차 1e-6이고, 5.625° 행렬은 이전과 비트 단위로 같습니다.
  같은 수정이 physical_guide_flowmatching과 flow_p_kenel_model(vendored 사본) 두 곳에 있습니다.
- **1.5° 실제 격자에서 끝까지 도는지**: WeatherBench2 1.5° 일평균 2015–2017 각 24일, 작은 망(`SMOKE=1`), CPU로
  core, coreB, gnn, gnp, islands, ncore, kg 전 단계를 폭 두 개(24, 32)로 끝까지 돌렸습니다(4 it짜리 망이라 점수는
  의미 없고, 경로와 모양 확인용입니다). 3일과 5일에는 결합 kgp가 모든 세계보다 낮게 나와(1일은 nc2가 7 m 낮음)
  가중치 계산도 제대로 돕니다.
  시험 중 고친 것:
  - 멤버 표본기(`gnn_fmo.py` libv, `gnn_fmd.py`)는 검증 연도에서 유효일 ±12일(BUF)을 빼고 뽑는데, 24일짜리 해에서는
    뽑을 날이 없어 **끝없이 돌았습니다**. 이제 뽑을 날이 없으면 바로 오류를 내고, BUF는 `GNN_FM_BUF`로 바꿀 수 있습니다
    (기본 12 그대로, 시험만 3). 365일 해에서는 이전과 같은 난수 순서로 같은 멤버가 나옵니다.
  - N-core Π 장 맞춤의 표본 간격을 `NC_PI_STRIDE`(기본 2, 5.625°에서 쓴 값), 개수를 `NC_PI_LIMIT`로 따로 둡니다
    (시험은 한 해에 고르게 12일: 연주기 맞춤에 이틀로는 행렬이 특이).
  - Kalman graph는 세계에 NaN/inf가 있으면 그 세계와 채널 이름을 대고 멈춥니다(발산한 예보를 조용히 섞지 않게).
    시험에서는 4 it 망의 멤버가 7일께 넘쳐서 `GNN_KG_NAN_TO_CLIM=1`로 그 자리를 기후값으로 바꿔 끝까지 돌렸습니다.
  - 시험 망은 CPU 메모리 15 GB에 맞게 `GNN_CKPT=1`(gradient checkpoint)로 돌렸습니다. 실제 실행 기본값도 1입니다.
- **`EXTRA_YEARS`** (2026-12-15): 같은 1.5° 시험 자료에 2014년(24일)을 더해 `EXTRA_YEARS=2014`로 두 폭의 멤버 평균, d3m, d3B,
  nc2, nc6의 2014 예보가 해마다 따로 돌고 IC가 서로 같음을 확인했습니다. 2016만으로 맞춘 결합이 있을 때 kg 단계가 안내하고
  멈추는 것, 옮긴 뒤 2014 + 2016으로 다시 맞추는 것(`fit_years [2014, 2016]`)까지 돌렸습니다. 5.625°에서 `--fit-years 2016`과
  `--fit-years 2016 2016`은 687.7 / 0.453 그대로입니다.
- **확인하지 못한 것**: GPU 실행과 실제 크기의 속도·메모리(`STEPS=timing`), 32년 폴더의 실제 stats.npz와의 결합.

## 6. 5.625° 사슬과 달라진 점

- 5일 예보(섬의 측정)를 연도마다 따로 만듭니다(34년을 한 번에 메모리에 올리지 않게).
- 멤버 두 그룹의 평균을 IC 한 줄씩 냅니다(1.5° 한 해 한 그룹이 4.6 GB).
- Kalman graph를 채널 4개씩 맞추고 적용합니다(가중치는 채널마다 독립이라 결과는 같음).
- N-core의 기후값 포트와 Π 장을 학습 연도에서 읽게 바꿉니다(N-core 기본값 2015–2017은 시험 연도를 포함).
  N-core 코드는 고치지 않고 `gnn_ncp.py`가 불러 쓸 때만 바꿉니다.
