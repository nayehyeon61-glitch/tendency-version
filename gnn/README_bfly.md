# 기후 나비효과 벤치마크 (2026-12-19)

모델이 대기의 **나비효과**를 갖고 있는지 재는 벤치마크입니다. 나비효과란 아주 작은 초기 차이도 빠르게 자라서,
초기값을 아무리 정확히 해도 예측에 한계가 생기는 성질입니다(Lorenz 1969).
물리 기반 모델은 이 성질을 갖고 있고, 지금까지 나온 AI 모델은 대부분 갖고 있지 않다고 보고됐습니다.

## 웹 조사: 참고한 벤치마크

| 출처 | 무엇을 재나 | 이 코드에서 쓴 것 |
|---|---|---|
| Selz & Craig 2023, GRL, [doi:10.1029/2023GL105747](https://doi.org/10.1029/2023GL105747) | ECMWF EDA 섭동을 100 %와 0.1 %로 줄여 Pangu와 ICON 비교. 300 hPa **DKE** 시계열과 스펙트럼. Pangu는 0.1 %도 100 %와 같은 속도로 자라 선이 평행 이동만 함 (72시간에 ICON보다 5자리 작음). 큰 섭동(100 %)에서는 두 모델이 비슷함 | 진폭 사다리, DKE300, 스펙트럼, "평행선" 판정 |
| "Butterfly Effect and the KE Cascade in Probabilistic MLWP", [arXiv 2609.18489](https://arxiv.org/abs/2609.18489) | NeuralGCM-ENS, FourCastNet 3, AIFS-ENS, GenCast 대 IFS-ENS. DKE 스펙트럼의 정점이 큰 규모로 옮겨 가는가(상향 캐스케이드) | 작은 규모 섭동(`small`)과 규모별 DKE 몫 |
| "Missing the Butterfly and Predicting the Past", [arXiv 2608.25835](https://arxiv.org/abs/2608.25835) | AI 모델은 모두 나비효과가 없고, 원인은 학습 자료의 coarse-graining(빠르고 작은 규모 제거)이라고 주장 | 5.625° 일평균이 바로 강한 coarse-graining이라는 해석 |
| Testing the Limit of Atmospheric Predictability with ML, [arXiv 2504.20238](https://arxiv.org/abs/2504.20238) | GraphCast 초기값 최적화로 오차 배가 시간 5.8일 측정 | 배가 시간 지표 |
| ChaosBench (NeurIPS 2024), [arXiv 2402.00712](https://arxiv.org/abs/2402.00712) | S2S(최대 44일) 벤치마크, 물리 기반 지표 | 이후 확장 후보 |
| WeatherBench 2, [arXiv 2308.15560](https://arxiv.org/abs/2308.15560) | 앙상블 CRPS, spread-skill ratio | perfect-model ACC, 차이/오차 분산 비 |

## 실험 (`gnn_bfly.py`)

**twin (쌍둥이 실험)**: 대조는 분석값 x0에서, 멤버는 x0 + δ에서 10일 예보합니다. δ = α · (x_r1 − x_r2)/√2,
x_r1, x_r2는 학습 연도에서 같은 계절(±15일)의 아무 날 둘입니다. 그래서 δ는 균형 잡힌 실제 구조이고, α는 포화 수준(서로 무관한 두 상태의 차이)에 대한 비율입니다.
α = 0.1, 0.01, 0.001, 0.0001 (0.1이 오늘날 z500 분석 오차쯤). 종류는 `full`(전체)과 `small`(동서 파수 k ≥ 9만, 같은 크기로 맞춤).
α = 0으로 대조를 한 번 더 돌려 수치 잡음 바닥도 잽니다.

**analog (자연의 기준)**: 시험 연도 각 날짜에 대해 학습 4년에서 가장 가까운 날(z500 편차, 20–90N, ±30일)을 찾고,
자연(ERA5)에서 두 날이 갈라지는 속도와 모델이 두 날에서 출발했을 때 갈라지는 속도를 비교합니다.

**지표** (`gnn_bfly_report.py`)

- 성장률 λ(t) = d ln DKE/dt, 배가 시간 (0–3일)
- **나비효과 지수 BI(t)** = 1 − ln(D_s(t)/D_b(t)) / ln(D_s(0)/D_b(0)). 0이면 작은 섭동과 큰 섭동의 선이 평행(초기 크기를 잊지 않음, 예측 한계 없음),
  1이면 작은 섭동이 큰 섭동을 따라잡음(진폭과 상관없는 고유 한계, 나비효과)
- 초기 성장률 비 (가장 작은 α / 가장 큰 α, 첫날): 다규모 혼돈이면 1보다 훨씬 큼
- 규모별 DKE 몫 (k0–3 대규모 몫), 포화 비율, perfect-model ACC

## 결과 (2017년, IC 24개 15일 간격, 멤버 2, CPU, 모델 하나당 7–10분)

| | gnn_ro | gnpS |
|---|---|---|
| 수치 잡음 바닥 (α = 0) | 0 | 0 |
| BI full, 1/3/5/10일 | 0.001 / 0.002 / 0.009 / 0.058 | 0.003 / 0.007 / 0.009 / 0.064 |
| BI small, 1/3/5/10일 | 0.001 / 0.003 / 0.013 / 0.068 | 0.002 / 0.006 / 0.014 / 0.086 |
| DKE 성장 배수 10일, α = 1e-4 / 0.1 | ×71 / ×32 | ×81 / ×33 |
| 배가 시간 0–3일 (full, α = 1e-4) | 1.73일 | 1.52일 |
| 초기 성장률 비 small/big (full / small) | 1.03 / 1.73 | 1.11 / 1.31 |
| α = 1e-4의 10일 DKE / 포화 | 3.6e-7 | 4.2e-7 |
| small: k0–3 몫 0 / 3 / 10일 | 0.00 / 0.27 / 0.32 | 0.00 / 0.26 / 0.30 |
| perfect-model ACC z500 (α = 0.1) 1/3/5/10일 | 0.994 / 0.986 / 0.966 / 0.829 | 0.993 / 0.985 / 0.960 / 0.816 |
| 쌍둥이 차이 분산 / 실제 오차 분산, z500 (α = 0.1) 3/5/10일 | 0.13 / 0.11 / 0.22 | 0.16 / 0.15 / 0.24 |
| analog: 모델/자연 갈라짐 성장 z500 NH 1/3/5/10일 | 0.97 / 0.92 / 0.89 / 0.91 | 0.98 / 0.91 / 0.84 / 0.85 |

읽기:

1. **두 모델 모두 나비효과가 없습니다.** α를 1000배 줄여도 성장 배수가 같아(×71) DKE/α² 선이 겹칩니다(`bfly_report_dke.png`).
   BI는 5일까지 0.01 이하, 10일에도 0.06–0.09입니다. Selz & Craig의 Pangu와 같은 실패 유형입니다. α = 1e-4로 시작하면 10일 뒤에도 포화의 백만분의 일도 안 되니,
   이 모델들 안에서는 초기값만 정확하면 예측 한계가 사실상 없습니다.
2. gnpS(core 포함)는 gnn_ro보다 조금 빨리 자라고(배가 1.52일 대 1.73일), small 섭동에서 진폭 의존이 약간 있습니다(BI 10일 0.086). tendency core가 약간의 혼돈을 더하지만 작습니다.
3. **상향 캐스케이드는 있습니다.** k ≥ 9에만 넣은 섭동이 3일이면 k0–3에 27 %가 옮겨 갑니다. 다만 첫날은 작은 규모가 거의 자라지 않습니다(×1.02, 감쇠).
4. **오늘의 10일 오차는 혼돈보다 모델 오차가 대부분입니다.** 분석 오차 크기(α = 0.1)의 쌍둥이 차이는 실제 오차 분산의 11–24 %이고, perfect-model ACC는 10일에 0.82–0.83입니다 (실제 단일 모델 ACC ~0.3–0.4).
   day10-diagnosis의 "초기 오차의 성장" 해석은 모델 자신의 역학 기준으로는 크지 않다는 뜻입니다. 단, α = 0.1이 실제 분석 오차라는 것은 가정입니다.
5. analog 기준은 이번 자료로는 약합니다. 4년에서 찾은 가장 가까운 날도 DKE 197 m²/s²로 포화(217)에 가까워, 자연 쪽 선은 처음부터 포화입니다.
   모델은 두 상태를 서로 당겨 붙입니다(197 → 162, 감쇠). 32년 자료(+ 버전)라면 analog가 훨씬 가까워 이 비교가 의미 있어집니다.

주의: Selz & Craig의 ICON 성장률(300 hPa DKE 1.7/일, 배가 0.4일)은 시간별 고해상도 값이라, 5.625° 일평균의 배가 시간과 바로 비교할 수 없습니다.
같은 격자에서 비교하려면 물리 모델(예: NeuralGCM 결정론 버전이나 저해상도 GCM)을 같은 프로토콜로 돌리는 것이 다음 단계입니다.

## 실행

```bash
source env_bfly.sh                       # PGCFM_REPO, GNN_DATA, GNN_BASE(stats.npz, core), GNN_OUT(체크포인트), 5p625
pip install git+https://github.com/patrick-kidger/torchcubicspline.git   # climode 의존 (gnp 계열)
python gnn/gnn_bfly.py twin   --tag gnn_ro --name bfly_gnn_ro           # 7분 (CPU 2스레드)
python gnn/gnn_bfly.py analog --tag gnn_ro --name bfly_gnn_ro --ic-stride 5
python gnn/gnn_bfly.py twin   --tag gnpS   --name bfly_gnpS             # 10분
python gnn/gnn_bfly.py analog --tag gnpS   --name bfly_gnpS --ic-stride 5
python gnn/gnn_bfly_report.py --names bfly_gnn_ro bfly_gnpS --out bfly_report
```

`--alphas`, `--kinds`, `--members`, `--ic-stride`, `--small-k`로 바꿀 수 있고, 끊기면 `<name>_twin.part.npz`에서 이어집니다.
어떤 체크포인트든 `--tag`로 넣으면 됩니다 (gnn, gnn_ro, gnif, gnp, gnph: `gnn_hot.make_model`이 만듭니다).
결과와 그림: 프로젝트 폴더 `kfc5_5p625/bfly/`.
