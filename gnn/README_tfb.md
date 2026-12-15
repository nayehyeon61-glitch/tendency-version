# Transformer blender (TFB) on the Kalman graph — 2026-12-15

The three layers of the best combination — (1) KAI GNN member means m7_16 / m128 / m192, (2) tendency core islands
d3m / d3B, (3) N-core nc2 / nc6 (+ climatology) — are blended by the Kalman graph (KG) with fixed weights per lead,
spherical-harmonic band and channel. `gnn_tfb.py` tilts those weights per forecast with one tiny transformer:

- tokens = the (world, band) pairs of a forecast day (8 x 4 = 32), read with lead, channel and latitude zone
  (edges +-30 deg); inputs are truth-free: band anomaly energy of the world, its distance from the KG blend, the KG
  weight, the blend's band energy;
- one pre-norm attention layer, d 16, 2 heads (2,753 parameters); output delta (zero-initialised, capped at 1,
  L2-penalised) multiplies the KG weights, renormalised over the worlds;
- trained on per-forecast Gram matrices of the band errors (exact MSE, no fields), with the KG cross-fitted inside
  the training forecasts as the base; 4 seeds averaged.

## Result, 4 years (train 2012-2015, fit 2016 118 ICs, test 2017 119 ICs, 5.625 deg)

Contiguous 4-fold CV on 2016 (z500 RMSE gain vs the KG at days 1/3/5/7/10, positive = better):

| config | gain |
|---|---|
| lambda 0.01, 200 steps (**picked**) | 0.92 / 0.38 / 0.33 / 0.59 / 0.21 |
| lambda 0.01, 600 steps | 0.84 / -0.22 / -0.18 / -0.14 / -0.60 |
| lambda 0.1, 200 steps | 0.57 / 0.25 / 0.14 / 0.25 / 0.12 |
| lambda 0.1, 600 steps | 0.60 / -0.22 / -0.21 / -0.10 / -0.05 |
| static KG per latitude zone (no transformer) | 0.2 / 0.0 / -0.3 / -0.6 / -1.1 |

Test 2017 (z500 RMSE at 1/3/5/7/10 days, ACC day 10):

| | z500 | ACC10 |
|---|---|---|
| KG (best, d3m,d3B,m7_16,nc2,nc6,m128,m192) | 101.9 / 289.6 / 470.4 / 593.3 / 687.7 | 0.453 |
| TFB | 100.9 / 288.7 / 470.5 / 594.0 / 688.2 | 0.452 |

Paired bootstrap TFB - KG (m, 95 %): d1 -0.98 [-1.17,-0.78], d3 -0.87 [-1.21,-0.53], d5 +0.12 [-0.49,0.71],
d7 +0.66 [0.06,1.29], d10 +0.50 [-0.06,1.07]. t850 -0.01 to -0.02 K at every lead (significant, tiny).
The weights move little (mean |W - KG| 0.09); day 10 a bit more to m192 (0.30 -> 0.34).

Reading: with ~120 fit forecasts the blender learns the short-range part (days 1-3, where errors are small and
state-dependent weighting is well estimated) and nothing at day 10; longer training already overfits. The same
limit as the 12-12 blend ladder: the blend's data, not its form, is the bottleneck.

## In the + version (run_kg_plus.sh, step `tfb`, opt-in)

    EXTRA_YEARS="2012 2013 2014 2015" STEPS="... kg tfb" ... bash gnn/run_kg_plus.sh   # TFB_FIT_YEARS defaults to EXTRA_YEARS + 2016

It needs every world's forecasts for each fit year. With training 1980-2011, the worlds can be run on 2012-2016
(none of it is trained on): 5 x ~120 = ~600 fit forecasts at the 3-day IC stride (or ~1,800 daily), which is the
regime where a learned blender can pay at day 10. With only 2016 it is the 4-year situation again.
