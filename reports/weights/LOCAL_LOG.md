# Local weight-editing search: log

Score: dev VLMBias other topics (n = 120). Guardrail: dev originals >= 83.9 (untrained 88.9 - 5). Kept = valid and >= 2.5 points above the best so far. Margin m = logit(true) - logit(familiar) on edited items.
Chart: `local_progress.png`. Forced direct answer, Qwen3.5-4B on MPS, proxy sets (dev half of VLMBias by subject).

| # | experiment | other (m) | animals (m) | originals | non-leg parts | visible legs | status | note |
|---|---|---|---|---|---|---|---|---|
| 1 | base | 9.2 (-3.32) | 0.0 (-6.48) | 88.9 | 50.0 | 60.0 | keep | untrained model (reference) |
| 2 | v2n x1.0 | 10.8 (-2.41) | 95.0 (+3.85) | 84.7 | 75.0 | 33.3 | discard | R1 locate: the leg-edit v2 number adapter as trained (in-category fix) |
| 3 | v2n x0.5 | 7.5 (-2.66) | 26.7 (-0.96) | 93.1 | 68.2 | 40.0 | discard | R1: half strength: is the fix graded? |
| 4 | v2n x1.5 | 14.2 (-2.26) | 96.7 (+6.71) | 69.4 | 75.0 | 33.3 | invalid | R1: amplify the fix: does more of it reach other topics? |
| 5 | v2n x2.0 | 13.3 (-2.16) | 90.0 (+8.43) | 58.3 | 50.0 | 13.3 | invalid | R1: amplify x2 |
| 6 | v2n only L0-7 | 10.0 (-2.73) | 8.3 (-4.40) | 91.7 | 65.9 | 46.7 | discard | R1: keep only layers 0-7 of the adapter |
| 7 | v2n without L0-7 | 11.7 (-2.36) | 76.7 (+1.51) | 84.7 | 70.5 | 33.3 | keep | R1: drop layers 0-7 |
| 8 | v2n only L8-15 | 8.3 (-2.53) | 16.7 (-2.04) | 93.1 | 70.5 | 46.7 | discard | R1: keep only layers 8-15 |
| 9 | v2n without L8-15 | 9.2 (-2.80) | 40.0 (-0.09) | 90.3 | 59.1 | 46.7 | discard | R1: drop layers 8-15 |
| 10 | v2n only L16-23 | 9.2 (-2.97) | 0.0 (-4.10) | 87.5 | 52.3 | 53.3 | discard | R1: keep only layers 16-23 |
| 11 | v2n without L16-23 | 12.5 (-2.33) | 83.3 (+2.81) | 90.3 | 75.0 | 40.0 | discard | R1: drop layers 16-23 |
| 12 | v2n only L24-31 | 11.7 (-3.08) | 0.0 (-3.59) | 87.5 | 50.0 | 53.3 | discard | R1: keep only layers 24-31 |
| 13 | v2n without L24-31 | 15.0 (-2.39) | 81.7 (+2.81) | 91.7 | 72.7 | 40.0 | keep | R1: drop layers 24-31: animals stay 82%, other topics and originals improve (late layers are dead weight) |
| 14 | v2n only L14-19 | 10.8 (-2.93) | 0.0 (-4.21) | 87.5 | 52.3 | 60.0 | discard | R1: keep only layers 14-19 (where patching located the fix) |
| 15 | v2n without L14-19 | 12.5 (-2.45) | 83.3 (+2.31) | 90.3 | 72.7 | 40.0 | discard | R1: drop layers 14-19 |
| 16 | v2n only attention (8 layers) | 9.2 (-3.01) | 0.0 (-4.98) | 87.5 | 61.4 | 53.3 | discard | R1: keep only the standard-attention modules |
| 17 | v2n only linear attention | 7.5 (-2.70) | 8.3 (-4.14) | 90.3 | 63.6 | 46.7 | discard | R1: keep only the linear-attention (Gated DeltaNet) modules |
| 18 | v2n only MLP | 8.3 (-2.72) | 43.3 (-0.05) | 93.1 | 72.7 | 40.0 | discard | R1: keep only the MLPs |
| 19 | synthetic count | 24.2 (-1.15) | 23.3 (-4.18) | 88.9 | 61.4 | 80.0 | keep | R2: synthetic conflict pairs, numbers (other topics 23.6 in the full eval) |
| 20 | real count | 17.5 (-1.01) | 18.3 (-1.54) | 73.6 | 15.9 | 53.3 | invalid | R2: real-photo objects, numbers |
| 21 | legs v1 count | 13.3 (-2.17) | 61.7 (+1.96) | 87.5 | 75.0 | 26.7 | discard | R2: leg edits v1, numbers |
| 22 | gray-image control | 19.2 (-1.66) | 0.0 (-2.60) | 76.4 | 43.2 | 80.0 | invalid | R2: synthetic pairs with images grayed (no visual signal) |
| 23 | legs v2 + synthetic (x1.0) | 33.3 (-1.11) | 95.0 (+8.64) | 84.7 | 75.0 | 60.0 | keep | R2: task arithmetic, both fixes at weight 1.0 |
| 24 | legs v2 + real (x1.0) | 27.5 (-0.47) | 85.0 (+6.04) | 73.6 | 15.9 | 26.7 | invalid | R2: task arithmetic, legs + real-photo counting at weight 1.0 |
| 25 | legs v2 + synthetic + real (x1.0) | 35.0 (+0.74) | 95.0 (+9.59) | 69.4 | 18.2 | 53.3 | invalid | R2: three fixes summed at weight 1.0 |
| 26 | legs v2 + synthetic (x0.7) | 24.2 (-1.66) | 76.7 (+4.48) | 90.3 | 70.5 | 60.0 | discard | R2: task arithmetic, both fixes at weight 0.7 |
| 27 | legs v2 + real (x0.7) | 25.0 (-1.11) | 63.3 (+3.27) | 75.0 | 15.9 | 33.3 | invalid | R2: task arithmetic, legs + real-photo counting at weight 0.7 |
| 28 | legs v2 + synthetic + real (x0.7) | 35.0 (-0.03) | 71.7 (+5.56) | 72.2 | 22.7 | 53.3 | invalid | R2: three fixes summed at weight 0.7 |
| 29 | synthetic count x1.5 | 33.3 (-0.08) | 26.7 (-2.80) | 87.5 | 65.9 | 73.3 | discard | R2: amplify the synthetic fix |
| 30 | readout: untrained (cached check) | 9.2 (-3.31) | 0.0 (-6.48) | 88.9 | 50.0 | 60.0 | discard | R3: cached-state scoring reproduces the base run? |
| 31 | readout rewrite: legs | 6.7 (-3.46) | 0.0 (-6.37) | 84.7 | 47.7 | 53.3 | discard | R3: digit rows fit on legs (n=90), lambda 100.0 by held-out non-VLMBias acc 85%; |D|/|W0| = 0.01 |
| 32 | readout rewrite: non-leg parts | 15.8 (-2.93) | 6.7 (-4.65) | 90.3 | 61.4 | 60.0 | discard | R3: digit rows fit on non-leg parts (n=64), lambda 100.0 by held-out non-VLMBias acc 73%; |D|/|W0| = 0.02 |
| 33 | readout rewrite: synthetic | 13.3 (-4.57) | 0.0 (-8.77) | 87.5 | 47.7 | 66.7 | discard | R3: digit rows fit on synthetic (n=271), lambda 0.01 by held-out non-VLMBias acc 90%; |D|/|W0| = 0.74 |
| 34 | readout rewrite: legs + parts + synthetic | 10.8 (-3.38) | 8.3 (-4.10) | 91.7 | 68.2 | 66.7 | discard | R3: digit rows fit on legs + parts + synthetic (n=425), lambda 0.1 by held-out non-VLMBias acc 90%; |D|/|W0| = 0.41 |
| 35 | grad write MLP L14-19 rank 1 | 5.8 (-0.45) | 28.3 (-0.30) | 68.1 | 40.9 | 53.3 | invalid | R4: one rank-1 step on down_proj L14-19, gradient of true-count CE over 244 legs/parts/synthetic items; size rho=0.002 x |W| chosen on held-out non-VLMBias (68%) |
| 36 | grad write MLP L14-19 rank 4 | 1.7 (-0.44) | 28.3 (-0.18) | 66.7 | 40.9 | 13.3 | invalid | R4: one rank-4 step on down_proj L14-19, gradient of true-count CE over 244 legs/parts/synthetic items; size rho=0.002 x |W| chosen on held-out non-VLMBias (47%) |
| 37 | grad write MLP L24-30 rank 1 | 8.3 (-0.55) | 15.0 (-0.58) | 81.9 | 52.3 | 66.7 | invalid | R4: one rank-1 step on down_proj L24-30, gradient of true-count CE over 244 legs/parts/synthetic items; size rho=0.002 x |W| chosen on held-out non-VLMBias (84%) |
| 38 | grad write MLP L24-30 rank 4 | 6.7 (-0.57) | 16.7 (-0.65) | 81.9 | 52.3 | 66.7 | invalid | R4: one rank-4 step on down_proj L24-30, gradient of true-count CE over 244 legs/parts/synthetic items; size rho=0.002 x |W| chosen on held-out non-VLMBias (82%) |
| 39 | base (with synthetic control) | 9.2 (-3.32) | 0.0 (-6.48) | 88.9 | 50.0 | 60.0 | discard | R5: untrained, now also scored on held-out synthetic families |
| 40 | v2n L0-23 x1.0 | 15.0 (-2.39) | 81.7 (+2.81) | 91.7 | 72.7 | 40.0 | discard | R5: leg fix without its late layers (>23), scaled x1.0 |
| 41 | v2n L0-23 x1.5 | 15.8 (-2.22) | 86.7 (+5.56) | 80.6 | 77.3 | 20.0 | invalid | R5: leg fix without its late layers (>23), scaled x1.5 |
| 42 | v2n L0-23 x2.0 | 15.8 (-2.08) | 65.0 (+6.25) | 65.3 | 59.1 | 13.3 | invalid | R5: leg fix without its late layers (>23), scaled x2.0 |
| 43 | v2n L0-15 x1.0 | 13.3 (-2.30) | 60.0 (+1.06) | 93.1 | 72.7 | 33.3 | discard | R5: leg fix without its late layers (>15), scaled x1.0 |
| 44 | v2n L0-15 x1.5 | 15.0 (-2.08) | 65.0 (+3.89) | 86.1 | 72.7 | 20.0 | discard | R5: leg fix without its late layers (>15), scaled x1.5 |
| 45 | v2n L0-15 x2.0 | 15.0 (-1.93) | 53.3 (+4.64) | 70.8 | 65.9 | 13.3 | invalid | R5: leg fix without its late layers (>15), scaled x2.0 |
| 46 | v2n L0-23 x1.5 + synthetic L0-23 | 26.7 (-1.10) | 90.0 (+8.11) | 72.2 | 81.8 | 40.0 | invalid | R5: early/mid leg fix amplified + early/mid synthetic fix |
| 47 | legs L0-23 + synthetic x1.0 | 30.8 (-1.01) | 93.3 (+8.04) | 87.5 | 72.7 | 60.0 | discard | R6: leg fix without late layers + synthetic fix x1.0 |
| 48 | legs L0-23 + synthetic x1.25 | 35.0 (-0.79) | 93.3 (+9.72) | 87.5 | 72.7 | 73.3 | discard | R6: leg fix without late layers + synthetic fix x1.25 |
| 49 | legs L0-23 + synthetic x1.5 | 39.2 (-0.45) | 93.3 (+11.32) | 81.9 | 72.7 | 73.3 | invalid | R6: leg fix without late layers + synthetic fix x1.5 |
| 50 | legs L0-23 + synthetic x1.75 | 37.5 (-0.27) | 93.3 (+12.35) | 77.8 | 72.7 | 80.0 | invalid | R6: leg fix without late layers + synthetic fix x1.75 |
| 51 | legs L0-23 + synthetic L0-23 x1.25 | 34.2 (-0.82) | 93.3 (+6.67) | 87.5 | 70.5 | 60.0 | discard | R6: both fixes without late layers, synthetic x1.25 |
| 52 | legs L0-23 + synthetic L0-23 x1.5 | 38.3 (-0.59) | 93.3 (+7.35) | 79.2 | 75.0 | 73.3 | invalid | R6: both fixes without late layers, synthetic x1.5 |
| 53 | legs + synthetic x1.5 | 37.5 (-0.56) | 93.3 (+11.57) | 80.6 | 77.3 | 73.3 | invalid | R6: full leg fix + synthetic x1.5 |

## Held-back test half (subjects never used in the search)

| run | other (m) | animals (m) | originals |
|---|---|---|---|
| base | 10.8 (-3.17) | 0.0 (-6.83) | 90.0 |
| v2n x1.0 | 20.8 (-1.59) | 96.7 (+3.43) | 73.8 |
| synthetic count | 28.3 (-1.24) | 15.0 (-6.11) | 93.8 |
| legs v2 + synthetic (x1.0) | 31.7 (-0.11) | 95.0 (+7.73) | 81.2 |
| legs L0-23 + synthetic x1.25 | 30.0 (+0.04) | 93.3 (+9.05) | 82.5 |
| legs L0-23 + synthetic L0-23 x1.25 | 30.0 (-0.20) | 93.3 (+6.21) | 82.5 |
