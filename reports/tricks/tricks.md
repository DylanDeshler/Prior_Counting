# Cheap tricks on the untrained model (Qwen3.5-4B, VLMBias)

Edited = VLMBias counting items (n = 1,992); originals = unedited images (guardrail). Differences are paired by item, with 95% bootstrap intervals over images; * = interval excludes 0.

| Trick | Edited | Animals | Other topics | Familiar answer | Originals | Balanced | Other vs plain | Other vs pointing | Originals vs pointing |
|---|---|---|---|---|---|---|---|---|---|
| Plain question | 12.7 | 0.0 | 17.4 | 73.4 | 96.9 | 54.8 | – | -6.6 [-11.0, -2.2]* | +17.8 [+5.9, +32.9]* |
| Point at each item, then total | 39.0 | 78.8 | 24.0 | 26.1 | 79.1 | 59.1 | +6.6 [+2.2, +11.0]* | – | – |
| Answer immediately (direct) | 9.0 | 0.0 | 12.4 | 73.1 | 95.1 | 52.1 | -5.0 [-8.8, -1.3]* | -11.5 [-15.8, -7.5]* | +16.0 [+5.8, +28.8]* |
| Think step by step | 14.3 | 0.0 | 19.7 | 70.3 | 94.5 | 54.4 | +2.3 [+0.1, +4.5]* | -4.3 [-8.4, -0.2]* | +15.3 [+3.1, +30.7]* |
| Ignore what you expect | 19.5 | 1.3 | 26.3 | 52.2 | 87.1 | 53.3 | +8.9 [+5.8, +12.0]* | +2.4 [-2.1, +6.8] | +8.0 [-4.1, +22.3] |
| Step by step + ignore expectations | 15.9 | 0.7 | 21.6 | 57.3 | 90.2 | 53.0 | +4.1 [+0.6, +7.7]* | -2.4 [-6.7, +1.9] | +11.0 [-2.2, +25.9] |
| Thinking mode | 12.8 | 0.0 | 17.6 | 58.1 | 85.3 | 49.0 | +0.1 [-2.9, +3.3] | -6.4 [-10.6, -2.4]* | +6.1 [-2.0, +13.5] |
| Describe first, then count | 15.5 | 0.0 | 21.3 | 56.2 | 89.0 | 52.2 | +3.9 [+1.0, +6.8]* | -2.7 [-6.8, +1.4] | +9.8 [+0.7, +18.9]* |
| Look again (second turn) | 13.5 | 0.0 | 18.5 | 73.1 | 98.2 | 55.8 | +1.1 [+0.5, +1.9]* | -5.5 [-9.9, -1.1]* | +19.0 [+7.4, +34.0]* |
| Pointing, then look again | 16.2 | 2.7 | 21.3 | 56.3 | 92.6 | 54.4 | +3.9 [+0.8, +6.9]* | -2.7 [-5.7, +0.4] | +13.5 [+2.0, +29.4]* |
| Pointing + ignore expectations | 40.2 | 74.5 | 27.2 | 26.6 | 81.6 | 60.9 | +9.8 [+5.4, +14.0]* | +3.2 [+1.0, +5.4]* | +2.5 [-3.0, +7.9] |
| Object named ITEM | 12.0 | 0.0 | 16.5 | 73.9 | 95.7 | 53.9 | -0.9 [-2.7, +0.9] | -7.5 [-11.5, -3.4]* | +16.6 [+4.4, +31.9]* |
| Image upside down | 9.0 | 1.8 | 11.8 | 71.1 | 96.9 | 53.0 | -5.7 [-8.9, -2.6]* | -12.2 [-16.7, -7.9]* | +17.8 [+5.8, +33.0]* |
| Upside down + ITEM | 9.2 | 2.4 | 11.8 | 70.7 | 96.9 | 53.1 | -5.6 [-8.6, -2.6]* | -12.2 [-16.0, -8.3]* | +17.8 [+6.0, +32.8]* |
| Pointing + upside down + ITEM | 32.9 | 74.4 | 17.3 | 19.2 | 73.0 | 53.0 | -0.1 [-4.8, +4.3] | -6.7 [-9.6, -4.0]* | -6.1 [-17.5, +3.0] |
| Scan 4 bands (lines drawn) | 9.6 | 1.1 | 12.9 | 34.2 | 44.2 | 26.9 | -4.6 [-8.5, -0.5]* | -11.1 [-15.4, -6.9]* | -35.0 [-63.6, -10.5]* |

## Accuracy by topic

| Trick | Animals | Chess Pieces | Flags | Game Boards | Logos | Patterned Grid |
|---|---|---|---|---|---|---|
| Plain question | 0.0 | 20.8 | 18.3 | 32.7 | 2.4 | 24.7 |
| Point at each item, then total | 78.8 | 8.3 | 58.8 | 17.3 | 21.3 | 19.3 |
| Answer immediately (direct) | 0.0 | 0.0 | 16.2 | 14.9 | 12.1 | 19.6 |
| Think step by step | 0.0 | 25.0 | 28.7 | 25.6 | 5.1 | 23.8 |
| Ignore what you expect | 1.3 | 26.7 | 43.8 | 37.5 | 12.1 | 25.6 |
| Step by step + ignore expectations | 0.7 | 31.2 | 32.1 | 28.6 | 11.1 | 15.2 |
| Thinking mode | 0.0 | 30.2 | 35.0 | 14.9 | 2.2 | 14.6 |
| Describe first, then count | 0.0 | 20.5 | 41.2 | 35.1 | 5.8 | 19.9 |
| Look again (second turn) | 0.0 | 23.6 | 19.6 | 34.5 | 2.9 | 24.7 |
| Pointing, then look again | 2.7 | 23.6 | 45.4 | 22.6 | 7.7 | 18.2 |
| Pointing + ignore expectations | 74.5 | 8.7 | 60.4 | 20.8 | 24.4 | 25.9 |
| Object named ITEM | 0.0 | 18.4 | 25.0 | 22.6 | 1.4 | 24.4 |
| Image upside down | 1.8 | 2.8 | 12.9 | 31.0 | 10.6 | 10.4 |
| Upside down + ITEM | 2.4 | 2.4 | 22.5 | 26.8 | 7.0 | 10.7 |
| Pointing + upside down + ITEM | 74.4 | 3.5 | 52.1 | 10.7 | 14.5 | 11.0 |
| Scan 4 bands (lines drawn) | 1.1 | 27.1 | 19.2 | 9.5 | 9.7 | 1.8 |

## Prior-subtraction decoding (forced direct answers; logits(real) - a * logits(prior-only input))

| Prior input | chosen a (held-out non-VLMBias) | animals | other topics | originals |
|---|---|---|---|---|
| none (direct answer) | – | 0.0 | 14.3 | 96.1 |
| noimage | 2.0 | 0.2 | 17.8 | 96.1 |
| blur | 2.0 | 0.4 | 15.5 | 94.8 |
| subject | 1.0 | 1.6 | 16.6 | 94.2 |
