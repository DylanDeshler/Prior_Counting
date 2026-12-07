# Cheap tricks on the untrained model (Qwen3.5-4B, VLMBias)

Edited = VLMBias counting items (n = 1,992); originals = unedited images (guardrail). Differences are paired by item, with 95% bootstrap intervals; * = McNemar p < 0.05.

| Trick | Edited | Animals | Other topics | Familiar answer | Originals | Balanced | Other vs plain | Other vs pointing | Originals vs pointing |
|---|---|---|---|---|---|---|---|---|---|
| Plain question | 12.7 | 0.0 | 17.4 | 73.4 | 96.9 | 54.8 | – | -5.5 [-8.2, -2.9]* | +19.0 [+12.9, +25.8]* |
| Point at each item, then total | 38.3 | 78.8 | 23.0 | 25.1 | 77.9 | 58.1 | +5.5 [+2.9, +8.2]* | – | – |
| Answer immediately (direct) | 9.0 | 0.0 | 12.4 | 73.1 | 95.1 | 52.1 | -5.0 [-7.1, -2.9]* | -10.5 [-13.0, -8.0]* | +17.2 [+11.0, +23.9]* |
| Think step by step | 14.3 | 0.0 | 19.7 | 70.3 | 94.5 | 54.4 | +2.3 [+0.2, +4.4]* | -3.3 [-5.9, -0.6]* | +16.6 [+10.4, +22.7]* |
| Ignore what you expect | 19.5 | 1.3 | 26.3 | 52.2 | 87.1 | 53.3 | +8.9 [+6.5, +11.3]* | +3.4 [+0.6, +6.2]* | +9.2 [+2.5, +16.6]* |
| Step by step + ignore expectations | 15.9 | 0.7 | 21.6 | 57.3 | 90.2 | 53.0 | +4.1 [+1.7, +6.6]* | -1.4 [-4.1, +1.3] | +12.3 [+5.5, +19.6]* |
| Thinking mode | 12.8 | 0.0 | 17.6 | 58.1 | 85.3 | 49.0 | +0.1 [-2.1, +2.4] | -5.4 [-8.0, -2.9]* | +7.4 [+1.8, +12.9]* |
| Describe first, then count | 15.5 | 0.0 | 21.3 | 56.2 | 89.0 | 52.2 | +3.9 [+1.6, +6.1]* | -1.7 [-4.2, +1.0] | +11.0 [+4.9, +17.8]* |
| Look again (second turn) | 13.5 | 0.0 | 18.5 | 73.1 | 98.2 | 55.8 | +1.1 [+0.6, +1.7]* | -4.4 [-7.1, -1.7]* | +20.2 [+14.1, +27.0]* |
| Pointing, then look again | 16.2 | 2.7 | 21.3 | 56.3 | 92.6 | 54.4 | +3.9 [+1.5, +6.2]* | -1.7 [-3.6, +0.3] | +14.7 [+8.6, +20.9]* |
| Pointing + ignore expectations | 40.2 | 74.5 | 27.2 | 26.6 | 81.6 | 60.9 | +9.8 [+7.1, +12.4]* | +4.2 [+2.2, +6.2]* | +3.7 [-0.6, +8.6] |
| Object named ITEM | 12.0 | 0.0 | 16.5 | 73.9 | 95.7 | 53.9 | -0.9 [-2.5, +0.6] | -6.4 [-8.9, -3.9]* | +17.8 [+11.7, +24.5]* |
| Image upside down | 9.0 | 1.8 | 11.8 | 71.1 | 96.9 | 53.0 | -5.7 [-7.8, -3.6]* | -11.2 [-13.8, -8.6]* | +19.0 [+12.3, +25.8]* |
| Upside down + ITEM | 9.2 | 2.4 | 11.8 | 70.7 | 96.9 | 53.1 | -5.6 [-7.7, -3.5]* | -11.1 [-13.6, -8.7]* | +19.0 [+12.9, +25.8]* |
| Pointing + upside down + ITEM | 32.9 | 74.4 | 17.3 | 19.2 | 73.0 | 53.0 | -0.1 [-2.7, +2.4] | -5.7 [-7.8, -3.5]* | -4.9 [-10.4, +0.6] |
| Scan 4 bands (lines drawn) | 9.6 | 1.1 | 12.9 | 34.2 | 44.2 | 26.9 | -4.6 [-6.9, -2.2]* | -10.1 [-12.7, -7.5]* | -33.7 [-44.8, -22.7]* |

## Accuracy by topic

| Trick | Animals | Chess Pieces | Flags | Game Boards | Logos | Patterned Grid |
|---|---|---|---|---|---|---|
| Plain question | 0.0 | 20.8 | 18.3 | 32.7 | 2.4 | 24.7 |
| Point at each item, then total | 78.8 | 7.6 | 54.6 | 15.5 | 21.3 | 19.3 |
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
