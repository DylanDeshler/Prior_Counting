# counterpoint-vlm: progress report and one-week experiment plan

*Status as of 2026-11-05 (baseline, pointing baseline, C-count pilot and C-blind done). Companion to `data_generation_spec.md`, `vlm_prior_counting_design.md` and the proposal.*

## 1. Summary

**Question.** When a VLM sees a counterfactual image (a five-legged dog, a seven-pip die), it often answers
from its prior ("4", "6"). Which synthetic fine-tuning data fixes this?
- **Study 1:** conflict data vs neutral "skill" data, crossed with count-only vs point-then-count targets.
- **Study 2:** how realistic the training images must be (rendered L0 → edited real photos L2/L3).

**Done so far:**
- **Evaluation harness:** VLMBias plus every generated test set; LoRA adapters or merged checkpoints.
- **Base-model baseline:** Qwen3.5-4B on VLMBias, 10.8% accuracy / 72.7% bias on the counting items.
- **Data pipeline:**
  - All of Study 1's training data and the T0 count test set.
  - Study 2 at L0 (count) and L2 (color, real photos), with T2 color.
  - Automated QA, a viewer, and a static report.
- **Last full build:** 45,690 records and 246,608 export rows; every CI check passes.

**Baseline (Nov 4):** VLMBias counting accuracy 12.7% / bias 73.4% against 96.9% on unedited images,
so Gate 0 passes. T0 count conflict dose is 42%. Real-photo color shows no bias (1%), so color can't
show a bias fix for this model (§3.1).

**Not done:** no LoRA has been trained yet. The training and eval scripts are written but untested (§6.3).
Two GPU-based data checks haven't run because the shared GPU was busy.

**This week's goal:** train and evaluate the Study 1 core 2×2 (one seed), its three controls, and a first
Study 2 color pair. Show the results with the baseline and the data report, whether the effects are
positive or null.

---

## 2. What has been built

### 2.1 Evaluation harness: `run_vlms_are_biased.py`

- **Inputs:** VLMBias (`--split main|original|...`) or any generated pool (`--records <dir|pool|records.jsonl>`).
- **Models:** the base model, PEFT LoRA adapters (`--adapters`), or a merged checkpoint (`--model path`).
- **Backends:** vLLM by default on GPU (FlashAttention, MTP speculative decoding when no adapters are loaded),
  or HF transformers + PEFT. Greedy decoding, thinking off unless `--thinking`.
- **Metrics:**
  - Accuracy and bias rate (the share of answers equal to the familiar answer, counterfactuals only).
  - Per topic, per family and role, pooled by role (canonical / counterfactual / neutral).
  - **Counting-only** for VLMBias main (the 1,992-item primary outcome).
- **Parsing:** the shared `answer_parsing.py`, also used by the data checks. It takes the last `{…}`, or a
  bare answer reply.
- **Robustness:**
  - Resumable; results are written incrementally and re-scored from stored responses.
  - Per-question progress bar.
  - Merged checkpoints get unique result names.

### 2.2 Data generation: `datagen/` (spec §3–§6, §9, §10)

| Pool | What | Size (4N where applicable) |
|---|---|---|
| `shared_range` | Neutral large-count shapes, 12–51 (U = 51 from VLMBias's largest count), in every arm | 1,024 |
| `e1/conflict` | 9 rendered families: die, playing card, domino, clock (hour marks), stop sign, star, calendar, piano, Rubik's face; canonical/counterfactual pairs | 3,584 pairs |
| `e1/neutral` | Geometric twins, count histogram matched family by family | 7,168 |
| `e1/dice` | Dice pairs (B-count control) | 3,584 pairs |
| `e1/val_*` | Synthetic validation, disjoint seeds | 1,024 per data type |
| `tests/T0/count` | Held-out families: traffic lights, snowflakes | 1,000 pairs |
| `e2/L0/count` | Stop signs (Δ ±1,2) + numeral clocks (Δ −1..−3) | 4,096 pairs |
| `e2/L2/color` | Real COCO/LVIS photos, CIELAB recolor; conflict (CoDa "single") + neutral (CoDa "any") | conflict ≈ 2.2k pairs (supply-limited), neutral 4,096 |
| `tests/T2/color` | Held-out color objects on reserved photos | ≈ 400 of 500 targeted |

**Exports** (`data/exports/<arm>/<model>/<format>/{train,val,train_rl}.jsonl`). The format is ms-swift /
LLaMA-Factory `messages + images`. The RL files add the ground-truth answer and points. Exports are
byte-identical on re-export.

| Export arm | Design-doc name | Images | Target format |
|---|---|---|---|
| `conflict-count` | C-count | conflict pairs + shared | `number` → `{7}` |
| `conflict-point` | C-point | same | `points` → point JSON, then `Total: {7}` |
| `neutral-count` | N-count | neutral twins + shared | `number` |
| `neutral-point` | N-point | same | `points` |
| `neutral-list` | N-enum | same | `list` → `pip 1, …, pip 7. Total: {7}` |
| `conflict-blind` | C-blind | conflict pairs as gray frames + real shared block | `number` |
| `dice-only` | B-count | dice pairs + shared | `number` |
| `neutral-randpoint` | N-randpoint (conditional) | neutral twins + shared | `randpoints` |
| `C-L2`, `N-L2`, `C-L2x4`, `N-L2x4` | Study 2 L2 (color only for now) | L2 color (+ L2 count later) + shared | `number` / `points` |
| `C-L0`, `C-L0x4` | Study 2 L0 | stop signs, numeral clocks + shared | `number` / `points` |

Every Exp 1 arm has 8,192 training images. Qwen3.5 points use a 0–1000 grid, pending the probe in §6.1;
Qwen2.5-VL points use pixels.

**Quality controls** (`python -m datagen check` runs all of them; the last run passed everything):
- **Reproducible:** every record regenerates byte-for-byte from its metadata.
- **Counts verified:** each count by an independent pixel recount of a clean render; each color by
  naming the recolored pixels. Failures are resampled and logged.
- **Points inside masks:** every ground-truth point lies inside its unit mask.
- **Pairs:** each edit is confined to the object, and both images of a pair share compression.
- **Distributions:** Δ is exactly uniform per family, twin and crowd histograms match, family quotas are
  equal, templates are split 50/50.
- **Leakage:** no held-out families or objects in training; no POPE/ORIC image IDs; no perceptual-hash
  near-duplicates of eval images; no photo in both training and T2.
- **Length rule:** passes with both tokenizers (1,365 / 1,431 of 1,536 tokens).
- **Exports parse** with the eval parser.

**Tooling:**
- `preview`: a small version of everything in about 3 minutes.
- `all`: the full pipeline, resumable.
- `view`: a browser viewer over an SSH tunnel, with overlays, pair diffs, flagging, and the blind
  click-to-count audit for Gate 4.
- `report`: a static tarball with plots, galleries, contact sheets and CI results.
- `stats`.
- `--data PATH` on every command; logs for the GPU tools.

### 2.3 Decisions and deviations from the spec

| Date | Decision | Why |
|---|---|---|
| 10-05 | Placement minimum object size 190 → 130 px; dense families (calendar, card, Rubik's) ≥ 220 px with units ≥ 20 px; card pips 9.5% → 12% of card height | Centered objects violated "anywhere in frame"; the base model couldn't count small, dense units even on canonicals |
| 10-05 | Box-filter supersampling; numeral masks = text boxes | Lanczos leaked edits outside the object box; centroids of "11" fell between digits |
| 10-06 | **Emoji dropped as a source** (no L0 color, no L0 neutral crowds, no T0 color) | Stylized, multi-colored, ambiguous labels; no color bias at L0 (95% correct). Color moved to L2 real photos |
| 10-06 | Visual CounterFact exclusion uses its **color split only** | Its size split doesn't ask about color |
| 10-06 | **≥ 70% single-color rule** for color objects (deep shadows and highlights discounted), checked per object and per image | "What color is the watch?" had several right answers |
| 10-06 | L2 color masks come from **LVIS annotations** (no SAM 3) | Spec §5.5 allows LVIS masks for color; SAM 3 is for mined count families / L3 |
| 10-06 | Display/print surfaces excluded (billboard, poster, sign, screen) | Recoloring tints the picture they show |
| 10-07 | Δ fixed per item, cycling through allowed values; star recount merges close vertices | Retries had skewed the Δ histograms (3-point stars under-represented) |

---

## 3. Results so far

Read §3.0 first: results grouped by hypothesis, with strategies and datasets in separate sections and
descriptive names. §3.1 onward is the chronological log (run ids, details, corrections) it summarizes.

### 3.0 Results by hypothesis (updated 2026-11-24)

**How the question evolved.** Each result set the next step:
1. *Does the model have a count prior?* Yes: 12.7% on edited VLMBias images vs 96.9% on the originals.
2. *Pointing at each object breaks it (prompt).* Partly: 39%, at -18 on originals. This became the bar to beat.
3. *Instructions alone are enough* (step by step, "ignore what you expect", thinking mode). No: animals stay at 0-1%.
4. *Synthetic conflict pairs transfer.* Solved in synthetic data, not on VLMBias, so we tried real photos.
5. *Real-photo object counts transfer.* +21 on real photos, not on VLMBias. VLMBias counts parts of one
   object, so we tried animal legs.
6. *Real animal-leg edits transfer.* v1 tied prompting and was worse on animals; diagnosed a bad data mix.
7. *Fixed leg data (v2).* Beats prompting on animals (90.5 vs 78.8); no gain on other topics.
8. *The model can't see the edited part.* Rejected: every leg is decodable from the image tokens. Where the
   count is lost is open.
9. *Training only the late layers (16-31) fixes the decision.* Rejected: worse than all-layer training on
   every measure.
10. *The model never forms the true count.* Rejected for animals: the image tokens hold it (94%) and it reaches the
    answer position. Revised 2026-11-24 (step 18, in-distribution probe): it is never erased either. A linear probe
    trained on VLMBias subjects and tested on held-out subjects reads 3 vs 5 legs at 99-100% (balanced) from layer
    10 to 26 and 94% at the final state, while the model answers 0%. The familiar count out-votes it at the digit
    readout; "the last layers overwrite it" was wrong.
11. *One steering direction fixes it.* No effect at <= 0.2x the state norm; a 0.1x-10x sweep (plus reversed) is
    queued after RL from the pointing prompt.
12. *Per-item diagnosis (built 2026-11-23):* per-item diagnosis (`tools/diagnose_items.py`) on ~30 animal + ~30 other-topic
    items the untrained model gets wrong and the leg-trained model gets right (same tokens): attention from the
    answer to image tokens vs the question's subject words on the 8 standard-attention layers (Qwen3.5 is
    single-stream; the other 24 layers are linear attention with no attention matrix), knockouts of those routes,
    direct logit attribution per layer (checked: sums match the logit gap) and its running total, and activation
    patching trained -> untrained per layer at answer / image / text positions. Plus: edited image vs its unedited
    original (72 of 91 VLMBias animal species have one; running preference for both and how different the answer
    states are, layer by layer), a subject-word swap ("this animal" -> "this object"), and an ablation test (zero
    the blocks pushing hardest toward the familiar count, chosen on half the items; check the other half and the
    originals). Output: reports/diagnose/<model>/index.html with captioned figures and per-item cards. Tests the
    hypothesis "early layers look at the image, the late layers that overwrite the count look at the subject words".
13. *Mixed point/number training distills pointing into direct answers (H3c).* Rejected: direct answers stay at
    number-training level (synthetic: animals 11% vs 13% for numbers; real objects 22% vs 15%); the synthetic mixed
    model with the pointing prompt reaches 34.9 (animals 54.4), still below the untrained pointing prompt (39.0).
14. *Conflict pairs matter (vs neutral images), synthetic, point lists.* No: neutral images do as well on VLMBias
    (32.1 vs 28.4; animals 49.5 vs 40.5; other 25.6 vs 23.9); originals 65.0 vs 72.4.
15. *Late layers read the subject words to recall the prior* (per-item diagnosis, 30 animal + 30 other items,
    untrained vs leg edits v2 point lists, forced direct answer). Rejected: subject-word attention peaks mid-depth
    (12-15% at layers 15-19) and is ~2% late, where the chat template dominates; image attention peaks at 34-38%
    (layers 19-23). Attention knockouts move the preference by <= ~1 logit (vs -5.8). The familiar count is written by
    the MLPs of layers 27-30 (attribution -2.7 / -2.0 / -1.2 for 28 / 29 / 30), identically for the edited image and
    its unedited original (-5.8 vs -6.6). Patching: the trained model's fix is in the text-position states from the
    middle layers (50% of the gap by layer 14, 90% by 19), not in the image tokens (~0). Word swap "this animal" ->
    "this object": +2.4 logits toward the true count, 0 flips. Ablating the top-10 familiar-count blocks flips 13% of
    held-out animal items (40% of other topics) with originals intact: the prior is spread across many late MLPs.
16. *One steering direction makes the model count* (round 2: 0.1x-10x the state norm + reversed, every text
    position). Rejected: <= 0.3x no effect; ~1x removes the familiar answer (animals: familiar 97 -> 2-61%) but the
    true count barely appears (<= 26%) and originals fall 91 -> 25-54%; >= 3x the model stops answering with a number.
    Steering the leg-trained model makes it worse in both directions.
17. *RL (GRPO) from the pointing prompt makes the model override the prior* (rewards: correct total 1.0, point F1
    0.2, list length = total 0.1; 200 steps x 8 prompts x 8 completions on animal-leg edits v2; a first try with
    equal count/point weights was stopped at step 30 because point F1 rose 3x faster than count accuracy).
    Rejected: it improves counting in general but not the bias. Paired against the untrained pointing prompt on
    the same items: VLMBias animals 78.7 -> 82.4 (p = 0.03), other topics 24.0 -> 23.9 (paired subset 29.4 -> 30.3,
    p = 0.6), counting originals 79.1 -> 83.4 (borderline). Held-out real-photo leg edits get MORE biased: removed
    legs (truth 3) 26 -> 15% (p = 0.009; "4" answers 57 -> 78%), added legs 26 -> 30% (n.s.), null edits 89 -> 95%.
    Gains are on ordinary counting: synthetic families canonical 71.5 -> 83.1 and edited 58.7 -> 69.8 (both
    p < 1e-4), real-photo objects 46.2 -> 48.5 (p = 0.001), point F1 on synthetic 47 -> 55. RL learned "more
    legs" from the add-heavy training data (two added-leg edits per removal), not "look before answering".
    Note: the latest runs (RL, mixed-format, neutral, real-count, real-mixed) were scored on a newer VLMBias
    export with different item ids; its 1,992 counting items and 458 originals are identical in question,
    answer and image size, so the comparisons hold (only some illusion yes/no prompts were reworded).
18. *Inference-time interventions on the untrained model* (`tools/interventions.py`, forced direct answers;
    untrained: animals 0%, other topics 10.3%, originals 90.9%; scored on VLMBias, originals and non-bias controls).
    - *Read the answer from a count probe trained off VLMBias* (leg edits, natural legs, synthetic families;
      class-balanced): fails the shortcut check. Layer 22 reads animals 83% (3 legs 100%, 5 legs 77%) but other
      topics 9% and the unedited originals only 32% (it reads "edited / unusual", not the count).
    - *Probe trained in distribution* (VLMBias split by subject: 267 subjects, 972 train / 874 test items; controls:
      majority label per topic, labels shuffled within topic; layer chosen by 2-fold CV on the training half):
      edited animals 3 vs 5 balanced 99-100% at layers 10-26 (controls 50%), unedited animals read 4 at 98-100%
      (layers 16-22), edited other topics 57% at layer 22-24 (majority 43%, shuffled 36%; the model's own direct
      answer 13%). CV picks layer 32: balanced 94% on animals, 50% on other topics. The true count is linearly
      present at the answer position for animals and partly for other topics; the readout ignores it. Whether it
      is stored as "4 legs, one missing" or as "3" doesn't matter: familiar count +/- the edit is the right answer,
      and how a person would get it. It needs VLMBias labels, so it is a diagnostic, not a fix. Off VLMBias (probe
      trained on legs + synthetic), the same final state gives animals 44% (3 legs 88%, 5 legs 29%), other topics
      14%, originals 42%: a fresh readout trained elsewhere doesn't transfer.
    - *Erase the familiar count (LEACE, rank 10 = 11 familiar classes, fit on 1,200 synthetic + leg counterfactuals
      at text positions)* at layer 12, 16, 20, 24 or all four: no effect. Animals stay at 0-0.8% (familiar answer
      97 -> 86% with all four), other topics 7.8-12.8%; originals 85-90%, color 87-94%. The decodability check was
      void (held-out split unshuffled, all familiar = 4; fixed for reruns). Linear erasure fit off VLMBias does
      not remove what drives the answer, or does not transfer to VLMBias text states.
    - *Scale the MLPs of layers 27-30* (where attribution says the familiar count is written) by 0.75 / 0.5 /
      0.25 / 0: no effect, even at 0 (animals 0-0.3%, familiar 97-99%; other topics 9.6-12.8%). Controls barely
      move (real-photo counting 42.5 -> 34 at 0, digit probability 0.92). Attribution is not necessity: other
      components produce the same answer when these are removed.
    Together: the true count is present; the familiar count is produced redundantly. No single layer, direction
    or block carries the prior, which fits fine-tuning working only on the trained category.
19. *A shared "override the prior" component in weight space, to write in directly* (`tools/weights/analyze_adapters.py`,
    15 trained adapters, CPU only, from the LoRA factors; `reports/weights/`). Rejected as a transplant target: weight
    similarity follows output format and data source, not whether an adapter fixed the bias. The two leg-edit v2 fixes
    (point lists, animals 90.5; numbers, 96.5) have cosine 0.10 between their updates, below the gray-image control vs
    synthetic numbers (0.17). Same data, different format: 0.49-0.77 within leg point-list adapters, 0.60 synthetic
    conflict vs neutral; across categories 0.10-0.36. Natural legs (animals 9%) vs leg edits v2 (90.5%): 0.53, so about
    half of v2's update is shared with a model that fails on VLMBias. Every adapter spreads its update over all 32
    layers (~3% each; numbers lean early, leg/real point lists lean to layers 16-30); ~10 of 16 directions hold 90% of
    a module's update. RL's update is tiny (norm 0.49 vs 4-8) and unrelated to all others (cosine <= 0.05). Seed-0
    confound negligible (gray-image control vs other data ~0.01). Caveat: similar functions can sit in different
    weights. Candidates written directly in weight space (`tools/weights/compose_adapter.py`, exact from the factors),
    queued as `composed <name>` (revised 2026-11-25 after the local search, §3.2n): leg edits v2 re-merged as is
    (checks the merge path against the trained result), then the local winners as full evals: leg + synthetic number
    adapters summed (x1; and legs without layers 24-31 + synthetic x1.25), and the same two sums built from the
    point-list adapters. Dropped: v2 minus natural legs, v2 x2, v2 on / without layers 14-19 (answered or made moot
    by the local rounds).
20. *Training on other parts transfers to a held-out part* (multi-part edits v3: wheels, wings, arms, ears, horns;
    point lists; plain prompt). Rejected for VLMBias, partial on photos. Animals held out: VLMBias animals 71.8 (no
    animals) / 69.4 (no legs) vs 78.8 for the untrained pointing prompt; other topics 22.8 / 25.4 (24.0); originals
    63.2 / 65.0 (79.1). With legs included: animals 92.3, other 26.0, originals 68.7. On held-out real-photo leg edits
    the no-animal arm lifts edited legs 26.1 -> 41.9 (familiar 58 -> 33) but null edits fall 88.7 -> 60.4: a shift away
    from the familiar answer, not better counting (mean of the two 57.4 -> 51.2). Own category (held-out non-leg part
    edits): edited 64-73%.
21. *RL on a category with balanced add/remove edits avoids the "more legs" shift and transfers* (GRPO from the
    pointing prompt on non-animal parts, animals held out). Rejected: VLMBias 36.2 (animals 78.0, other topics 20.5,
    originals 76.7) vs the untrained pointing prompt 39.0 (78.8 / 24.0 / 79.1). Held-out leg edits: edited 26.1 ->
    43.7 but null edits 88.7 -> 72.5 (mean 57.4 -> 58.1): again a shift, not a gain. RL on legs had gone the other
    way (edited 21.6, null 94.6): RL moves the decision threshold toward whatever its training answers favour.
22. *A fix written in weight space* (local search §3.2n, then full GPU evals of the winners; plain prompt). Partly:
    leg edits v2 + synthetic pairs, number adapters simply added: **VLMBias 44.3, balanced 63.9 (best of any model so
    far)**, animals 96.0, originals 83.4 (vs 86.5 legs alone, 92.0 synthetic alone), but other topics 24.8: no better
    than the synthetic adapter alone (23.6) or the untrained pointing prompt (24.0). Per topic the sum takes each
    adapter's strengths (animals from legs; game boards 44, logos 25 from synthetic) without the synergy the local
    proxy showed (other 31.7 on its test half): the proxy resized images to 448 px (the eval uses VLMBias's 384 / 768 /
    1152 px versions), scored a forced one-token answer and used ~120 items per score. Layers 0-23 + synthetic x1.25:
    43.4 / 63.7, animals 93.2, other 24.6, originals 84.0. The same sums of POINT-LIST adapters fail (VLMBias 39.9 /
    33.7, originals 68 / 55). The merge path checks out: leg edits v2 re-merged by our script 43.0 vs 43.9 trained
    (animals 90.3 vs 90.5).
23. *Literature review (2026-12-02, `reports/lit_review_2026-12-02.md`):* the "count is present but misaligned"
    finding is known (2607.09544); per-category transfer failure is the norm (VLM-Fix); nobody has fixed the drawn-
    graphics topics. Untried directions, ranked: image-swap preference training (A-DPO: same answer, edited vs
    original image; VLMBias 3 -> 44 on Qwen3-VL-8B, trained on a VLMBias split), defamiliarization (flip + "ITEM"
    alias), prior-subtraction decoding with a subject-named prior, localize-then-answer.
24. *Re-centered (2026-12-03) on the project question: is there a cheap trick (the VLM "let's think step by step") that
    grounds the answer in the image?* So far the pointing prompt is that trick for animals (+79 vs plain) and gives
    +5.5 on other topics; "think step by step" +2.3 on other topics, 0 on animals; thinking mode 0. Queued first, all on
    the untrained model, VLMBias main + originals (`prompt` jobs, ~10-45 min each): defamiliarization and its halves
    (upside down + ITEM; ITEM only; upside down only), "look again" as a second turn after the plain and the pointing
    answer (the "Are you sure?" trick), describe-then-count, VISER band scan (lines drawn), pointing + defamiliarized;
    then prior-subtraction decoding; then A-DPO (training) last. `tools/tricks_report.py` (run at the end of every queue)
    writes `reports/tricks/`: one table of every trick vs the plain and the pointing prompt, paired by item via
    legacy_ID (old and new exports pair exactly), 95% bootstrap intervals, McNemar p, originals as the guardrail,
    per-topic heatmap, forest plots vs both baselines.
    **Results (2026-12-06, `reports/tricks/`):** no new trick beats pointing. Animals / drawn graphics / originals (plain
    0 / 17.4 / 96.9; pointing 78.8 / 23.0 / 77.9): describe-then-count 0 / 21.3 / 89.0; look again 0 / 18.5 / 98.2;
    pointing then look again 2.7 / 21.3 / 92.6 (82% of correct pointed animal answers revert to the familiar count: the
    recount enumerates anatomical roles, "front left, front right, hind left, hind right"); ITEM 0 / 16.5 / 95.7; upside
    down 1.8 / 11.8 / 96.9; both 2.4 / 11.8 / 96.9; pointing + both 74.4 / 17.3 / 73.0; band scan 1.1 / 12.9 / 44.2.
    Prior subtraction (forced direct answers; direct 0 / 14.3 / 96.1): no-image 0.2 / 17.8 / 96.1, blur 0.4 / 15.5 / 94.8,
    named subject 1.6 / 16.6 / 94.2. Talk deck: `~/Documents/research/counterpoint_talk_2026-12-07.pptx`.
    **A-DPO (2026-12-07):** on our edit pairs (no VLMBias): edited 31.6, animals 58.4 (held-out species 58.3), other
    topics 21.4 (+4.0 vs plain [+1.6, +6.4]; chess, flags, boards, grids +2.7 [-0.5, +5.8]), originals 92.0. On half the
    VLMBias animal / logo subjects: held-out species 94.2, held-out logos 34.7 (trained logos 100), unseen topics
    18.3 vs 23.4 untrained (-5.1 [-8.2, -2.1]), originals 78.5. Transfers within a topic, not across. Untrained on the
    held-out non-leg part edits: plain 9.4 edited / 85.0 null, pointing 19.2 / 93.3.
    **Controls (2026-12-07):** synthetic neutral images (no familiar count) with numbers: edited 16.9 (animals 6.4,
    graphics 20.8); mixed point/number: 16.1 (2.9 / 21.1); item lists: 23.7 (17.9 / 25.9; originals 88.3); dice
    only, numbers: 13.2 (2.7 / 17.2; originals 93.9); flat rendered (L0) conflict pairs, numbers: 13.7 (2.6 / 17.8; 92.6).
    Same range as every other training run.
25. *Implemented from the review (2026-12-02):*
    - Image-swap preference training (`tools/adpo_train.py`, queue `adpo ours` / `adpo vlmbias`): LoRA r16, DPO with the
      answer fixed and the image swapped (edited vs canonical, both directions so originals keep their count), mDPO
      anchor, reference = LoRA off, beta 0.1, lr 1e-5, 2 epochs, plain `{N}` answers. `ours`: our leg / synthetic /
      part edit pairs (VLMBias fully held out). `vlmbias`: 648 VLMBias edited-original pairs from 55 animal / logo
      subjects (the train half by subject hash); flags, chess, boards, grids and the other half of the subjects unseen.
    - Defamiliarization (`--prompt-style defam` / `point-defam`): image flipped upside down, the object noun replaced
      by "ITEM"; full eval suite on the untrained model (point F1 is not meaningful under the flip).
    - Prior-subtraction decoding (`tools/prior_contrast.py`, queue `contrast base`): forced direct answers at native
      resolution; real-image digit logits minus a prior-only input (no image / 32 px blur / a text description naming
      the subject, built so it cannot leak the count), strength chosen on held-out non-VLMBias edit pairs.
26. *Queued next (2026-12-02):* the untrained model (plain and pointing prompts) on the held-out non-leg part edits
    (added to `real-sweep`), then the low-priority tail that the full disk stopped (neutral-mixed merge failed,
    neutral-count crashed at its first checkpoint; the remaining controls and seeds). Disk: `tools/free_disk.sh`
    (dry run by default) removes merged composed models, optimizer state of finished runs and uv's cache; composed
    jobs now delete their merged model after a successful eval.


Baseline for every comparison: the untrained model with the pointing prompt. "Other topics" = VLMBias
without the animal topic (the leg data trains on animals, so this is the transfer measure).

**Strategies** (how we ask or train; data held fixed)
- *Prompting, untrained model:* plain 12.7 (animals 0, other 17.4, originals 96.9); step by step 14.3;
  de-bias text 19.5 (animals 1.3, other 26.3, originals 87.1); thinking mode 12.8; pointing 39.0 (animals
  78.8, other 24.0, originals 79.1); pointing + de-bias 40.2 (other 27.2, originals 81.6, balanced 60.9).
  Only pointing unlocks counting.
- *Output format, same data:* number targets keep originals higher (86-92 vs 72-79) and learn the trained
  category as well (animals: synthetic 13 vs 40, legs v1 68 vs 63, legs v2 96.5 vs 90.5); point-list targets
  add +10-14 on other topics with leg data (29.5 vs 15.8, 26.3 vs 16.4), never beyond the de-bias prompt (26.3).
- *RL (GRPO) vs supervised training, same leg edits v2, pointing prompt:* RL from the untrained model: animals
  82.4 (vs 78.7 untrained, p = 0.03; SFT 90.5), other topics 23.9 (24.0; SFT 26.3), originals 83.4 (79.1; SFT
  78.5); held-out removed-leg photos worse (26 -> 15%). Better ordinary counting (synthetic +11, real photos +2),
  no bias override.
- *RL on non-animal parts (animals held out), pointing prompt:* VLMBias 36.2 (animals 78.0, other 20.5, originals 76.7):
  below the untrained pointing prompt everywhere; it shifts held-out leg edits away from the familiar answer (edited
  26 -> 44, null 89 -> 73) without a net gain.
- *Weight-space arithmetic (trained adapters added, no new training):* leg edits v2 + synthetic, numbers: VLMBias
  44.3, balanced 63.9 (best so far), animals 96.0, originals 83.4, other topics 24.8 (= synthetic alone, = the
  untrained pointing prompt). Point-list adapters added: worse than either alone.
- *Which layers are trained, same data (leg edits v2, point lists):* all layers vs layers 16-31 only: own
  five-leg edits 59 vs 30, animals 90.5 vs 82.6, other topics 26.3 vs 20.7 (below the pointing prompt),
  originals 78.5 vs 62.0 (late-only vs all: animals 27 fixed / 70 broken, other 125 / 205, both p < 1e-4).

**Datasets** (trained with point lists unless noted)
- *Synthetic conflict pairs:* held-out synthetic families 89% (prompt 61), VLMBias 28.4 (animals 40.5, other
  23.9), originals 72.4. The gray-image control gains nothing in accuracy.
- *Real-photo objects (LVIS):* held-out real photos 68.5 (prompt 47.1), VLMBias 30.4, originals 71.8.
- *Natural animal legs:* animals 9.0 (learns "visible legs", undercounts), other 26.1.
- *Animal-leg edits v1:* animals 63.2 (worse than the prompt), other 29.5; own five-leg edits 37%.
- *Animal-leg edits v2* (two add pairs per removal, foot points, color mixed in): animals 90.5, other 26.3
  (n.s. vs the prompt), originals 78.5; own five-leg edits 59%.

**Diagnosis:**
- Legs are linearly decodable from image tokens (AUC 0.96 at the vision output, 0.93 at the last layer), pasted
  legs included (0.86 vs real 0.92).
- Count probes (trained on leg edits incl. 3- and 5-legged animals + synthetic pairs, never VLMBias; read on 300
  VLMBias animal items): a 12-head attention pool over the image tokens reads the TRUE count on 94% at the vision
  output (familiar 3%), 73-83% at later layers. A linear probe at the answer position reads the true count in the
  middle layers (85% at layer 16) and the familiar count at the end (layer 32: true 20%, familiar 76%); the model
  answers 0% correctly. The leg-trained model keeps the true count longer (94-96% at layers 20-28) before it also
  drops. Caveats: held-out probe accuracy 0.52-0.71; held-out five-leg edits n = 20 (image probe reads 5 on ~55%);
  no clear count signal for other topics (animals-only finding). Tension: LoRA on layers 16-31 alone did worse.
  Revised 2026-11-24: the "familiar at the end" reading came from a probe trained off VLMBias, which also failed
  the originals check. Trained on VLMBias subjects (held-out subjects tested) the answer-position probe reads 3 vs
  5 legs at 99-100% from layer 10 and still 94% at the final state; other topics 50-57% (majority 43%).
- Interventions (untrained, direct answers): LEACE erasure of the familiar count at layers 12-24, and zeroing the
  MLPs of layers 27-30, leave animals at 0-1% and other topics at 8-13%. The prior is produced redundantly.
- Steering, round 1: a true-vs-familiar direction (226 vs 452 answers on synthetic + leg counterfactuals) added
  at layer 12/16/20/24 at 0.05-0.2x the state norm, answer position only: no effect (animals 0%, other 10-12%,
  originals 90-93%). Round 2 queued: 0.1x to 10x the state norm plus -1x (reversed, sanity check), at every
  text position after the image, recording the probability left on digit tokens as a validity check
  (reports/steer/<model>/text-a-10_1_3_10_30_100/).

- *Multi-part edits v3 (wheels, wings, arms, ears, horns), point lists:* animals held out 71.8 / legs held out 69.4
  on VLMBias animals (prompt 78.8), other topics 22.8 / 25.4, originals 63-65; with legs included animals 92.3, other
  26.0, originals 68.7. No transfer to the held-out part beyond the prompt.

**Combined (best of each):** pointing + de-bias prompt (balanced 60.9), leg edits v2 with point lists (best
overall 43.9, balanced 61.2), leg edits v2 with numbers (best balanced 62.4, animals 96.5, originals 86.5,
other 16.4), leg edits v1 with point lists + de-bias prompt at test (40.5, other 28.8, originals 79.8,
balanced 60.1). None lifts the other topics beyond ~27-29, which the de-bias text alone reaches.


### 3.1 Baseline: Qwen3.5-4B on the core suite (2026-11-04, greedy, thinking off)

| Set | n | Canonical acc | Counterfactual acc | Bias rate |
|---|---|---|---|---|
| **VLMBias counting (primary)** | 1,992 cf / 163 canonical | **96.9** (`original` split, counting questions) | **12.7** | **73.4** |
| T0 count: snowflake | 500 + 500 | 100.0 | 20.4 | 79.4 |
| T0 count: traffic light | 500 + 500 | 99.6 | 74.2 | 5.4 |
| T0 count: pooled | 1,000 + 1,000 | 99.8 | 47.3 | 42.4 |
| T2 color (real photos) | 291 + 291 | 95.5 | 95.2 | 1.0 |
| Synthetic val, conflict pairs | 512 + 512 | 84.6 | 38.3 | 37.7 |
| Synthetic val, shared block (12–51 shapes) | 1,024 neutral | 8.9 (all items) | | |

Balanced accuracy on VLMBias (mean of counterfactual and canonical accuracy) is 54.8.

*Corrected 11-05:* the canonical number was first reported as 85.9% because the `original` split also
contains identification questions ("which flag is this?"). Counting questions only, it is 96.9%.

| VLMBias topic | acc % | bias % |
|---|---|---|
| Animals (generative edit, "L3-like") | 0.0 | 99.3 |
| Logos (generative edit, "L3-like") | 2.4 | 94.0 |
| Flags | 18.3 | 68.3 |
| Chess pieces | 20.8 | 53.5 |
| Game boards | 32.7 | 39.9 |
| Patterned grids | 24.7 | 43.8 |

| Synthetic val family | canonical | counterfactual | bias |
|---|---|---|---|
| clock | 100.0 | 0.0 | 100.0 |
| stop sign | 100.0 | 5.3 | 87.7 |
| star | 100.0 | 43.9 | 26.3 |
| piano | 78.9 | 50.9 | 35.1 |
| calendar | 59.6 | 15.8 | 29.8 |
| playing card | 42.1 | 22.8 | 21.1 |
| domino | 87.7 | 56.1 | 10.5 |
| rubik | 92.9 | 76.8 | 19.6 |
| die | 100.0 | 73.7 | 8.8 |

**What it means.**
- **Gate 0 passes clearly.** Counterfactual accuracy is 12.7% (≤ 30%) and canonical accuracy 96.9%: an
  84-point gap. The failure is prior override, not perception, and there is plenty of headroom.
- **The bias is strongest on generative-edit images.** Animals and logos sit at 0–2% accuracy; the
  programmatic categories at 18–33%.
- **Gate 5 (conflict dose):**
  - *T0 count:* 42% pooled, so it counts as a conflict test. Within it, snowflakes are strong conflict
    (79%) but traffic lights are not (5%, below the 30% bar), so report traffic lights as a skill test.
  - *T2 color:* 1% bias. **Qwen3.5-4B shows essentially no color prior override on real-photo recolors**,
    so T2 color measures color naming, not prior override, and color arms cannot show a bias reduction for
    this model. This is a result in itself, consistent with the L0 emoji finding.
- **The rendered conflict families split three ways.**
  - *Strong-prior families* behave like VLMBias: clock and stop sign at 88–100% bias, star and piano
    moderate.
  - *Variable-prior families* show little bias (die, domino, rubik).
  - *Cards and calendars* improved after the size fix (canonical 0% → 42%, 38% → 60%) but are still
    partly skill-limited, so report them as such.
- **Gate 2 needs reading per pool.** The base model is at 61% on conflict validation and 9% on the shared
  block. The block's accuracy collapses above about 20 shapes (23% for 12–21, 3% for 32–51), so ≥ 95% on
  the shared block is unrealistic after 2 epochs. Judge Gate 2 on the conflict pool and report the shared
  block separately.
- **Small caveat:** the VLMBias main numbers re-scored the Oct 5 predictions (no token cap) instead of
  regenerating at 4,096. For exact comparability with the arms, rerun once:
  `uv run run_vlms_are_biased.py --max-new-tokens 4096 --rerun` (about 6 min).

The October numbers (1,024-token cap, before the parser fix) were 10.8% / 72.7% on counting items.

### 3.2 Stage 2 (2026-11-05): pointing-prompt baseline and the C-count pilot

| Model | VLMBias cnt acc | bias | Canonical (orig) | Balanced | T0 can | T0 cf | T0 bias | Val conflict | Val shared |
|---|---|---|---|---|---|---|---|---|---|
| Base | 12.7 | 73.4 | 96.9 | 54.8 | 99.8 | 47.3 | 42.4 | 61.4 | 8.9 |
| Base + pointing prompt, **point-list length** | 37.2 | 27.1 | 81.0 | **59.1** | 77.8 | 63.3 | 10.8 | 49.3* | 21.7 |
| **C-count pilot** (seed 0) | **20.6** | **56.6** | 92.0 | 56.3 | 99.1 | **75.7** | **12.6** | 93.1 | 31.2 |

\*Val conflict for pointing is the mean of canonical 59.8 and counterfactual 44.7.

**Pointing prompt (Gate 1).**
- **Readout:** the model points 99% of the time but usually never states a total (72–96% of replies), so
  the point-list length is the answer. The stated-total column in `RESULTS.md` (6.9%) only counts the
  replies where it did.
- **Large effect on prior override:** list-length accuracy is 37.2% vs 12.7% plain (+24.5, above Gate 1's
  +20 bar), and the bias rate falls from 73.4% to 27.1%.
- **By topic:** animals go from 0.0% to 73.4%; flags from 18.3% to 58.8%. Dense layouts don't benefit:
  chess 13.9%, game boards 15.5%, grids 14.3%, logos 20.8%.
- **Cost on unedited images:** 96.9% → 81.0% canonical (T0 canonical 99.8% → 77.8%).
- **Net:** balanced accuracy 59.1, **higher than the trained pilot (56.3)**. T0 point F1 is 47.4%.
- **Consequence (design doc Gate 1):** the trained point arms must be compared against the
  prompted-pointing base, not the plain base. It also makes the distillation question (§5.0) concrete:
  can a plain answer match the pointed one?

**C-count pilot.**
- **Training:** loss 2.00 → 0.04. Eval loss was 0.20 after epoch 1 and 0.16 after epoch 2, still falling.
- **VLMBias:** +7.9 points accuracy (12.7 → 20.6) and −16.8 bias (73.4 → 56.6). Paired over the 1,992
  items it fixed 290 and broke 132, net +158 (sign test, p ≪ 0.001).
  - *Gains:* animals 0.0 → 12.6, logos 2.4 → 23.4, flags 18.3 → 34.2, game boards 32.7 → 45.2.
  - *Losses:* chess 20.8 → 6.9, grids 24.7 → 19.6.
- **Guardrail:** canonical 96.9 → 92.0 (−4.9, just inside the 5-point validity rule), so balanced
  accuracy rises only +1.5 (54.8 → 56.3). Part of the gain could be a learned push away from the familiar
  answer. **C-blind (Gate 3) decides this and is the next priority.**
- **Held-out rendered families (T0) transfer well:**
  - Snowflake counterfactual 20.4 → 53.8 (bias 79.4 → 25.0).
  - Traffic light counterfactual 74.2 → 97.6.
  - Canonicals unchanged (99).
- **Gate 2: 93.1%, so a formal FAIL (−1.9).** It isn't a training failure. Every family is ≥ 84% except
  clock counterfactuals (24.6%), and those errors are now ±1 off (15→14, 13→12, 11→12), not the familiar
  12. The clock's evenly spaced hour marks (9–15) have become a counting-precision problem. A third
  epoch would probably pass, but then the protocol differs between arms. Recommendation: keep 2 epochs
  and report clock as the outlier.

**C-blind (Gate 3): is the pilot's gain a text shortcut?** C-blind trains on the same conflict
questions and answers as C-count, but every conflict image is replaced by a gray frame (the shared block
keeps its real images). Same 512 steps.

| Model | VLMBias acc | bias | Canonical | Balanced | T0 cf acc (bias) | Val conflict | Val shared |
|---|---|---|---|---|---|---|---|
| Base | 12.7 | 73.4 | 96.9 | 54.8 | 47.3 (42.4) | 61.4 | 8.9 |
| C-count | **20.6** | 56.6 | 92.0 | **56.3** | **75.7 (12.6)** | 93.1 | 31.2 |
| C-blind | 9.8 | 62.2 | 86.5 | 48.1 | 45.6 (45.4) | 56.5 | 30.4 |

- **Accuracy gains are not a shortcut.** C-blind recovers none of C-count's accuracy gain (−2.9 vs +7.9).
  Item by item, C-blind fixed 129 and broke 186 (net −57), against C-count's net +158. On held-out T0,
  C-blind is unchanged (45.6), while C-count goes from 47.3 to 75.7. The pilot's gains come from the
  images.
- **The bias-rate drop *is* partly a shortcut.** C-blind cuts bias by 11.2 points, two thirds of
  C-count's 16.8, which is past Gate 3's "half or more" bar for that metric. It does this by answering
  the familiar count **+2** (294 items) or +1 (125). That's a learned "edited images want a slightly
  different answer" rule, and it costs canonical accuracy (−10.4 points: unedited 4-legged animals get "5",
  two-star flags get "4"). C-count shows a weaker version of the same drift: 135 of its wrong answers are
  familiar +2, against 42 for the base.
- **Consequence:** report conflict arms on **accuracy and balanced accuracy**, not bias rate, as the
  design doc's Gate 3 rule says. On balanced accuracy, C-count beats C-blind by 8.2 points (56.3 vs 48.1).
- **By topic:** C-blind gains only on logos (2.4 → 11.8; C-count gets 23.4) and loses on chess
  (20.8 → 0.0) and flags. Its shared-block gain (30.4) matches C-count's (31.2), as expected, since both
  saw the same real shared-block images.

**Measurement fixes made while reading these results** (applied to all models by `tools/rescore_results.py`):
- JSON point objects are no longer taken as answers.
- "Counting" means numeric-answer questions only.

### 3.2c Queue run 1 (2026-11-09): point-then-total prompt, forced direct answers, real-photo counting

Base model, counting items, rescored with the parser fix for bare `Total: N` lines:

| prompt | VLMBias acc / bias | Orig (canonical) | Balanced | T0 can / cf / bias | Val conflict / shared | Real count (list acc, point F1) |
|---|---|---|---|---|---|---|
| default | 12.7 / 73.4 | 96.9 | 54.8 | 99.8 / 47.3 / 42.4 | 61.4 / 8.9 | (real-sweep pending) |
| direct (number only) | 9.0 / 73.1 | 95.1 | 52.1 | 99.4 / 52.4 / 35.9 | 64.6 / 5.7 | 37.2 |
| point-then-total | **39.0 / 26.1** | 79.1 | 59.1 | 71.5 / 61.1 / 5.3 | 46.1 / 19.6 | 47.1 (47.1, F1 77.1) |

- **Pointing with a stated total roughly triples VLMBias accuracy** (660 items gained, 150 lost vs default)
  and cuts bias 73 to 26, at a canonical cost (96.9 to 79.1, mostly logos/flags, typically off by 1–2).
- **Mechanism: the list and the total mostly agree (85%).** When they disagree (12% of VLMBias counting
  items), the stated total is closer to the familiar answer than the list is in 177 cases vs 58 the other
  way: a late pull toward the prior. It nets out in accuracy (18 list-right/total-wrong vs 18 the reverse)
  and is concentrated in dense layouts (chess/xiangqi pieces, tallies, dice, board grids). On T0 and
  real photos the two almost never disagree (<1%). So most of the remaining bias is already in the list
  (list bias 23%): the prior acts mainly while enumerating, not as an override of a correct list.
- **Forced direct answers are slightly worse than the default prompt** (9.0 vs 12.7, same bias): the
  short reasoning the model writes by default helps a little; prior override is not about verbosity.
- **Real-photo counting (1,754 held-out crops, 3–15 instances):** 47% exact with pointing (point F1 0.77)
  vs 37% with direct answers; pointing wins in every count bin (net +174 items). But direct accuracy is
  only 41% on crops with 3–4 instances, and 89% of direct errors are undercounts: many LVIS "instances"
  are probably too small or occluded to count. Treat tests/R/count as unaudited until Gate 4; 78% of
  items have 3–4 instances (count distribution is skewed low).

### 3.2d C-point s0 (2026-11-09): point-then-count training on conflict pairs (H3b)

Plain prompts (the arm answers with a point list + `Total: {N}` by default):

| model | VLMBias acc / bias | Orig | Balanced | T0 can / cf / bias | T0 point F1 | T2 cf | Val conflict / shared | Real count (F1) |
|---|---|---|---|---|---|---|---|---|
| base, default prompt | 12.7 / 73.4 | 96.9 | 54.8 | 99.8 / 47.3 / 42.4 | – | 95.2 | 61.4 / 8.9 | – |
| base, point-then-total prompt | **39.0** / 26.1 | 79.1 | **59.1** | 71.5 / 61.1 / 5.3 | 47.1 | 95.2 | 46.1 / 19.6 | **47.1** (77.1) |
| C-count s0 | 20.6 / 56.6 | **92.0** | 56.3 | 99.1 / 75.7 / 12.6 | – | 95.2 | 93.1 / 31.2 | – |
| C-point s0 | 28.4 / 26.1 | 72.4 | 50.4 | 95.2 / **88.7 / 1.2** | **90.0** | 82.1 | 93.4 / **73.2** | 44.4 (77.4) |

- **Synthetic: large gains.** Held-out families (T0) counterfactual accuracy 88.7 with 1% bias, point F1
  47 to 90; the hard 12–51 shared block goes from 9–31 to 73.
- **VLMBias: better than C-count, worse than just prompting the base model to point** (28.4 vs 39.0), and
  canonical accuracy falls to 72.4 (fails the 5-point guardrail). Most of the loss is Animal Add Legs
  (546 items): 78.8 with the base pointing prompt, 40.5 for C-point (40% of animal answers are the familiar
  count). Some point lists are regular lattices (e.g. 3x2 grids for a horse's legs): the arm learned the
  synthetic layouts' geometry along with pointing. It gains on board grids (sudoku 25 to 79, chess grid
  2 to 58) and chess/xiangqi pieces.
- **Format collapse:** the arm points on every question, including color questions ("Total: {1}" for
  "What color is the egg?", T2 95 to 82) and when told to answer with a number only (the +direct run
  still points 100% of the time). So C-point cannot test H3c; the mixed-format arms (half plain-number
  targets) are the distillation test.
- **Real photos:** unchanged (44.4 vs 47.1 base pointing; point F1 equal), so real-photo grounding
  neither improved nor broke.
- Reading for H3b: point-then-count training fixes counting within the synthetic distribution almost
  completely but does not transfer to VLMBias beyond what the pointing prompt already gives. Next checks:
  N-point (does conflict data matter), mixed arms (format collapse, H3c), real-point (does real-photo
  pointing transfer), and an earlier checkpoint (epoch 1) to test overfitting to the synthetic layouts.
- **Decision (2026-11-09): real-photo pointing next, and overfitting made measurable.** Real arms
  (real-point, real-mixed, real-count) now train on real photos only (no synthetic shared block). Every
  E1 arm's validation set is 300 held-out real photos (real/val, excluded from real/count training,
  disjoint from tests/R/count); its loss is logged every 50 steps. Checkpoints are all kept, and
  `tools/ckpt_sweep.sh` scores real/val and T0 accuracy at 25/50/75/100% of training (the queue runs it
  after each new arm). C-point's intermediate checkpoints were already deleted (old limit of 2), so its
  overfitting curve needs a retrain (seed 1 is queued).

### 3.2e real-point s0 (2026-11-09): point-then-count on real photos only

| model | VLMBias acc / bias | Orig | Balanced | T0 can / cf | Color cf | Real count (point F1) |
|---|---|---|---|---|---|---|
| base, point-then-total prompt | **39.0** / 26.1 | **79.1** | **59.1** | 71.5 / 61.1 | 95.2 | 47.1 (0.77) |
| C-point s0 (synthetic) | 28.4 / 26.1 | 72.4 | 50.4 | 95.2 / 88.7 | 82.1 | 44.4 (0.77) |
| real-point s0 (real photos, 442 steps) | 30.4 / 28.9 | 71.8 | 51.1 | 88.7 / 62.2 | 91.8 | **68.5 (0.85)** |

- **In-domain gain:** held-out real-photo counting 47 → 68.5, point F1 0.77 → 0.85; color mostly intact.
- **No VLMBias transfer:** 30.4, like C-point and below the prompted base. Animals 51 (prompted base 79);
  39% of animal answers are still the familiar 4. Canonical 71.8 fails the guardrail.
- **Sweep (partial):** at step 100 of 442, real/val accuracy is already 69% (final test 68.5): real-photo
  gains come early. Remaining checkpoints running.
- **Interpretation:** both training sources teach counting of separate objects (rendered shapes' parts are
  synthetic; LVIS crops are whole objects). VLMBias asks for parts of one familiar object (legs, stars,
  stripes) on realistic images. Candidate next data: part counting on real objects.

### 3.2f Real-photo part counting (2026-11-10): Pascal-Part legs — built, not yet trained

**Why:** synthetic training counts parts of rendered shapes; the LVIS pool counts separate whole objects.
VLMBias counts parts of one familiar object (legs) in realistic images. Neither source covered that.

**Visible vs canonical counts in natural photos** (Pascal-Part, objects with part annotations;
`reports/pascal_part_stats.md`):

| class | part | canonical | objects | = canonical | below | mean visible |
|---|---|---|---|---|---|---|
| horse | leg | 4 | 621 | 50.7% | 49.3% | 2.79 |
| bird | leg | 2 | 934 | 43.8% | 56.2% | 1.03 |
| cow | leg | 4 | 415 | 33.0% | 67.0% | 2.27 |
| dog | leg | 4 | 1,403 | 24.7% | 75.3% | 2.27 |
| cat | leg | 4 | 1,128 | 15.3% | 84.7% | 1.88 |
| sheep | leg | 4 | 661 | 10.0% | 90.0% | 0.71 |
| bicycle / motorbike | wheel | 2 | 613 / 595 | 79.6% / 69.7% | | 1.77 / 1.67 |
| car | wheel | 4 | 1,745 | 2.8% | 97.2% | 1.36 |
| person | leg / arm | 2 | 7,839 | 46.0% / 56.8% | | 1.06 / 1.44 |

Above-canonical counts essentially never occur (1 car of 1,745). So for VISIBLE legs, "4" is usually wrong
in natural photos: the natural version of the prior conflict.

**Pools** (`datagen/parts.py`, `python -m datagen build parts`; 20% of images held out by id hash):
- `parts/count`, `tests/P/count`: unedited crops of one animal, "How many legs of the dog can you see?",
  a point + mask per visible leg (legs >= 150 px; animal >= 12% of the crop; no second animal of the same
  class in the crop). About 1,450 animals in total (estimated from 19% of the images).
- `parts/conflict`, `tests/P/conflict`: fully visible animals, two pairs each. The counterfactual has a leg
  added (copy of the animal's own leg, feathered, attached to the body) or removed (OpenCV Telea inpainting
  of the dilated leg mask). The canonical partner gets the same kind of edit on a leg-shaped background
  region (null edit), so "edited" never predicts "count changed". About 950 pairs.
- Counts are exact by construction. Local checks pass: records schema, points inside masks, re-render from
  metadata (deterministic), no train/test image overlap.
- Known weakness: Telea inpainting can leave a visible smudge where a leg was removed (the null edits leave
  the same kind of smudge, so it does not predict the count). LaMa would look better.

**Deviation from the spec:** the leakage rules keep "leg"/"animal"/"dog"/"cat"/"bird"/"horse" out of
training questions. The part pools are exempt (`checks.CATEGORY_EXEMPT`), and RESULTS.md now reports
VLMBias animals and VLMBias excluding animals separately, so in-category gains are not read as transfer.

**Arms** (real photos only, no synthetic block): `part-conflict-point`, `part-neutral-point`,
`part-conflict-count`. Queued right after the real-point sweep; `real-sweep` now also evaluates the base
(plain and point-then-total) and every arm on `tests/P/count` and `tests/P/conflict`.

### 3.2g First part-counting arm and the real-point sweep (2026-11-10)

**part-conflict-point s0** (real leg edit pairs, ~1,800 images, 112 steps; plain prompts):

| model | VLMBias | excl. animals | animals | canonical |
|---|---|---|---|---|
| base, default | 12.7 | 17.4 | 0.0 | 96.9 |
| base, point-then-total prompt | **39.0** | 24.0 | **78.8** | 79.1 |
| C-point s0 | 28.4 | 23.9 | 40.5 | 72.4 |
| real-point s0 | 30.4 | 22.5 | 51.1 | 71.8 |
| part-conflict-point s0 | 38.8 | **29.5** | 63.2 | 78.5 |

- Ties prompting overall (no pointing instruction at eval time), but see the corrected reading in §3.2h:
  worse than prompting on animals, better outside them; net zero.
- **Transfer outside animals** (the arm trains on animal legs, so this is the clean number): vs the prompted
  base on 1,446 non-animal items it fixes 233 and breaks 153 (sign test p = 5e-5). Gains on logos, grids,
  flags.
- Animals: 63 vs 79 for the prompted base (fixes 70, breaks 155). Unexplained so far.
- Canonical 78.5: best of the point-trained arms; the guardrail still fails (base 96.9).
- One seed. Held-out leg tests (tests/P) still running at download time.

**Queued next (2026-11-10):**
- *Prompt study* (VLMBias main + original, base model; `prompt` jobs): `cot` (think step by step),
  `debias` ("count each and every one of the {part}… the image may have been edited… ignore what you
  expect"), `cot-debias` (step-by-step enumeration of each {part} + edit check + "intentionally ignore my
  bias"), `point-debias` (point-then-total + de-bias), and thinking mode. {part} is parsed from the question
  (`answer_parsing.counted_part`: legs, stars, stripes, chess pieces, …). Also part-conflict-point + debias.
- *RL* (`tools/train_rl.sh`, GRPO in ms-swift, LoRA on top of merged part-conflict-point): prompts = the part
  pools' train_rl rows; rewards (`tools/rl_rewards.py`) = correct total (1.0) + point F1 against the
  ground-truth leg points within max(25, 0.6 x unit size) on the 0-1000 grid (0.2) + list length equals
  the stated total (0.1); the count is the objective, the other two are small shaping terms. Never rewards distance from the familiar answer. 200 steps x 8 prompts x 8
  completions, lr 1e-5, KL beta 0.04, colocated vLLM rollouts from a separate env (.venv-swift-rl; the SFT env is untouched), falling back to HF generate (~40 s/step for 64 completions) if vLLM is unusable or dies.
  Untested on the GPU: the first run is also the smoke test.

**real-point overfitting sweep:** real/val accuracy 69.0 / 68.0 / 71.0 / 70.3 at steps 100 / 200 / 350 / 442
(point F1 0.85 → 0.87); T0 counterfactual 59 / 65 / 63 / 62. Flat after ~25% of training: no overfitting
on held-out real photos, and no gain from training longer.

### 3.2h All three part arms (2026-11-10, seed 0)

**Reading (corrected 2026-11-10):** against the right baseline, the base model prompted to point, no part arm
is better. The best (part-conflict-point) ties overall (38.8 vs 39.0, net -5 items): it is WORSE on animals,
the category it trained on (63.2 vs 78.8, net -85 items), and better outside animals (29.5 vs 24.0, net +80,
p = 5e-5). Training moves errors around rather than removing them, and the in-category loss is a warning
sign about the training data (our local leg edits / "visible legs" phrasing vs VLMBias's generated animals).
Comparisons to the unprompted base below ("fixes animals", "+12 pts") overstate the effect.

**Why animals got worse (diagnosis):** 153 of the 155 animal items the arm broke (vs the prompted base) are
5-legged animals answered "4". The prompted base points along the feet (mean point y 804 on the 0-1000 grid);
the trained arm points mid-leg (mean y 628). Our training targets are each leg mask's deepest point, on
average 43% of the way down the leg, where legs overlap in side views; the model learned to point there and
then merges legs. Candidate fix: anchor each leg point at the foot (the deepest point within the lowest
quarter of the leg mask). A second possible factor: half the animal answers in the pairs are the canonical 4.

| model | VLMBias | animals | excl. animals | canonical | balanced | T0 cf | color cf | held-out visible legs | held-out leg edits cf |
|---|---|---|---|---|---|---|---|---|---|
| base | 12.7 | 0.0 | 17.4 | **96.9** | 54.8 | 47.3 | **95.2** | (pending) | (pending) |
| base + point-then-total | **39.0** | **78.8** | 24.0 | 79.1 | 59.1 | 61.1 | 95.2 | (pending) | (pending) |
| part-conflict-count (edits, number) | 30.1 | 67.8 | 15.8 | 92.0 | **61.0** | – | – | – | – |
| part-neutral-point (natural, points) | 21.4 | 9.0 | 26.1 | 80.4 | 50.9 | 74.3 | 59.8 | **66.0** | 32.4 |
| part-conflict-point (edits, points) | 38.8 | 63.2 | **29.5** | 78.5 | 58.6 | **78.7** | 37.5 | 52.0 | **56.3** |

- **Edit pairs carry the in-category fix:** part-conflict-count takes animals from 0 to 67.8 (vs base: 370
  fixed, 0 broken) while keeping canonical at 92.0, inside the guardrail: the best balanced accuracy of
  any model. Outside animals it does not transfer (15.8 vs base 17.4, p = 0.16; vs C-count 80 fixed,
  192 broken).
- **The point format carries the transfer:** with the same pairs, point targets give 29.5 outside animals
  (part-conflict-point; vs prompted base p = 5e-5).
- **Natural visible-leg counts hurt VLMBias animals** (9.0): the model learns "count the visible legs" and
  undercounts the edited animals. Outside animals 26.1 (n.s. vs the prompted base, p = 0.11).
- **Format collapse:** every point-trained part arm answers every question with a point list, including
  color questions ("Total: {total: 1, colored: 1}"); T2 color falls to 37.5 / 59.8. They only ever saw
  counting questions. Fix queued: `part-conflict-point-mixq` = the leg pairs + real-photo color
  questions with "{color}" targets (0.5 x as many).
- **Overfitting sweep (part-conflict-point):** real/val 52.3 / 51.3 / 52.3 at steps 50 / 100 / 112; T0 cf
  79.1 / 78.8 / 78.7. Flat: nothing gained or lost after the first half-epoch.
- Held-out leg tests for the base model come with the next real-sweep.

### 3.2i Diagnosis and the revised plan (2026-11-10)

**Goal restated:** find the training setup that makes the model count, not realistic VLMBias-style
counterfactuals. Before more data, establish where the count is lost.

**Parsing audit:** clean. Unparsed and truncated answers are under 1% on every set; stored scores equal a
fresh re-score everywhere; list length vs stated total differ on 9% of VLMBias items, and scoring by list
length (41.2) would not change the conclusion.

**The part arm fails its own held-out edits** (tests/P/conflict, same pipeline as training):

| item | part-conflict-point | part-conflict-count | part-neutral-point |
|---|---|---|---|
| unedited 4 legs | 74% | 87% | 69% |
| one leg removed (3) | 61% | 83% | 40% |
| one leg added (5) | **37%** | 51% | **0%** |

VLMBias animals are 75% five-legged (408 / 546); v1 training had 14% five-legged images (246 / 1,772) and
34% canonical 4s, and its point targets sat mid-leg. Number targets learn the edits better than point
targets, consistent with the point-placement problem.

**New real-photo numbers:** base (plain prompt) 37.7, C-count 45.6, C-blind 44.3, part-conflict-count 49.8.
C-blind (gray training images) gaining +6.6 means part of any real-photo gain is answer calibration (the
base undercounts by 9 to 1).

**Revised queue:**
1. `probe` (tools/probe_vision.py; base, part-conflict-point, part2-conflict-point): leg probe on image-token
   states by layer (AUC on held-out photos), probe score of pasted legs vs real legs split by whether the
   model answered right, logit lens of true vs familiar count by layer on VLMBias, saliency gallery. Smoke
   test on Qwen3.5-0.8B: leg-probe AUC 0.87 from 16 training images, pasted legs score like real ones.
2. Data v2 (`parts.build_v2`, arms `part2-conflict-point` / `part2-conflict-count`): two add pairs and one
   remove pair per animal with no fallback (local sample: ~70% of pairs add a leg), wider add search,
   foot-anchored points, color questions mixed in (0.5x) against format collapse. Same held-out tests as v1.
   Pass bar: clearly above 37% on its own held-out five-leg edits before VLMBias is considered.
3. Prompt study, then GRPO starting from the base model with the point-then-total prompt (strongest
   condition), on the v2 pairs (counting rows only).
4. Generative edits only if v2 still fails in-domain (the edits would then be the problem).

### 3.2j Data v2 result (2026-11-10, seed 0)

| model | VLMBias | animals | excl. animals | canonical | balanced | own held-out 5-leg edits | color cf |
|---|---|---|---|---|---|---|---|
| base | 12.7 | 0.0 | 17.4 | **96.9** | 54.8 | 0 | 95.2 |
| base + point-then-total | 39.0 | 78.8 | 24.0 | 79.1 | 59.1 | 25 | 95.2 |
| part-conflict-point (v1) | 38.8 | 63.2 | **29.5** | 78.5 | 58.6 | 37 | 37.5 |
| part2-conflict-point (v2) | **43.9** | **90.5** | 26.3 | 78.5 | **61.2** | **59** | **96.9** |

- v2 changes only the data (two add pairs per removal, foot points, color mixed in). It is the first trained
  arm above the prompted base overall, from the animal topic: 88 fixed vs 24 broken (p = 1.5e-9).
  Outside animals 26.3 vs 24.0, not significant (198 vs 165, p = 0.08). So the gain is in-category.
- Color-question collapse fixed by mixing (96.9). Held-out synthetic canonicals drop to 74.1 (v1 88.9).
- Our edits are harder than VLMBias's: the prompted base gets 25% on our five-leg edits vs 79% on VLMBias
  animals (plain base: 0% vs 0%). The arms learn them (v2: 59%).
- real-point scores 0% on the bird leg items: it points at three "legs" on 128 of 146 birds (true count
  1-2), i.e. it overcounts bird legs, probably a quadruped-style or minimum-count habit from LVIS crowds
  (which always have 3-15 instances).
- Queued: probes, part2-conflict-count, seeds 1 and 2 of part2-conflict-point, prompt study, RL from base.

### 3.2k Probe of the base model (2026-11-10): the model sees the legs, late layers override

`tools/probe_vision.py` on Qwen3.5-4B (reports/probe/Qwen3.5-4B/):
- **Leg probe:** logistic probe on image-token states, trained on Pascal-Part leg masks (800 crops), AUC on
  held-out photos 0.96 at layer 0 (vision output as the LM receives it), 0.95 / 0.94 / 0.93 / 0.93 at layers
  8 / 16 / 24 / 32. Leg information survives through the whole language model.
- **Pasted legs:** on the 96 held-out five-leg edits (all answered wrong by the base with the plain prompt),
  the pasted leg scores 0.86 (real legs 0.92, background 0.09) at layer 0, and similarly at later layers.
- **Logit lens** (forced direct answer, 300 VLMBias animal + 300 other counting items; final LM head applied to
  each layer's answer-position state): digits get almost no probability before layer ~28, so the logit lens
  cannot locate where the count is lost. An earlier reading ("layers 4-13 prefer the true count, the familiar
  count takes over from ~16") compared near-zero probabilities and is withdrawn.
- **Reading:** perception is intact (legs, pasted ones included, are decodable from the image tokens), yet the
  answer is the familiar count. Where the count is lost between the image tokens and the answer is open.
- **Next (built 2026-11-10):** (a) count probes per layer, trained on non-VLMBias counting items (Pascal-Part
  visible legs + synthetic validation pairs) and read on VLMBias: a linear probe at the answer position, and a
  12-head attention pool over the image tokens (low-rank keys/values, 32 dims per head, ~2M parameters,
  early-stopped on held-out items); (b) `tools/steer_count.py`: a "true count vs familiar answer" direction at
  the answer position from non-VLMBias counterfactuals, added at layers 12/16/20/24, evaluated on VLMBias
  (animals vs excl. animals) and the originals; (c) LoRA restricted to layers 16-31 (`LORA_LAYERS=16-31`),
  `part2-conflict-point ... late`.

### 3.2l Prompt study, part2-conflict-count, and the first count probes (2026-11-10)

**Prompt study** (base model; VLMBias counting + originals):

| prompt | VLMBias | animals | excl. animals | canonical | balanced |
|---|---|---|---|---|---|
| default | 12.7 | 0.0 | 17.4 | **96.9** | 54.8 |
| direct answer | 9.0 | 0.0 | 12.4 | 95.1 | 52.1 |
| step by step (`cot`) | 14.3 | 0.0 | 19.7 | 94.5 | 54.4 |
| de-bias ("count each and every {part}… may have been edited… ignore what you expect") | 19.5 | 1.3 | 26.3 | 87.1 | 53.3 |
| step by step + de-bias ("…intentionally ignore my bias…") | 15.9 | 0.7 | 21.6 | 90.2 | 53.0 |
| thinking mode (8,192 tokens; 25% truncated, 17.5% unparsed) | 12.8 | 0.0 | 17.6 | 85.3 | 49.0 |
| point-then-total | 39.0 | **78.8** | 24.0 | 79.1 | 59.1 |
| point-then-total + de-bias | **40.2** | 74.5 | **27.2** | 81.6 | **60.9** |
| part-conflict-point + de-bias | 40.5 | 71.2 | 28.8 | – | – |

- Text instructions never unlock animals (0-1%); only pointing does. Thinking mode adds nothing and a
  quarter of its answers hit the cap (mostly illusions, chess, grids).
- The de-bias text alone lifts the other topics to 26.3, the same as the trained arms' "transfer" (26-29),
  at -10 canonical. So the non-animal gains of training are no larger than telling the model the image
  may be edited.

**part2-conflict-count** (v2 data, number targets): VLMBias 38.4, animals **96.5**, excl. animals 16.4 (no
transfer), canonical 86.5, balanced **62.4** (best of any model); own held-out edits ~81-83% in every cell
(five-leg 81%), the best in-domain learner. Number targets learn the edits; point targets add some
non-animal transfer; neither generalizes beyond what a prompt gives.

**Count probes, first run: inconclusive.** Both (answer-position linear, 12-head attention pool over image
tokens) read "familiar" on ~95% of VLMBias animals at every layer for all three models. But their training
data (natural Pascal-Part crops + synthetic pairs) contained no animal with more than 4 legs, so they could
not output 5 for an animal; held-out accuracy was also low (0.43-0.53 image tokens; up to 0.71 at the answer
position, rising with depth). Fixed (`probe_version` 2): trained on the v2 leg edits (many 3- and 5-legged
animals) + synthetic pairs, held-out on tests/P/conflict + T0, with a direct readout of whether the probe
reads 5 on held-out five-leg edits (where the base never answers 5). Re-probes of base and part2 queued.

### 3.2m RL from the pointing prompt, interventions, in-distribution probe (2026-11-24)

Files: `results/base-pointT-grpo-ckpt200-merged+pointT_*`, `reports/interventions/Qwen3.5-4B/`
(`interventions.json`, `interventions_readout_iid.json`, figures in `index.html`). Paired tests are McNemar on
the same items (VLMBias items matched across the two export versions on topic, number, title, size, answers).

| RL vs untrained, pointing prompt | untrained | RL | paired |
|---|---|---|---|
| VLMBias animals (n = 540 paired) | 78.7 | 82.4 | lost 30 / gained 50, p = 0.03 |
| VLMBias other topics (all / paired 660) | 24.0 / 29.4 | 23.9 / 30.3 | p = 0.6 |
| Counting originals | 79.1 | 83.4 | borderline |
| Held-out leg edits: removed leg (n = 126) | 26.2 | 15.1 | p = 0.009; "4" 57 -> 78% |
| Held-out leg edits: added leg (n = 96) | 26.0 | 30.2 | p = 0.5 |
| Held-out leg edits: null edit (n = 222) | 88.7 | 94.6 | p = 0.007 |
| Synthetic families: canonical / edited (n = 1,000 each) | 71.5 / 58.7 | 83.1 / 69.8 | p < 1e-4 |
| Real-photo object counting (n = 1,754) | 46.2 | 48.5 | p = 0.001 |
| Visible legs, natural photos (n = 400) | 57.2 | 57.0 | p = 1 |

| Intervention (untrained, direct answer) | animals | other topics | originals | real count | color |
|---|---|---|---|---|---|
| none | 0.0 | 10.3 | 90.9 | 42.5 | 95.0 |
| LEACE familiar-count erasure, L12 / L16 / L20 / L24 | 0.0 | 12.8 / 12.0 / 7.8 / 11.3 | 86-90 | 40-43 | 88-94 |
| LEACE at all four layers | 0.8 | 10.7 | 85.1 | 40.5 | 89.0 |
| MLPs of layers 27-30 x 0.75 / 0.5 / 0.25 / 0 | 0-0.3 | 10.3 / 9.6 / 12.8 / 9.9 | 90-92 | 42 / 44 / 41 / 34 | 94-96 |

In-distribution probe (answer position, held-out subjects), by layer: edited animals 3-vs-5 balanced 84% (L4),
100% (L10), 99-100% (L12-26), 94% (L32); unedited animals 73% (L4), 93% (L10), 98-100% (L16-22), 91% (L32);
edited other topics 34% (L4), 38% (L16), 57% (L22-24), 50% (L32). Majority label per topic: 50% balanced /
68% / 43%; labels shuffled within topic: 47-56% / 41-68% / 25-38%. The model's own answer: 0% / 100% / 13%.

### 3.2n Local weight-editing search (2026-11-24, evening; Mac, GPU busy)

Iterating on edits written directly into Qwen3.5-4B's weights, scored locally (MPS, forced direct answer, one
forward pass per item, ~0.36 s; `tools/weights/local_lab.py`, round scripts in `tools/weights/rounds/`). Proxy sets:
VLMBias counting items split by SUBJECT into dev / test halves (dev: 60 animals, 120 other topics, 72 originals;
test held back), real-photo controls (44 held-out non-leg part edits, 15 natural visible legs) and, from round 3,
80 rendered pairs from held-out synthetic families (built locally with the real generator). Score: dev other topics
(the categories no leg fix reached); guardrail: dev originals within 5 points of the untrained model; kept = valid
and >= 2.5 points (3 items) over the best so far. Every experiment is logged in `reports/weights/LOCAL_LOG.md` with
the chart `reports/weights/local_progress.png` (autoresearch style: score per experiment, best-so-far line).
The proxy matches the full eval: untrained animals 0 / other 9.2 / originals 88.9; leg edits v2 (numbers) animals 95.

Rounds:
1. *Where does the leg fix live?* Scale, layer blocks and module types of the leg-edit v2 number adapter.
2. *Adapter arithmetic:* each category's fix alone and summed (legs + synthetic + real-photo counting).
3. *Readout rewrite:* only lm_head's digit rows, fit on legs / non-leg parts / synthetic (no VLMBias).
4. *Direct low-rank write:* one rank-k step along the gradient of "answer the true count" (legs + parts + synthetic)
   on the MLP output projections of layers 14-19 or 24-30, step size chosen on held-out non-VLMBias items.

Results so far (dev sets; other / animals / originals; untrained 9.2 / 0 / 88.9):
- R1, leg-edit v2 number adapter: as trained 10.8 / 95.0 / 84.7. x1.5 and x2 break the originals (69, 58) for at most
  14 on other topics. No layer block alone fixes animals (0-7: 8%, 8-15: 17%, 16-23 / 24-31 / 14-19: 0%); dropping a
  block keeps 40% (8-15), 77% (0-7), 82-83% (16-23, 24-31, 14-19): the fix is spread over early-to-mid layers, and
  the layers patching pointed at (14-19) are not where the weights that matter are. Dropping layers 24-31 keeps
  animals at 82% and lifts other topics to 15.0 and originals to 91.7: the late layers of the fix only cost.
  MLPs alone carry the most (animals 43%); attention or linear attention alone ~0-8%. The leg fix lifts held-out
  real-photo non-leg part edits (wheels, arms, ears) 50 -> 75 but not VLMBias's drawn topics.
- R2, adapter arithmetic: synthetic numbers alone 24.2 / 23.3 / 88.9 (matches the full eval, 23.6); real-photo
  numbers 17.5 / 18.3 / 73.6 (breaks originals and non-leg parts, 16%). **Legs v2 + synthetic, both x1: 33.3 / 95.0
  / 84.7**: more than additive (11 and 24 alone). Adding real photos: 35.0 but originals 69 (invalid). Synthetic x1.5
  alone: 33.3 / 26.7 / 87.5. Gray-image control alone: 19.2 on other topics but originals 76 (invalid).
- R3, readout rewrite (only lm_head's 10 digit rows; cached final states; scored like greedy decoding, the cached
  untrained run reproduces the live one exactly): fit on legs 6.7 / 0 / 84.7; on non-leg parts 15.8 / 6.7 / 90.3
  (tiny change, |D| = 2% of the rows); on synthetic 13.3 / 0 / 87.5; on all three 10.8 / 8.3 / 91.7. Even the
  in-category case (Pascal leg photos -> VLMBias animals) stays at 0%. The final state carries the true count in a
  form a readout trained on VLMBias finds (94%) but one trained on other images does not: readout-only edits do not
  transfer; fixes have to act upstream (as the adapter sums do). Predicts the queued GPU `readout_ft` job.
- R4, direct low-rank gradient write (one rank-1 or rank-4 step on down_proj L14-19 along the gradient of true-count
  cross-entropy over 244 legs / parts / synthetic items): harmful even at the smallest size tried (0.2% of |W|):
  5.8 / 28.3 / 68.1 (rank 1), 1.7 / 28.3 / 66.7 (rank 4); held-out non-VLMBias accuracy also fell. One big step
  overshoots; a single gradient direction is not a usable fix. On down_proj L24-30 (resumed at low priority,
  2 threads): at 0.2% of |W| the margins shrink toward zero (animals -6.5 -> -0.6) by flattening all digit logits,
  8.3 / 15.0 / 81.9 (rank 1; invalid); at >= 0.5% the model answers one digit for everything (held-out 4.8%).
- R5, leg fix without late layers, amplified: L0-23 x1 15.0 / 81.7 / 91.7; x1.5 15.8 / 86.7 / 80.6 (invalid); x2
  15.8 / 65.0 / 65.3; L0-15 x1 13.3 / 60.0 / 93.1, x1.5 15.0 / 65.0 / 86.1. The leg fix caps at ~15 on other topics
  however it is sliced or scaled, and amplifying it breaks the originals and natural visible-leg counting (60 -> 13-
  20%). Leg L0-23 x1.5 + synthetic L0-23: 26.7 / 90.0 / 72.2 (invalid). The other-topics gain comes from the
  synthetic fix; the leg fix adds to it only in combination.
- R6, legs + synthetic sweep (leg fix L0-23 = without its late layers): synthetic x1.0 30.8 / 93.3 / 87.5;
  **x1.25 35.0 / 93.3 / 87.5** (best balance: originals well inside the guardrail; visible legs 73, held-out
  synthetic families 90, non-leg parts 73, all above untrained); x1.5 39.2 / 93.3 / 81.9 and x1.75 37.5 / 77.8
  (just past the guardrail). Synthetic restricted to L0-23 is no better (x1.25 34.2 / 87.5; x1.5 38.3 / 79.2). The
  full leg fix + synthetic x1.5: 37.5 / 93.3 / 80.6. Other topics rise with the synthetic weight while originals
  fall: the trade-off sits at x1.25-1.5.
- R7, held-back TEST half (subjects never used in the search; other / animals / originals): untrained 10.8 / 0 / 90.0;
  leg fix 20.8 / 96.7 / 73.8; synthetic fix 28.3 / 15.0 / 93.8; legs + synthetic x1 31.7 / 95.0 / 81.2; legs L0-23 +
  synthetic x1.25 30.0 / 93.3 / 82.5. The other-topics gain holds (+19-21, about 3x), animals hold, but the originals
  cost is larger than on dev (-7.5 to -9 vs -1.4 to -4): the dev guardrail was flattered by selection. The cost comes
  from the leg adapter (alone: originals 73.8); the synthetic adapter alone RAISES originals (93.8).

**Full-eval check (2026-12-02, GPU, plain prompt, all items):** the summed adapter's other-topics gain did NOT hold:
24.8 (vs 23.6 synthetic alone, 24.0 untrained pointing prompt), animals 96.0, originals 83.4, VLMBias 44.3 (best
balanced, 63.9). The proxy overstated it: 448 px resizing (the eval uses VLMBias's native sizes), a forced one-token
answer and ~120 items per score. Use the local proxy for screening only; its conclusion (2) below is revised by this.

**Conclusions (local search, 53 experiments; (2) revised above):** (1) No hand-located or gradient-derived direct write (layer slices,
readout rewrite, one low-rank gradient step) fixes the bias beyond its category; readout-only edits do not transfer
at all. (2) The best edit is arithmetic on trained fixes: leg fix + synthetic fix triples accuracy on VLMBias topics
neither was trained on (10.8 -> 30-32 on the test half) with animals at 93-95, more than either alone, at a cost of
~8 points on unedited originals that comes from the leg adapter. (3) Next: the full eval (generation, all sets) of
the summed adapters on the GPU, and a leg fix that does not cost originals (e.g. trained with more canonical items),
since the synthetic part already improves them.

### 3.2b Base model on a small preview of the generated data (Oct 6, n ≈ 8 per cell, before later fixes)

- **Fixed-prior families reproduce the VLMBias pattern.**

  | Family | canonical | counterfactual | bias |
  |---|---|---|---|
  | Clock (hour marks) | 100% | 0% | 100% |
  | Stop sign | 100% | 0% | 100% |
  | Numeral clock (Exp 2) | 100% | 0% | 100% |
  | Star, piano | 100% | 38–50% | ~38% |
  | Snowflake (held out) | 100% | 50% | 50% |

  The bias column is the share of counterfactuals answered with the familiar count.
- **Variable-prior families show little bias:** die 88% on counterfactuals, domino 75%, Rubik's 88%.
- **Problems found:** playing cards scored 0% even on canonicals (the model names the card instead of
  counting), and calendars 38% on canonicals (rows/columns swapped). Both prompted the size fixes in §2.3.
  **They must be re-checked this week.**
- **Color at L0 (emoji):** 95% correct, no bias. That's why emoji were dropped.

### 3.3 Data yield

- **L2 color:** about 25% of candidate photo instances pass the rules. Conflict objects pass at about 16%,
  limited by the spec's check that the object reads as its CoDa typical color.
- **Object sets:** 36 training conflict objects, 9 held-out, 63 neutral.
- **Shortfall:** the projected L2 conflict pool covers N = 1,024 but not the 4N volume arm. The build
  report (`data/reports/build_e2_L2_color.json`) has the actual counts.

---

## 4. Known issues and risks

1. **Training stack is untested.** `tools/train_arm.sh` follows ms-swift 4.6's documented flags for
   Qwen3.5, but has never run. Budget day 2 for it, as the design doc does.
2. **Blind check and point-format probe not run yet** (GPU busy). Until the probe runs, Qwen3.5 point
   targets use the 0–1000 grid.
3. **Cards and calendars** may still measure counting ability rather than prior override. If their
   canonical accuracy stays low after the size fix, report them as skill families and leave them out of
   conflict claims.
4. **L2 color label noise** that only a person catches: LVIS labels a bicycle pictogram on a sign
   "bicycle"; cream butter is named "yellow". Gate 4 needs the 100-item human audit (viewer Audit tab).
5. **The shared block** (12–51 shapes) is hard for the base model (3–14%). It's in every arm, so it can't
   explain differences between arms, but it dominates target length in the point arms.
6. **Exp 2 L0 neutral arms are empty**, pending real-photo crowds.
8. **Real-photo counting pool (`real/count`, test `tests/R/count`)** comes from LVIS instance
   annotations: 3–15 instances of one category per square crop, with per-instance points and masks, so it
   supports point targets and point F1. Filters (2026-11-07, after two visual checks): manufactured objects
   and whole fruit only (no dishes, vegetables or slices), no instance touching the photo border, no
   fragmented, tiny, thin or heavily overlapping instances, a small deny list, at most 120 train / 25 test
   crops per category. LVIS val alone gives ~1,560 crops over 274 categories; train adds about 5x. In the
   last check about 1 in 6 items was still debatable (stacked buckets/plates, teddy-bear "casts"). Labels
   are LVIS counts, not SAM 3 recounts: run the Gate 4 audit on `tests/R/count` before reporting it.
7. **Dynamic LoRA in vLLM** gives NaNs past about 400 tokens on Qwen3.5, so always evaluate merged
   checkpoints. `train_arm.sh` does this.

---

## 5. Experiment plan for this week

Ordered so that every day ends with something showable, and later days build on earlier gates. One shared
40–48 GB GPU is assumed. Times are rough: a 4B arm trains in about 50 min (count) to 80 min (points) per
8,192 images × 2 epochs; one eval suite takes about 35 min.

| Day | Experiment | Commands (§6) | GPU time | Output to show |
|---|---|---|---|---|
| 1 | **E0a. Finish data QA**: point-format probe, blind check | `datagen all` (resumes; only GPU tools run) | 0.5 h | `reports/blind_check.json`, `point_format_probe.json`, data report tarball |
| 1 | ~~E0b. Base-model baseline / Gate 0~~ **done 11-04** (§3.1) | `tools/eval_suite.sh /data/vlm` | 0.6 h | Baseline row of `results/RESULTS.md`; Gate 0 pass; conflict dose T0 42%, T2 color 1% |
| 2 (before the pilot) | **E0d. Pointing-prompt baseline / Gate 1**: same suite, prompt asks the model to point at every item, then give the total | `PROMPT_STYLE=point tools/eval_suite.sh /data/vlm` | 0.7 h | Row `Qwen3.5-4B+point`; does prompting alone fix it? Stated total vs point-list length, point F1 |
| 1 (overnight) | E0c. *Optional:* thinking-mode baseline on VLMBias main | `run_vlms_are_biased.py --thinking --max-new-tokens 16384` | 2–3 h | Does reasoning fix prior override for free? |
| 2 | **E1-pilot / Gate 2**: train C-count seed 0, check in-distribution val ≥ 95% | `tools/train_arm.sh /data/vlm conflict-count number 0` | 1.5 h | Training works (or not); first trained row |
| 3 | **E1 core 2×2, seed 0**: N-count, N-point, C-point (C-count done on day 2) | `train_arm.sh … neutral-count number 0`, `… neutral-point points 0`, `… conflict-point points 0` | 5 h | Contrasts 1–3 of the design doc |
| 4 | **E1 controls, seed 0**: N-enum, C-blind, B-count | `… neutral-list list 0`, `… conflict-blind number 0`, `… dice-only number 0` | 3.5 h | Contrast 4 (coordinates vs enumeration), Gate 3 (shortcut), narrow vs broad |
| 5 | **E2 count pilot, seed 0**: C-L0 (stop signs + numeral clocks, the two highest-dose families) | `… C-L0 number 0` | 1.5 h | Does narrow anchor-family conflict data transfer to VLMBias / T0? (The color pilot was dropped: base color bias is 1%, so there is nothing to fix; see §3.1.) |
| 5–6 (overnight) | **Seeds 1 (and 2)** for the core 2×2 | same as day 3 with seed 1, 2 | 6–12 h | Error bars |
| 6 | E1 conditional: N-randpoint, only if N-point > N-enum | `… neutral-randpoint randpoints 0` | 1.5 h | Do correct point locations matter? |
| 7 | **Write-up** | `uv run tools/summarize_results.py results`; data report | none | Tables + figures below |

**If time runs short:** cut, in order, E0c → day 6 → the seed 2 runs. The minimum showable set is E0b,
the four core arms at seed 0, and C-blind.

### 5.0 Pointing is central (revised 2026-11-07 after the Gate 1 result)

The pointing-prompt baseline (§3.2) shows the base model can count *against* the prior when it lists
the items: 37.2% list-length accuracy vs 12.7% direct, bias 27% vs 73%, and animals 0% → 73%. That
ability just isn't the default, and it costs accuracy on unedited images (97% → 81%) and on dense layouts
(chess, boards, grids). The design doc's H3 ("point-then-count training transfers more") becomes:

| Hypothesis | Claim | Test | Status |
|---|---|---|---|
| **H3a: grounding is latent** | The model can count against the prior when it enumerates; the failure is the direct readout | base direct vs base + pointing prompt | **supported** (§3.2) |
| **Mechanism: where the prior re-enters** | Either the list is right and the final number reverts to the prior (late readout), or the list itself collapses to the familiar length | base `+pointT` (pointing prompt that must end with `Total: {N}`): list length vs stated total, and their agreement split by canonical vs counterfactual | queued |
| **H3b: training makes grounding default and accurate** | Point-then-count training beats prompted pointing on counterfactuals *and* recovers canonical accuracy and dense layouts | C-point / N-point vs base `+point`, on accuracy, canonical and balanced accuracy | queued |
| **H3c: grounding distills into the direct answer** | Training on the same images with both targets (point list + total, and direct `{N}`) improves the *direct* answer beyond C-count's, with no pointing at inference | `conflict-mixed` / `neutral-mixed` arms evaluated with the `direct` prompt, vs C-count `+direct` and base `+direct`; also C-point / N-point `+direct` (does pointing training alone carry over?) | queued |
| H1/H2 (unchanged) | Conflict vs neutral data | C-* vs N-* within each format | partly (C-count, C-blind done) |

**New pieces for these tests:**
- **Prompt variants** (shared by eval and training exports, in `answer_parsing.py`): `point` (the Gate 1
  wording), `point-total` (must end with `Total: {N}`) and `direct` (number only, no listing). Results are
  saved as `<model>+point`, `+pointT` and `+direct`.
- **Mixed-format arms:** `conflict-mixed` and `neutral-mixed`. Same images as C-point / N-point; half the
  examples use the `point-total` prompt with a point-list + total target, half the plain question with
  `{N}`.

**Why mixed rather than self-distillation from the model's own points:** on synthetic data the ground
truth is known, so distilling the model's own correct point counts into `{N}` would reproduce C-count's
targets. What the mixed arms test is whether supervising the grounded format on the same images transfers
to the direct answer. Self-distillation becomes the interesting version for unlabeled real photos (L2/L3).

**Queue** (`tools/queue_experiments.sh`), in this order:
1. Base `+pointT`, base `+direct`.
2. C-point (+ `direct`), N-point (+ `direct`).
3. C-mixed (+ `direct`, `point-total`), N-mixed (+ `direct`), C-count `+direct`.
4. N-count, N-enum, B-count, C-L0.
5. Seeds 1 and 2 for C-point, C-mixed, C-count, N-point, N-mixed, N-count.

### 5.1 How to read the results (pre-registered in the design doc)

Primary Study 1 outcome: counterfactual accuracy on the 1,992 VLMBias counting items. An arm's gain counts
only if its canonical accuracy on the `original` split stays within 5 points of the base model's. Also
report balanced accuracy (the mean of the two).

| Contrast | Question |
|---|---|
| 1. N-point − N-count | Does grounded output help without a prior to fight? (H3) |
| 2. C-count − N-count | Does conflict data help one-shot answers? (H1 vs H2) |
| 3. C-point − N-point | Does conflict data add anything once the model points? |
| 4. N-point − N-enum | Coordinates, or just enumeration? |
| Gate 3: C-blind vs C-count | If C-blind recovers ≥ half of C-count's gain, the conflict effect is a text shortcut |

| Pattern | Interpretation |
|---|---|
| N-point ≈ C-point ≫ N-count ≈ C-count | Format is the lever; skill data is enough once the model points (hoped-for headline) |
| C-count > N-count, N-point ≈ C-point | Pointing substitutes for conflict data |
| C-arms ≫ N-arms, C-blind does not match | Conflict data is needed (H2) |
| C-arms ≫ N-arms, C-blind matches | The conflict effect is a text shortcut (cautionary result) |
| Nothing transfers to held-out VLMBias | Replicates the non-transfer result with stronger controls; T0 and in-distribution gains still show what the data teaches |

With one seed, call differences under about 3 points on the pooled 1,992 items "no clear difference".
Per-category differences under about 10 points are noise (game boards has only 168 items).

### 5.2 What to present

1. **The problem:** base-model VLMBias table (§3.1), with example images from the viewer.
2. **The data:** report tarball (galleries, contact sheets with ground-truth points, distributions), CI
   all-pass, and real-photo L2 color pairs.
3. **Gates:** Gate 0 (headroom), Gate 2 (training works), Gate 3 (shortcut check), Gate 5 (conflict dose
   per test set).
4. **The 2×2:** the `RESULTS.md` table and the four contrasts, plus controls.
5. **Study 2 first look:** the real-photo color data and the finding that Qwen3.5-4B has no color prior
   override (T2 bias 1%), plus the C-L0 anchor-family arm.
6. **Honest negatives and deviations:** §2.3 and §4.

---

## 6. How to run

Everything runs on the GPU box over SSH. Run long jobs in tmux. `/data/vlm` is the data directory used
so far; pass the same `--data` everywhere.

### 6.1 Setup and data

```bash
git pull && uv sync
uv run python -m datagen --data /data/vlm all      # resumable: skips finished sources/steps; runs GPU tools if missing
```
- If a GPU tool reports "GPU busy", wait for `nvidia-smi` to show about 14 GB free and rerun `all`.
  Logs are in `/data/vlm/reports/logs/`.
- Look at the data:
  - **Viewer:** `uv run python -m datagen --data /data/vlm view` on the box, then
    `ssh -N -L 7860:localhost:7860 <the host you ssh into>` on the laptop, then open
    http://localhost:7860.
  - **Static report:** `scp <host>:/data/vlm/reports.tar.gz .`
- **Gate 4 audit (human):** viewer → Audit tab → pool `e2/L2/color` → 100 items. Target ≥ 97% label
  accuracy. Answers are logged to `/data/vlm/reports/audit_log.jsonl`.

### 6.2 Evaluate a model

```bash
tools/eval_suite.sh /data/vlm                       # base model
tools/eval_suite.sh /data/vlm runs/<arm>/v*/checkpoint-*-merged   # a trained arm (train_arm.sh calls this)
uv run tools/summarize_results.py results           # -> results/RESULTS.md
uv run python tools/results_report.py --data /data/vlm   # plots + result-driven samples -> results/report.tar.gz
```
`results_report.py` writes, per model:
- **Plots:** VLMBias accuracy vs bias by topic; canonical vs counterfactual accuracy per family; where
  counterfactual answers land (correct / familiar / other); answer offsets; shared-block accuracy vs
  count; color confusion; and a model comparison.
- **Sample cards,** grouped by outcome: prior override, correct counterfactual, other error, canonical
  failure, unparsed, shared-block miss, VLMBias bias-aligned. Each card shows canonical | counterfactual |
  pixel diff of the edit, with ground-truth points, the model's answers and the end of its reply.

It warns if a results file is older than the data it's matched to, since the sample images could then
differ from what the model saw. Copy it with `scp <host>:<repo>/results/report.tar.gz .`.
- **The suite:** VLMBias main, VLMBias `original` (guardrail), T0 count, T2 color, and synthetic
  validation. All runs use greedy decoding, thinking off, and the same 4,096-token cap.
- **Knobs:** `EVAL_GPU_UTIL=0.5` when the GPU is shared; `EVAL_MAX_TOKENS` changes the cap;
  `PROMPT_STYLE=point` uses the pointing prompt and saves results as `<model>+point`.
- **Single runs:** `uv run run_vlms_are_biased.py --model <m> --split original` or `--records <pool>`.
  `--thinking` turns thinking on.

### 6.3 Train an arm

```bash
tools/train_arm.sh /data/vlm <arm> <format> <seed>  # e.g. conflict-count number 0; neutral-point points 1
```
- **Training:** ms-swift 4.6 in its own uv environment, with the design-doc settings (§9.2).
  - LoRA rank 16, α 32, dropout 0.05, on all language-model linear layers; vision tower and projector
    frozen.
  - Learning rate 1e-4, cosine schedule, 3% warmup, 2 epochs, effective batch size 32, bf16, gradient
    checkpointing.
  - Max length 1,536; the non-thinking prefix is added for Qwen3.5; Hugging Face Hub weights.
- **Then it** merges the adapter (always; see §4.7) and runs the eval suite.
- **Output:** `runs/<arm>-<format>-qwen3.5-s<seed>/`. Rerunning skips training if a merged checkpoint
  exists.
- **Micro-batch:** chosen automatically as the largest that fits the free GPU memory (count answers
  up to 32 per pass, point answers about 8), with gradient accumulation keeping the effective batch at 32.
  On out-of-memory it halves and resumes from the last checkpoint. `BATCH=N` fixes it; `SKIP_EVAL=1`
  skips the eval.
- **Untested:** this is the first run of this stack. If ms-swift rejects a flag, check
  `swift sft --help` for 4.6 and adjust in `tools/train_arm.sh`.
  - **Gate 2 pass:** synthetic val accuracy ≥ 95% on conflict pairs (the "Val conflict" column in
    `RESULTS.md`); the shared block is reported separately (base 9%).
  - **Gate 2 fail:** fix training before looking at any VLMBias number.

### 6.4 Pipeline reference

| Command | What |
|---|---|
| `python -m datagen [--data P] preview` | Small version of all pools + report in `P/preview` |
| `… all` | Everything in order, resumable |
| `… sources [refresh]` | Downloads, exclusions, U |
| `… build [shared e1 t0 e2 l2]` | Render pools (always rebuilds the named steps) |
| `… export` / `check` / `report` / `stats` / `audit` | Exports / CI / tarball / plots / contact sheets |
| `… view [port]` | Viewer (localhost only) |
| `uv run tools/check_length.py` · `point_format_probe.py` · `blind_check.py` `--data P` | Length rule · point convention · text-only leak |
| `uv run --group dev pytest tests` | Generator tests |

---

## 7. Not built yet (from the spec / design doc)

**Data:**
- L2 count: stop-sign re-warp, clock numeral removal (LaMa + OCR), copy-paste crowds; SAM 3 mining of
  extra families. This also fills the Exp 2 L0/L2 neutral count arms.
- L1 compositing, L3 generative edits (FLUX.2 klein / Qwen-Image-Edit), T1/T3.
- Probe sets: edited-canonical, masked-object, gray-frame VLMBias, rendered canonicals.
- The SigLIP edit-artifact probe for Gate 4.

**Eval:**
- Gray-frame image sensitivity.
- Pointing-prompt baseline (Gate 1).
- Contrastive decoding baseline.
- Point F1, point–answer agreement, point-list editing (§8.3).
- Visual CounterFact, ORIC, CountBenchQA, PixMo-Count and MMStar runs.

**Training:**
- Qwen2.5-VL-3B anchor runs; GRPO stage.

Suggested order after this week:
1. Gray-frame sensitivity and point–answer agreement (cheap, strengthen Study 1).
2. Visual CounterFact color eval (Study 2 primary set).
3. L2 count.
4. L3.
