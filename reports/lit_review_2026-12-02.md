# Literature review: directions not yet tried (2026-12-02)

Three parallel searches (VLMBias follow-ups and counting; decoding/attention fixes for prior dominance; training
objectives and "knows but doesn't say"). Every entry was opened on arXiv by the searching agent; the ones marked
**checked** were re-read here. ~100 papers cite VLMBias; four report numbers on it.

## What the literature says about our situation
- **Our core finding is known and general.** "The Count Is There, but Misaligned" (arXiv 2607.09544, **checked**):
  probes recover the true count when the answer is wrong; true-count and answer probes read along misaligned
  directions. Fix: re-prompt only when an internal detector predicts an error, up to +15.6 points on counting sets
  (not VLMBias).
- **Per-category training is the expected outcome.** VLM-Fix (2604.12119, **checked** abstract): training on one rule
  helps it and hurts the opposite; joint training transfers better. Their leg-count SFT lifts animals but not other
  topics, as ours did. "VLMs Need Words" (2604.02486): for nameable entities (a brand, a flag) the count is recalled
  as a fact about the name, so fixing animals' legs can't touch per-logo / per-flag facts.
- **Nobody has fixed the drawn-graphics topics.** No paper reports per-topic gains on logos, flags or boards beyond a
  few points.

## Ranked directions (promise x feasibility in < 1 week)
1. **Image-swap preference training (A-DPO, arXiv 2510.09887, checked; cf. mDPO 2406.11839).** DPO with the answer
   fixed (the edited image's true count) and the inputs differing only in the image: prefer "5" given the edited image
   over "5" given the original. It penalizes answering the same thing whatever the image shows, which none of our SFT
   or RL objectives did. VLMBias: Qwen3-VL-8B 3.1 -> 43.5, Qwen3-VL-4B 2.3 -> 28.7 (SFT 4.2, DPO 7.3, GRPO 11.8 on
   the 8B). Caveats: trained on a VLMBias split (847 / 200; split method not stated), full fine-tune, no per-topic or
   held-out-topic results, no code. Fit for us: every pool we built already has canonical / edited pairs with the same
   question, so no new data. ~1 day for a custom LoRA trainer (ms-swift DPO takes one image per sample), then GPU.
2. **Defamiliarization (Flip+Alias, VLM-Fix 2604.12119).** Flip the image vertically and replace the noun with
   "ITEM". Reported (searching agent, from the paper's HTML; not in the abstract): VLMBias average over 14 models
   11.6 -> 20.7, animals 3.6 -> 22.2, graphics topics +2 to +5. Input-only; hours.
3. **Prior-subtraction decoding (VCD 2311.16922, Post-hoc debias / VDD 2403.05262).** Logits on the real image minus
   logits on a prior-only input. For us the prior is a knowledge prior, so the contrast input must keep the subject
   recognizable: a text-only prompt naming the subject ("a dog", "the US flag"), a blurred / downsampled image, or the
   canonical image. No VLMBias results anywhere; 2504.10020 warns many contrastive-decoding gains are benchmark
   artefacts. ~1 day; one extra forward pass.
4. **Localize-then-answer (2611.01467, withdrawn) / VISER (2506.22146).** Feed the model's own boxes back before
   re-asking (VLMBias edited: Qwen3-VL-8B 8.1 -> 29.8); or draw 3 horizontal lines and scan band by band (synthetic
   counting 5.8 -> 40.8 on Qwen2.5-VL-7B). Close to our pointing prompt; hours.
5. **Intent-conditioned SFT (WhatIfVis, 2607.26326; details unverified).** Train the model to answer from the image or
   from the prior as instructed; reportedly transfers across held-out dimensions (14.7 -> 52.7) and includes
   Qwen3.5-4B, but the abstract gives no models or numbers. Needs new paired data; 2-3 days.

Lower priority / negative: visual in-context learning (2610.12942: Qwen3.5-4B 30.0 -> 25.9 on counterfactual legs),
tools and zoom (2607.16311: no gain at 8B), counting RL (Perception-R1: no counterfactual gains, as in our GRPO),
attention reallocation (PAI etc.: only 8 of Qwen3.5's 32 layers have softmax attention), probe-gated correction (our
probe needs VLMBias labels; the readout rewrite already failed to transfer).

## Suggested plan for the last week
- Day 1: image-swap preference trainer (LoRA, direct answers, reference = adapter disabled; symmetric pairs so the
  canonical image keeps its count) and the cheap eval variants (defamiliarization, subject-prior contrast) as prompt
  styles in the eval harness; smoke-test on 0.8B.
- Days 2-3 (GPU): A-DPO on our pairs (legs + synthetic + parts; VLMBias fully held out), and a VLMBias split by topic
  (train animals + two topics, test the others) to measure cross-topic transfer directly; the cheap eval variants.
- Day 4: analysis, deck, PROGRESS. Day 5: buffer and write-up.
