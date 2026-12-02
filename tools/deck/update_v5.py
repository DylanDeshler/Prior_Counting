"""Update the status deck in place (2026-12-02): multi-part edits with a held-out part, RL on non-animal parts, adapters
added in weight space (with the local search and its proxy caveat), the adapter weight analysis, and rebuilt
combined / status / next / story / summary / appendix slides (existing tables are read back and extended).
Charts: tools/deck/charts_v5.py (run first). Back up the deck before running.

    uv run --with python-pptx python tools/deck/update_v5.py
"""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import deck_lib as D  # noqa: E402
from deck_lib import (ACC, GREEN, INK2, MUTED, ORANGE, B, FONT, MSO_SHAPE, PP_ALIGN, Inches, Pt, RGBColor,  # noqa: E402
                      delete, index_of_live, move_last_to, new_slide, pic, table, text, verdict)

DECK = Path(os.path.expanduser("~/Documents/research/counterpoint_status_2026-11-10.pptx"))
A = Path(os.path.expanduser("~/Documents/research/deck_assets"))
prs = D.load(DECK)


def set_para(slide, starts, new):
    for sh in slide.shapes:
        if sh.has_text_frame:
            for p in sh.text_frame.paragraphs:
                if p.text.startswith(starts):
                    p.runs[0].text = new
                    for r in p.runs[1:]:
                        r.text = ""
                    return
    raise KeyError(starts)


def table_rows(slide):
    for sh in slide.shapes:
        if sh.has_table:
            return [[c.text for c in r.cells] for r in sh.table.rows]
    raise KeyError("no table")


set_para(prs.slides[0], "Status update", "Status update  ·  December 2, 2026  ·  Qwen3.5-4B")

# ---- STRATEGIES: RL on non-animal parts, then adapters added, then the local search --------------------------------
s = new_slide("RL on other parts only moves the decision threshold", "Strategies · RL (GRPO) from the pointing prompt, held-out category",
    notes=("Second RL run: the same GRPO setup from the untrained model with the pointing prompt, but on non-animal part edits (wheels, arms, "
           "ears, wings) with about as many removals as additions; animals held out. On VLMBias it is slightly below the untrained pointing "
           "prompt everywhere (36.2 vs 39.0). On held-out real-photo leg edits it raises accuracy on edited legs from 26 to 44% but lowers null "
           "edits from 89 to 73%: the mean barely moves (57.4 to 58.1). RL on legs, with two additions per removal, had moved the other way "
           "(edited 22, null 95). RL shifts the threshold between 'familiar' and 'edited' toward what its training answers favour; it does not "
           "teach counting that transfers."))
verdict(s, "RL on a held-out category with balanced edits teaches overriding the prior without the 'more legs' shift",
        "rejected: VLMBias slightly worse (36.2 vs 39.0); on held-out leg photos edited 26 → 44% but null edits 89 → 73% (no net gain)")
pic(s, A / "s_rl2.png", Inches(0.45), Inches(2.3), w=Inches(12.4))
move_last_to(index_of_live("RL improves counting, not the bias") + 1)

s = new_slide("Adding trained fixes: best balance so far, still no transfer", "Strategies · weight-space arithmetic (no new training)",
    notes=("The leg-edit v2 and synthetic-pair number adapters simply added in weight space (exact, from the LoRA factors; composed and merged on "
           "the GPU box from the trained adapters). Full eval, plain prompt: VLMBias 44.3 and balanced 63.9, the best of any model so far; animals "
           "96 (from the leg adapter), game boards 44 and logos 25 (from the synthetic adapter), originals 83.4. Other topics overall 24.8: the "
           "same as the synthetic adapter alone (23.6) and the untrained pointing prompt (24.0). Per topic the sum keeps each adapter's strengths; "
           "nothing transfers beyond them. The same sum of point-list adapters is worse than either alone (VLMBias 39.9, originals 68)."))
verdict(s, "fixes learned on different categories add up into one that counts beyond both",
        "partly: they add (VLMBias 44.3, balanced 63.9, best so far; animals 96, originals 83), but other topics stay at 24.8 (prompt: 24.0)")
pic(s, A / "s_composed.png", Inches(0.45), Inches(2.3), w=Inches(12.4))
text(s, Inches(0.6), Inches(6.45), Inches(12.2), Inches(0.6), [{"t":
    "Point-list adapters added: worse than either alone (VLMBias 39.9, originals 68). Merge check: leg edits v2 re-merged 43.0 vs 43.9 trained.",
    "size": 12, "color": INK2}], size=12)
move_last_to(index_of_live("RL on other parts only moves") + 1)

s = new_slide("A local search over weight edits (53 tries) overstated the gain", "Strategies · weight-space editing on the Mac while the GPU was busy",
    notes=("While the GPU was busy: Qwen3.5-4B on the Mac (forward passes only), edits written directly into the weights and scored on small "
           "proxy sets (VLMBias split by subject into dev / test halves). Tried: slices and scales of the leg fix, adapter sums, a readout-only "
           "rewrite of the digit rows, one low-rank gradient step. Hand-derived writes (readout rewrite, gradient step) never helped; adapter sums "
           "did, and the proxy showed other topics tripling (10.8 to 31.7 on its test half). The full GPU eval did not confirm it (24.8): the "
           "proxy resized images to 448 px, scored a forced one-token answer and used about 120 items per score. Lesson: screen locally, decide "
           "on the full eval."))
verdict(s, "a fix can be written directly into the weights, found by fast local search",
        "screening only: the best local edit (adapter sum, 31.7 on the proxy test half) gave 24.8 in the full eval; direct writes never helped")
pic(s, A / "local_progress.png", Inches(0.6), Inches(2.3), w=Inches(8.4))
text(s, Inches(9.2), Inches(2.5), Inches(3.7), Inches(4.2), [
    B("Readout-only rewrite (digit rows): no transfer, not even leg photos → VLMBias animals", size=13),
    B("One low-rank gradient step: harmful at every size", size=13),
    B("The leg fix lives in early-to-mid layers; its late layers only cost", size=13),
    B("Proxy ≠ eval: 448 px images, one-token answers, ~120 items per score", size=13, color=ORANGE)], size=13)
move_last_to(index_of_live("Adding trained fixes") + 1)

# ---- DATASETS: multi-part edits with a held-out part ----------------------------------------------------------------
s = new_slide("Other body parts don't teach the held-out part", "Datasets · 4 · multi-part edits (wheels, wings, arms, ears, horns; point lists)",
    notes=("Edit pairs for wheels, wings, arms, ears and horns from Pascal-Part, built like the leg edits, with animals or legs held out. On VLMBias "
           "animals the held-out arms are below the untrained pointing prompt (72 and 69 vs 79) and originals drop to 63-65. On held-out real "
           "photos with an edited leg they move edited legs up (26 to 42-54%) but null edits down (89 to 53-60%): a shift away from the familiar "
           "answer, not better counting. With legs included the arm matches leg edits v2 alone."))
verdict(s, "counting edited parts of other objects transfers to a held-out part (legs)",
        "rejected: VLMBias animals 72 / 69 vs 79 (prompt), originals 63–65; on leg photos edited ↑ but null edits ↓ (a shift, not counting)")
pic(s, A / "d_parts3.png", Inches(0.45), Inches(2.3), w=Inches(12.4))
move_last_to(index_of_live("Leg edits v2 beat prompting on animals") + 1)

# ---- DIAGNOSIS: adapter weight analysis -----------------------------------------------------------------------------
s = new_slide("Fixes for the same bias share no weight direction", "Diagnosis · what each trained LoRA changed (15 adapters)",
    notes=("Cosine between adapters' weight updates, computed exactly from the LoRA factors. Similarity follows output format and data source, "
           "not whether the bias got fixed: the two leg-edit v2 adapters (point lists, animals 90.5; numbers, 96.5) have cosine 0.10, below the "
           "gray-image control vs synthetic numbers (0.17). Natural legs (animals 9%) vs leg edits v2 (90.5%): 0.53. Every adapter spreads over all "
           "32 layers; about 10 of 16 directions hold 90% of a module's update. RL's update is tiny (0.49 vs 4-8) and unrelated to all others."))
verdict(s, "the adapters that fix the bias share an 'override the prior' component that could be transplanted",
        "rejected: two fixes of the same bias have cosine 0.10; similarity follows format and data, not the fix")
pic(s, A / "adapter_cosine.png", Inches(0.5), Inches(2.25), h=Inches(4.95))
text(s, Inches(6.6), Inches(2.5), Inches(6.3), Inches(4.2), [
    B("Leg edits v2, point lists vs numbers (both fix animals): 0.10", size=14),
    B("Same format, related data: 0.49–0.77", size=14),
    B("Natural legs (animals 9%) vs leg edits v2 (90.5%): 0.53", size=14),
    B("Every adapter spreads over all 32 layers; ~10 of 16 directions per module", size=14),
    B("RL changed the weights very little (0.49 vs 4–8)", size=14, color=INK2)], size=14)
move_last_to(index_of_live("Erasing the prior or removing") + 1)

# ---- COMBINED, STATUS ------------------------------------------------------------------------------------------------
comb = prs.slides[index_of_live("Best combinations reach")]
set_para(comb, "Best combinations reach", "Best combination: two adapters added (63.9 balanced); none generalizes")
set_para(comb, "Result:", "Result: no: adding the leg and synthetic adapters gives the best balance (VLMBias 44.3, balanced 63.9), but none goes "
                          "past ~25–29 on the topics it wasn't trained on")
stat = prs.slides[index_of_live("Engineering this week")]
for sh in stat.shapes:
    if sh.has_text_frame and sh.text_frame.paragraphs[0].text.startswith("•  RL:"):
        ps = sh.text_frame.paragraphs
        for p, t in zip(ps, [
                "The GPU box ran out of disk (merged models are ~9 GB each) → tools/free_disk.sh; composed models deleted after their eval",
                "One results summary was cut off mid-write → the re-scorer now rebuilds unreadable summaries from the saved answers",
                "Composed adapters are built on the box from recipes over the trained runs (no uploads)",
                "Local Mac runs throttled (2 threads, lowest priority) after one used too much CPU",
                "Earlier: RL package and reward weights, hidden progress bar, LEACE on CPU, VLMBias id changes → all fixed"]):
            p.runs[0].text = "•  " + t
            for r in p.runs[1:]:
                r.text = ""

# ---- rebuilt: next ---------------------------------------------------------------------------------------------------
old = index_of_live("Next:")
s = new_slide("Next: the remaining controls, then decide the direction", "Next steps",
    notes=("Every training-side idea so far helps only the trained category; the untrained pointing prompt still sets the bar on other topics. "
           "The best balanced model is two adapters added together. Open design question: data that covers the kinds of images VLMBias's other "
           "topics use (drawn graphics: logos, flags, boards, grids), since the synthetic adapter is the only one that moved game boards and logos."))
steps = [("✓", "Strategies, datasets, RL, interventions", "Training helps only the trained category; the prompt is the bar on other topics"),
         ("✓", "Weight space: analysis, local search, adapter sums", "Adapters add (best balanced 63.9) but don't transfer; direct writes fail"),
         ("1", "Untrained baselines on held-out non-leg part edits", "Queued (real-photo sweep): reference for the multi-part results"),
         ("2", "Remaining controls (neutral-mixed, neutral-count, dice-only)", "Stopped by the full disk; rerun after tools/free_disk.sh"),
         ("3", "Data for drawn graphics (to discuss)", "Synthetic data is the only one that moved boards and logos"),
         ("4", "Seeds", "Last")]
for i, (n, name, desc) in enumerate(steps):
    y = Inches(1.7 + i * 0.88)
    c = s.shapes.add_shape(MSO_SHAPE.OVAL, Inches(0.7), y + Inches(0.05), Inches(0.55), Inches(0.55))
    c.fill.solid(); c.fill.fore_color.rgb = GREEN if n == "✓" else (ACC if n in ("1", "2") else MUTED); c.line.fill.background()
    c.text_frame.text = n; p = c.text_frame.paragraphs[0]; p.alignment = PP_ALIGN.CENTER; p.font.size = Pt(16); p.font.bold = True
    p.font.color.rgb = RGBColor(255, 255, 255); p.font.name = FONT
    text(s, Inches(1.5), y, Inches(3.9), Inches(0.85), name, size=16, bold=True)
    text(s, Inches(5.4), y + Inches(0.03), Inches(7.4), Inches(0.8), desc, size=15, color=INK2)
move_last_to(old + 1); delete(old)

# ---- rebuilt tables: story, summary, appendix (read back, extended) -------------------------------------------------
old = index_of_live("How the question evolved")
rows = table_rows(prs.slides[old])
rows = [r for r in rows if not r[0].startswith("Training only the late layers")]
rows += [("Other parts transfer to a held-out part", "No: VLMBias animals 72 vs 79; a threshold shift on photos", "—"),
         ("RL on other parts transfers", "No: same threshold shift; VLMBias slightly worse", "—"),
         ("Fixes share a weight direction / add up", "No shared direction; they add (63.9 balanced), no transfer", "Data for drawn graphics?"),
         ("Training only the late layers fixes it", "Rejected: worse everywhere (originals 62)", "—")]
s = new_slide("How the question evolved: each result set the next step", "The search so far",
    notes="Each row: a hypothesis we tested, what came back, and what it changed. Strategies and datasets are reported in separate sections after this.")
table(s, rows, Inches(0.45), Inches(1.35), Inches(12.4), Inches(5.9), (4.3, 5.2, 2.9), size=9.5, first_bold=False, accent_col=2)
move_last_to(old + 1); delete(old)

old = index_of_live("Summary: hypotheses so far")
rows = table_rows(prs.slides[old])
rows += [("Other parts (or RL on them) transfer to a held-out part", "Rejected: a threshold shift on photos; no VLMBias gain"),
         ("Fixes share a weight direction / can be written directly", "Rejected; adapters add (best balanced 63.9) without transfer")]
s = new_slide("Summary: hypotheses so far", "Takeaways")
table(s, rows, Inches(0.6), Inches(1.4), Inches(12.1), Inches(5.8), (5.8, 6.3), size=11)
move_last_to(old + 1); delete(old)

old = index_of_live("Appendix: all results")
rows = table_rows(prs.slides[old])
pos_rl = next(i for i, r in enumerate(rows) if r[0].startswith("RL from the pointing prompt")) + 1
rows.insert(pos_rl, ["RL from the pointing prompt, non-animal parts", "36.2", "20.5", "78.0", "76.7", "56.5", "68.0", "95.2", "47.1", "base-pointT-grpo-part3-…"])
rows += [["Multi-part edits, animals held out, point lists", "36.2", "22.8", "71.8", "63.2", "49.7", "77.1", "95.9", "43.3", "part3-nonanimal-point"],
         ["Multi-part edits, legs held out, point lists", "37.5", "25.4", "69.4", "65.0", "51.3", "74.6", "96.6", "45.5", "part3-noleg-point"],
         ["Multi-part edits incl. legs, point lists", "44.2", "26.0", "92.3", "68.7", "56.4", "76.7", "97.3", "45.3", "part3-all-point"],
         ["Added: leg edits v2 + synthetic (numbers)", "44.3", "24.8", "96.0", "83.4", "63.9", "69.2", "96.9", "47.4", "composed-legs-plus-synthetic"],
         ["Added: legs L0-23 + synthetic ×1.25 (numbers)", "43.4", "24.6", "93.2", "84.0", "63.7", "75.2", "95.5", "46.5", "composed-legsL0-23-…"],
         ["Added: leg edits v2 + synthetic (point lists)", "39.9", "26.2", "76.2", "68.1", "54.0", "79.5", "88.7", "45.5", "composed-legsP-plus-…"]]
s = new_slide("Appendix: all results", "Appendix",
    notes="Thinking off, greedy decoding, seed 0 for trained models. Run ids in the last column for cross-reference with RESULTS.md.")
table(s, rows, Inches(0.3), Inches(1.2), Inches(12.7), Inches(5.85), (3.6, 0.75, 0.85, 0.75, 0.85, 0.85, 1.15, 0.65, 0.8, 2.45), size=7)
text(s, Inches(0.35), Inches(7.0), Inches(12.6), Inches(0.45), [{"t":
    "Other topics: VLMBias without animals. Originals: unedited images. Balanced: mean of VLMBias and originals. RL rows use the pointing prompt. "
    "'Added': trained adapters added in weight space, no new training.", "size": 8.5, "color": INK2}], size=8.5)
move_last_to(old + 1); delete(old)

print("saved", DECK, D.finalize(DECK), "slides")
