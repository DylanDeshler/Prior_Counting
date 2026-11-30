"""Update the status deck in place (2026-11-24, evening): RL from the pointing prompt, the revised count-probe claim plus
the in-distribution probe, the inference-time interventions, and rebuilt story / next / summary / appendix slides.
Charts: tools/deck/charts_v4.py (run first). Back up the deck before running.

    uv run --with python-pptx python tools/deck/update_v4.py
"""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import deck_lib as D  # noqa: E402
from deck_lib import (ACC, GREEN, INK2, MUTED, ORANGE, B, Inches, MSO_SHAPE, PP_ALIGN, Pt, RGBColor, FONT,  # noqa: E402
                      delete, index_of_live, move_last_to, new_slide, pic, table, text, verdict)

DECK = Path(os.path.expanduser("~/Documents/research/counterpoint_status_2026-11-10.pptx"))
A = Path(os.path.expanduser("~/Documents/research/deck_assets"))
prs = D.load(DECK)


def set_para(slide, starts, new):
    """Replace the text of the paragraph that starts with `starts` (keeps the first run's formatting)."""
    for sh in slide.shapes:
        if not sh.has_text_frame:
            continue
        for p in sh.text_frame.paragraphs:
            if p.text.startswith(starts):
                p.runs[0].text = new
                for r in p.runs[1:]:
                    r.text = ""
                return
    raise KeyError(starts)


def set_bullets(slide, first_starts, bullets):
    """Rewrite the text box whose first paragraph starts with `first_starts` as a list of '•  ' bullets."""
    for sh in slide.shapes:
        if sh.has_text_frame and sh.text_frame.paragraphs[0].text.startswith(first_starts):
            ps = sh.text_frame.paragraphs
            tmpl = ps[0]
            for p in list(ps[1:]):
                p._p.getparent().remove(p._p)
            tmpl.runs[0].text = "•  " + bullets[0]
            for b in bullets[1:]:
                new = sh.text_frame.add_paragraph()
                r = new.add_run(); r.text = "•  " + b
                f0 = tmpl.runs[0].font
                r.font.name, r.font.size, r.font.color.rgb = f0.name, f0.size, f0.color.rgb
                new.space_after = tmpl.space_after
            return
    raise KeyError(first_starts)


# ---- title slide date ---------------------------------------------------------------------------------------------
set_para(prs.slides[0], "Status update", "Status update  ·  November 24, 2026  ·  Qwen3.5-4B")

# ---- STRATEGIES: RL (after the late-layers slide) -----------------------------------------------------------------
s = new_slide("RL improves counting, not the bias", "Strategies · RL (GRPO) vs the untrained model, same pointing prompt",
    notes=("GRPO from the untrained model with the pointing prompt, on animal-leg edits v2: 200 steps x 8 prompts x 8 sampled answers. Rewards: "
           "correct total (weight 1.0), points on the real legs (0.2), list length equals the stated total (0.1); a first try with equal count and "
           "point weights was stopped at step 30 because point accuracy rose three times faster than count accuracy. All comparisons are paired on "
           "the same items against the untrained model with the same prompt. VLMBias animals +3.7 (p = 0.03), other topics unchanged, originals "
           "+4 (borderline). On held-out real photos with a leg removed the model got worse (26 to 15%, '4' answers 57 to 78%), with a leg added "
           "unchanged. Ordinary counting improved: synthetic families +11 to +12, real-photo objects +2. RL learned 'more legs' from the add-heavy "
           "training data (two added-leg edits per removal), not 'look before answering'."))
verdict(s, "rewarding correct totals (and points on the real parts) makes the model override its prior, beyond the trained examples",
        "rejected: better at ordinary counting (+11 synthetic, +2 real photos); animals +4, other topics 0, removed legs worse (26 → 15%)",
        nxt="held-out-part data with as many removals as additions (v3), SFT and RL")
pic(s, A / "s_rl.png", Inches(0.45), Inches(2.45), w=Inches(12.4))
move_last_to(index_of_live("Training only the late layers") + 1)

# ---- DIAGNOSIS: revise the count-probe slide, then the in-distribution probe --------------------------------------
probe = prs.slides[index_of_live("The true count is formed, then overwritten")]
set_para(probe, "The true count is formed, then overwritten", "Probes trained off VLMBias: true count mid-depth, familiar at the end")
set_para(probe, "Result:", "Result: rejected for animals (the image tokens hold it, 94%); the late 'familiar' reading is revised on the next "
                           "slide: this probe fails the originals check")
set_para(probe, "Probes trained on leg edits", "Probes trained on leg edits + synthetic pairs only (never VLMBias). Held-out probe accuracy "
                                               "0.52–0.71; animals only. Answering from this probe (layer 22): originals 32%, so it reads 'edited', not the count.")
probe.notes_slide.notes_text_frame.text += (" REVISED 2026-11-24: answering from this kind of probe fails the shortcut check (unedited originals "
                                            "read 4 only 32% of the time), and a probe trained on VLMBias itself (next slide) still reads the true "
                                            "count at the last layer. 'Overwritten' was wrong: the true count is out-voted at the readout, not erased.")
pos = index_of_live("Probes trained off VLMBias") + 1
s = new_slide("The true count is still there at the last layer", "Diagnosis · count probe trained in distribution (held-out VLMBias subjects)",
    notes=("A linear probe on the answer-position state, trained on half of the VLMBias subjects and tested on the other half (267 subjects; "
           "972 / 874 items), untrained model, direct answer. Controls: majority label per topic, and a probe trained on labels shuffled within "
           "topic. Edited animals: 3 vs 5 legs, balanced accuracy 99-100% from layer 10 to 26 and 94% at the final state; the model itself answers "
           "0%. Unedited animals: the probe reads 4 on 98-100% at layers 16-22, so unlike the off-distribution probe it passes the originals "
           "check. Other topics: 57% at layers 22-24 against 43% for the majority label and 13% for the model. Caveats: the probe could key on "
           "how VLMBias renders an added vs a removed leg rather than on counting (both still carry the true count), and it needs VLMBias labels, "
           "so it is a diagnostic, not a fix."))
verdict(s, "the true count is lost before the answer (perception or aggregation fails)",
        "rejected for animals: 3 vs 5 legs reads at 99–100% from layer 10 and 94% at the last layer, while the model answers 0%",
        nxt="the answer ignores information the model has; other topics only partly (57% vs 43% majority)")
pic(s, A / "d_iid_probe.png", Inches(0.35), Inches(2.5), w=Inches(12.6))
text(s, Inches(0.6), Inches(6.45), Inches(12.2), Inches(0.6), [{"t":
    "Caveat: may key on how VLMBias renders an added vs a removed leg; needs VLMBias labels, so a diagnostic, not a fix.", "size": 12, "color": INK2}], size=12)
move_last_to(pos)

# ---- DIAGNOSIS: interventions (after the causal-tests slide) -------------------------------------------------------
s = new_slide("Erasing the prior or removing the late MLPs changes nothing", "Diagnosis · inference-time interventions (untrained model, direct answer)",
    notes=("LEACE erasure removes every linear trace of the familiar count (11 classes, rank 10) from the text-position states at one layer (12, 16, "
           "20 or 24) or all four; it was fit on 1,200 synthetic and leg counterfactuals where familiar and true differ. Animals stay at 0-0.8% and "
           "other topics at 8-13%; with all four layers the familiar answer drops only from 97 to 86% on animals. Scaling the MLPs of layers 27-30 "
           "(where attribution says the familiar count is written) down to zero also changes nothing (animals 0-0.3%, familiar 97-99%), while the "
           "controls barely move. Attribution is not necessity: other components produce the same answer. The erasure's own decodability check "
           "was void (held-out split not shuffled); the behavioral null stands, but the eraser was fit off VLMBias and may not transfer."))
verdict(s, "the prior travels in one linear direction mid-depth, or is produced by the late MLPs that attribution points to",
        "rejected: erasing it (layers 12–24) or zeroing MLPs 27–30 leaves animals at 0–1% and other topics at 8–13%",
        nxt="the familiar answer is produced redundantly; no single layer, direction or block carries it")
pic(s, A / "d_interv.png", Inches(0.4), Inches(2.5), w=Inches(12.5))
text(s, Inches(0.6), Inches(6.45), Inches(12.2), Inches(0.6), [{"t":
    "Controls barely move (real-photo counting 42 → 34 only with the MLPs at zero). The eraser was fit off VLMBias.", "size": 12, "color": INK2}], size=12)
move_last_to(index_of_live("Removing the culprits only weakens") + 1)

# ---- COMBINED, STATUS, DISCUSSION: narrative edits ----------------------------------------------------------------
comb = prs.slides[index_of_live("Best combinations reach")]
set_para(comb, "Result:", "Result: no: the best options reach ~61 balanced by different routes (RL from the pointing prompt too: 61.7), and "
                          "none goes past ~27–29 on the topics it wasn't trained on")
stat = prs.slides[index_of_live("Engineering this week")]
set_bullets(stat, "•  Machine froze twice", [
    "RL: ms-swift's GRPO needed a package the SFT install lacks → installed automatically; equal count/point rewards caught at step 30 → count-heavy",
    "RL looked hung: an output filter hid the progress bar (it ran at ~40 s/step) → removed; vLLM rollouts added in a separate env",
    "LEACE fitting stalled on the CPU (float64, 4 cores) → GPU",
    "The newer VLMBias export renamed every item → paired by content; counting items and originals identical",
    "Earlier: two machine freezes (builds + eval together), a silent vLLM upgrade, a parser miss → fixed, re-scored"])
disc = prs.slides[index_of_live("Decisions and open questions")]
set_para(disc, "•  For animals the count is overwritten", "•  The true count is still decodable at the last layer, yet the answer ignores it "
                                                       "and the prior is produced redundantly: what objective makes the readout use it beyond one category?")

# ---- rebuilt: story, next, summary, appendix ---------------------------------------------------------------------
old = index_of_live("How the question evolved")
s = new_slide("How the question evolved: each result set the next step", "The search so far",
    notes="Each row: a hypothesis we tested, what came back, and what it changed. Strategies and datasets are reported in separate sections after this.")
rows = [("Question / hypothesis", "Result", "What it changed"),
        ("Does the model have a count prior?", "Yes: 12.7% on edited images vs 96.9% on originals", "Look for a fix"),
        ("Prompting it to point breaks the prior", "Partly: 39%, at −18 on originals", "Pointing is the bar to beat"),
        ("Instructions alone are enough", "No: animals stay at 0–1%", "Only pointing unlocks counting"),
        ("Synthetic conflict pairs transfer", "Synthetic yes (89%); VLMBias no (28%); neutral images do as well", "Try real photos"),
        ("Real-photo object counts transfer", "Real photos +21; VLMBias no (30%)", "VLMBias counts parts: animal legs"),
        ("Real animal-leg edits transfer", "v1 ties prompting, worse on animals", "Diagnose the data"),
        ("The leg data was badly mixed", "v2: animals 90.5 vs 78.8; other topics no gain", "Ask where the count is lost"),
        ("Mixed point/number training distills pointing", "No: direct answers stay at number level", "Pointing must happen at answer time"),
        ("The model can't see the edited part", "Rejected: every leg decodable from image tokens", "Count probes"),
        ("The true count is lost before the answer", "Rejected (animals): readable from layer 10 to the last layer", "Why the answer ignores it"),
        ("Late layers read the subject words", "Rejected: late MLPs (27–30) push the familiar count", "Ablation, steering, erasure"),
        ("One direction / a few blocks hold the prior", "No: steering breaks answers; erasing or zeroing MLPs changes nothing", "RL; better data"),
        ("RL on correct totals makes it override", "No: counting better (+11 synthetic); bias unchanged", "Held-out-part data (v3)"),
        ("Training only the late layers fixes it", "Rejected: worse everywhere (originals 62)", "—")]
table(s, rows, D.Inches(0.5), D.Inches(1.4), D.Inches(12.3), D.Inches(5.75), (4.3, 5.1, 2.9), size=10.5, first_bold=False, accent_col=2)
move_last_to(old + 1); delete(old)

old = index_of_live("Next:")
s = new_slide("Next: held-out parts, then the readout", "Next steps",
    notes=("Running: SFT on multi-part edits (wheels, wings, arms, ears) with animal legs held out, then RL on the non-animal parts. v3 has about as "
           "many removals as additions, which also tests whether RL's 'more legs' shift came from the add-heavy leg data. The in-distribution probe "
           "says the information is present at the answer position; the open design question is an objective that makes the readout use it on "
           "categories the model was not trained on."))
steps = [("✓", "Strategies, datasets, prompts, distillation, steering", "Pointing at answer time is the lever; training helps only the trained category"),
         ("✓", "Diagnosis and interventions", "True count readable to the last layer; prior produced redundantly"),
         ("✓", "RL from the pointing prompt", "Better ordinary counting; no bias override; removed legs worse"),
         ("1", "Multi-part data, animal legs held out (running)", "SFT arms (no animals / no legs / all) and RL on non-animal parts"),
         ("2", "An objective aimed at the readout (to discuss)", "The count is present; what makes the answer use it beyond one category?"),
         ("3", "Erasure check rerun, then seeds", "Decodability check fixed (split now shuffled); seeds last")]
for i, (n, name, desc) in enumerate(steps):
    y = D.Inches(1.7 + i * 0.88)
    c = s.shapes.add_shape(MSO_SHAPE.OVAL, D.Inches(0.7), y + D.Inches(0.05), D.Inches(0.55), D.Inches(0.55))
    c.fill.solid(); c.fill.fore_color.rgb = GREEN if n == "✓" else (ACC if n in ("1", "2") else MUTED); c.line.fill.background()
    c.text_frame.text = n; p = c.text_frame.paragraphs[0]; p.alignment = PP_ALIGN.CENTER; p.font.size = Pt(16); p.font.bold = True
    p.font.color.rgb = RGBColor(255, 255, 255); p.font.name = FONT
    text(s, D.Inches(1.5), y, D.Inches(3.9), D.Inches(0.85), name, size=16, bold=True)
    text(s, D.Inches(5.4), y + D.Inches(0.03), D.Inches(7.4), D.Inches(0.8), desc, size=15, color=INK2)
move_last_to(old + 1); delete(old)

old = index_of_live("Summary: hypotheses so far")
s = new_slide("Summary: hypotheses so far", "Takeaways")
rows = [("Hypothesis", "Verdict"),
        ("The model has a strong count prior", "Supported: 12.7% on edited vs 96.9% on originals"),
        ("Prompting it to point breaks the prior", "Partly: 39%, at −18 on originals; the bar to beat"),
        ("Instructions alone are enough", "Rejected: animals stay at 0–1%"),
        ("Point-list training beats number training", "Mixed: numbers learn the data, points add a little transfer"),
        ("Mixed point/number training distills pointing", "Rejected: direct answers stay at number-training level"),
        ("Conflict pairs matter (vs neutral images)", "No (synthetic): neutral images do as well"),
        ("Some training dataset transfers beyond its category", "Not yet: best gain is in-category (animals 90.5)"),
        ("RL on correct totals makes the model override", "Rejected: better ordinary counting, bias unchanged"),
        ("Training only the late layers works better", "Rejected: worse on every measure"),
        ("The model can't see the part / loses the count", "Rejected (animals): readable to the last layer; the answer ignores it"),
        ("Late layers read the subject words to recall the prior", "Rejected: late MLPs push it; late attention is on the template"),
        ("A direction or a few blocks hold the prior", "Rejected: steering breaks answers; erasure and MLP removal do nothing")]
table(s, rows, D.Inches(0.6), D.Inches(1.45), D.Inches(12.1), D.Inches(5.6), (5.8, 6.3), size=12)
move_last_to(old + 1); delete(old)

old = index_of_live("Appendix: all results")
s = new_slide("Appendix: all results", "Appendix",
    notes="Thinking off, greedy decoding, seed 0 for trained models. Run ids in the last column for cross-reference with RESULTS.md.")
hdr = ["Model", "VLMBias", "Other topics", "Animals", "Originals", "Balanced", "Synth. held-out (edited)", "Color", "Real photos", "Run id"]
data = [["No training, plain prompt", 12.7, 17.4, 0.0, 96.9, 54.8, 47.3, 95.2, 37.7, "Qwen3.5-4B"],
        ["No training, direct-answer prompt", 9.0, 12.4, 0.0, 95.1, 52.1, 52.4, 95.2, 37.2, "+direct"],
        ["No training, de-bias prompt", 19.5, 26.3, 1.3, 87.1, 53.3, "–", "–", "–", "+debias"],
        ["No training, pointing prompt", 39.0, 24.0, 78.8, 79.1, 59.1, 61.1, 95.2, 47.1, "+pointT"],
        ["No training, pointing + de-bias prompt", 40.2, 27.2, 74.5, 81.6, 60.9, "–", "–", "–", "+pointDebias"],
        ["RL from the pointing prompt, leg edits v2", 39.9, 23.9, 82.2, 83.4, 61.7, 69.8, 95.2, 48.5, "base-pointT-grpo"],
        ["Synthetic conflict pairs, numbers", 20.6, 23.6, 12.6, 92.0, 56.3, 75.7, 95.2, 45.6, "conflict-count"],
        ["Synthetic pairs, images grayed (control)", 9.8, 13.5, 0.0, 86.5, 48.1, 45.6, 93.1, 44.3, "conflict-blind"],
        ["Synthetic conflict pairs, point lists", 28.4, 23.9, 40.5, 72.4, 50.4, 88.7, 82.1, 44.4, "conflict-point"],
        ["Synthetic conflict pairs, mixed", 19.9, 23.7, 9.9, 85.3, 52.6, 73.4, 91.8, 37.3, "conflict-mixed"],
        ["Synthetic conflict pairs, mixed + pointing prompt", 34.9, 27.5, 54.4, 74.8, 54.9, "–", "–", "–", "conflict-mixed+pointT"],
        ["Synthetic neutral images, point lists", 32.1, 25.6, 49.5, 65.0, 48.6, 80.0, 85.9, 42.1, "neutral-point"],
        ["Real-photo objects, numbers", 16.1, 16.5, 14.8, 82.2, 49.1, 42.8, 94.8, 68.2, "real-count"],
        ["Real-photo objects, mixed", 17.0, 15.2, 21.8, 79.1, 48.1, 33.9, 91.4, 67.6, "real-mixed"],
        ["Real-photo objects, point lists", 30.4, 22.5, 51.1, 71.8, 51.1, 62.2, 91.8, 68.5, "real-point"],
        ["Natural animal legs, point lists", 21.4, 26.1, 9.0, 80.4, 50.9, 74.3, 59.8, 41.4, "part-neutral-point"],
        ["Animal-leg edits v1, numbers", 30.1, 15.8, 67.8, 92.0, 61.0, 55.6, 94.5, 49.8, "part-conflict-count"],
        ["Animal-leg edits v1, point lists", 38.8, 29.5, 63.2, 78.5, 58.6, 78.7, 37.5, 47.8, "part-conflict-point"],
        ["Animal-leg edits v1, point lists + de-bias prompt", 40.5, 28.8, 71.2, 79.8, 60.1, "–", "–", "–", "part-conflict-point+debias"],
        ["Animal-leg edits v2, numbers", 38.4, 16.4, 96.5, 86.5, 62.4, 57.2, 97.9, 45.6, "part2-conflict-count"],
        ["Animal-leg edits v2, point lists", 43.9, 26.3, 90.5, 78.5, 61.2, 69.8, 96.9, 48.2, "part2-conflict-point"],
        ["Animal-leg edits v2, point lists, layers 16–31 only", 37.7, 20.7, 82.6, 62.0, 49.8, 68.8, 96.2, 45.9, "part2-...-L16-31"]]
table(s, [hdr] + data, D.Inches(0.35), D.Inches(1.3), D.Inches(12.6), D.Inches(5.6), (3.5, 0.8, 0.9, 0.8, 0.85, 0.85, 1.2, 0.7, 0.8, 2.2), size=8.5)
text(s, D.Inches(0.35), D.Inches(6.95), D.Inches(12.6), D.Inches(0.5), [{"t":
    "Other topics: VLMBias without animals. Originals: unedited images (guardrail). Balanced: mean of VLMBias and originals. Mixed: half point lists, "
    "half numbers. Real photos: unaudited LVIS labels. RL is evaluated with the pointing prompt.", "size": 9, "color": INK2}], size=9)
move_last_to(old + 1); delete(old)

print("saved", DECK, D.finalize(DECK), "slides")
