"""Build the 15-minute talk (2026-12-07) as a new file from the status deck: keeps its title, problem and results-appendix
slides, adds the talk slides (with speaker notes), deletes the rest. The status deck itself is not modified.
Charts: tools/deck/charts_talk.py; tables: reports/tricks/tricks.json (tools/tricks_report.py).

    uv run --with python-pptx python tools/deck/build_talk.py
"""
import json
import os
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import deck_lib as D  # noqa: E402
from deck_lib import INK2, B, Inches, new_slide, pic, table, text  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
SRC = Path(os.path.expanduser("~/Documents/research/counterpoint_status_2026-11-10.pptx"))
OUTP = Path(os.path.expanduser("~/Documents/research/counterpoint_talk_2026-12-07.pptx"))
A = Path(os.path.expanduser("~/Documents/research/deck_assets"))
shutil.copy(SRC, OUTP)
prs = D.load(OUTP)
TR = json.loads((ROOT / "reports" / "tricks" / "tricks.json").read_text())["tricks"]


def set_text(slide, starts, new):
    for sh in slide.shapes:
        if sh.has_text_frame and sh.text_frame.text.startswith(starts):
            p = sh.text_frame.paragraphs[0]
            p.runs[0].text = new
            for r in p.runs[1:]:
                r.text = ""
            return
    raise KeyError(starts)


keep = ("Can vision-language models", "VLMs answer the count they expect", "Appendix: all results")
for i, sl in enumerate(prs.slides):
    if not D.title_of(sl).startswith(keep):
        D.delete(i)
set_text(prs.slides[0], "Can vision-language models", "Can a cheap intervention make a vision-language model count what it sees?")
set_text(prs.slides[0], "Status update", "December 7, 2026")
problem = prs.slides[D.index_of_live("VLMs answer the count they expect")]
set_text(problem, "VLMs answer the count they expect", "On edited images, vision-language models report the familiar count")
problem.notes_slide.notes_text_frame.text = (
    "VLMBias edits familiar objects so the usual count is wrong: a horse with five legs, a flag with an extra star. Qwen3.5-4B is 97% "
    "accurate on the unedited originals and 13% on the edited images, and 73% of its answers are the familiar count.")

# ---- approach ------------------------------------------------------------------------------------------------------------
s = new_slide("How we tested it", "Approach",
    notes=("The question is whether something cheap, in the spirit of 'let's think step by step' for language models, grounds the answer in "
           "the image. We count an intervention as working only if it raises accuracy on the edited images without losing accuracy on the "
           "unedited originals; otherwise it is just avoiding the usual number. Every comparison is item by item against the same model."))
text(s, Inches(0.6), Inches(1.6), Inches(12.1), Inches(5.2), [
    B("Model: Qwen3.5-4B, an open vision-language model", size=20, after=14),
    B("Test: VLMBias, 1,992 counting questions on edited images", size=20, after=4),
    {"t": "     546 animals with an extra or a missing leg", "size": 17, "color": INK2, "after": 2},
    {"t": "     1,446 drawn graphics: logos, flags, chess and game boards, grids", "size": 17, "color": INK2, "after": 14},
    B("Control: the same questions on 163 unedited originals. An intervention that only suppresses the usual answer loses accuracy here",
      size=20, after=14),
    B("Interventions: prompts, input edits and decoding changes on the untrained model, and LoRA fine-tuning on counting data that does "
      "not come from VLMBias", size=20)], size=20)

# ---- diagnosis -----------------------------------------------------------------------------------------------------------
s = new_slide("The hidden states encode the true count, but the answer does not use it", "Diagnosis",
    notes=("Before trying fixes we asked whether the model sees the edit at all. A linear probe on the hidden state at the answer position, "
           "trained on half of the VLMBias subjects and tested on the other half, tells three from five legs almost perfectly from layer 10 "
           "to the last layer, while the model's own answer is 0% correct. For the drawn graphics the probe reaches about 57% against 13% for "
           "the model. The control is the same probe trained after shuffling the labels within each topic: it keeps each topic's answer mix but loses the link between image and count, so it sits at chance (50% for the two-way animal question, the common-answer rate for graphics). The information survives to the output; the answer is read out from the familiar count instead. Trying to remove the "
           "familiar count directly (steering, concept erasure, ablating the late MLP layers that attribution points to, refitting the output "
           "layer on other data) did not change the answers. So the question becomes whether a cheap intervention can make the answer use "
           "what the model already encodes."))
pic(s, A / "talk_probe.png", Inches(0.45), Inches(1.5), w=Inches(12.4))
text(s, Inches(0.6), Inches(6.0), Inches(12.2), Inches(1.2), [
    {"t": "Linear probe: trained on half of the VLMBias subjects, tested on the other half. Control: the same probe trained on shuffled "
          "labels. Baseline: the model's own answer (direct prompt).", "size": 14, "color": INK2, "after": 6},
    {"t": "Removing the familiar count from the activations (steering, concept erasure, ablating late MLP layers) did not change the answers.",
     "size": 14, "color": INK2}], size=14)

# ---- prompting -----------------------------------------------------------------------------------------------------------
pt = TR["+pointT"]
s = new_slide("Asking the model to point at each item is the only prompt that helps", "Prompting",
    notes=("Ten prompt variants on the untrained model (the appendix has all 15 with confidence intervals). Reasoning prompts do nothing for "
           "the animals: 'think step by step', thinking mode, describing the image first. Telling the model to ignore what it expects helps "
           "the drawn graphics by 9 points but costs 10 on the originals. Asking it to point at each item, then count, takes the animals from "
           "0 to 79% and flags from 18 to 55%, but lowers chess, game boards and grids and costs 19 points on the originals. The last row "
           "shows why pointing works: when asked to look again after pointing, the model lists the horse's legs by anatomy (front left, front "
           "right, hind left, hind right) and answers 4. Listing positions in the image grounds the count; reasoning about the object does not."))
pic(s, A / "talk_tricks.png", Inches(0.6), Inches(1.45), w=Inches(12.1))
text(s, Inches(0.6), Inches(6.35), Inches(12.2), Inches(0.9), [
    {"t": "Asked to look again after pointing, the model reverts to the familiar count on 82% of the animals it had counted correctly.",
     "size": 15}], size=15)

# ---- fine-tuning: data -----------------------------------------------------------------------------------------------
s = new_slide("Changing the training data helps only the category it covers", "Fine-tuning: data",
    notes=("Same method throughout: LoRA supervised fine-tuning with point-list answers; only the training data changes. Data with animal "
           "legs takes edited animals to 90-92%. Other data helps animals less, and training on other body parts with legs held out reaches "
           "69%, below the untrained pointing prompt. The drawn graphics stay between 22 and 26% for every dataset, about where the untrained "
           "pointing prompt is, and every dataset costs accuracy on the unedited originals. None of the data comes from VLMBias."))
pic(s, A / "talk_train_data.png", Inches(0.45), Inches(1.5), w=Inches(12.4))
text(s, Inches(0.6), Inches(6.2), Inches(12.2), Inches(0.9), [
    {"t": "Drawn graphics stay at 22 to 26% for every dataset; only data containing animal legs moves the animals above the pointing prompt.",
     "size": 15}], size=15)

# ---- fine-tuning: method ---------------------------------------------------------------------------------------------
s = new_slide("Changing the training method does not change the pattern", "Fine-tuning: method",
    notes=("Within each group the training data is fixed and only the method changes. On animal-leg edits, supervised training with point "
           "lists or numbers and reinforcement learning all reach 82-96% on animals and 16-26% on drawn graphics. On other body parts, both "
           "methods stay below the pointing prompt on animals. Merging two supervised adapters adds their strengths without transfer. "
           "Preference training (A-DPO, the one published method with gains on VLMBias) keeps the originals at 92%, the best of any method that "
           "improves animals, but helps the graphics no more than the others. Trained directly on half of the VLMBias animal and logo subjects, "
           "it reaches 94% on unseen species and 35% on unseen logos, while accuracy on the topics it never saw falls by 5 points."))
pic(s, A / "talk_train_method.png", Inches(0.9), Inches(1.45), h=Inches(4.75))
text(s, Inches(0.6), Inches(6.35), Inches(12.2), Inches(0.9), [
    {"t": "Trained on half of the VLMBias animal and logo subjects, preference training reaches 94% on unseen species, while accuracy on "
          "the unseen topics falls by 5 points.", "size": 15}], size=15)

# ---- summary -------------------------------------------------------------------------------------------------------------
s = new_slide("Summary", "Summary",
    notes=("The model encodes the correct count but reads out the familiar one. The only cheap fix is pointing, which works by making the model "
           "list positions in the image, and it helps some categories and hurts others. Fine-tuning fixes the category it is trained on, "
           "including unseen instances, but not other categories. A fix at the readout that does not need data from every category is the "
           "open problem."))
text(s, Inches(0.6), Inches(1.6), Inches(12.1), Inches(5.3), [
    B("The model encodes the correct count; its answer reads out the familiar one instead", size=20, after=16),
    B(f"Pointing at each item is the only cheap fix: animals 0% to {pt['acc_animals']:.0f}%, flags 18% to 55%, at a cost of 19 points on "
      "unedited images", size=20, after=16),
    B("Reasoning prompts, re-checking, hiding the object's identity and subtracting the prior at decoding do not help", size=20, after=16),
    B("Fine-tuning fixes the category it is trained on, including unseen instances, but not other categories", size=20, after=16),
    B("Open question: an intervention at the readout that does not need training data from every category", size=20)], size=20)

# ---- appendix: every variant ---------------------------------------------------------------------------------------------
s = new_slide("Appendix: every prompt, input and decoding variant", "Appendix",
    notes="Untrained model. Differences against the plain question are paired by item with 95% bootstrap intervals; * marks McNemar p < 0.05.")
rows = [("Variant", "Edited animals", "Edited graphics", "Originals", "Graphics vs plain", "Originals vs plain")]
f = lambda v: "" if not v else f"{v['d']:+.1f} [{v['lo']:+.1f}, {v['hi']:+.1f}]" + ("*" if v["p"] < 0.05 else "")
for t, r in TR.items():
    rows.append((r["label"], f"{r['acc_animals']:.1f}", f"{r['acc_other']:.1f}", f"{r['acc_orig']:.1f}",
                 f(r.get("d_other_vs_plain")), f(r.get("d_orig_vs_plain"))))
table(s, rows, Inches(0.4), Inches(1.3), Inches(12.5), Inches(5.9), (3.9, 1.2, 1.2, 1.0, 2.6, 2.6), size=10)

lst = prs.slides._sldIdLst
app = D.index_of_live("Appendix: all results")
el = lst[app]; lst.remove(el); lst.append(el)
print("saved", OUTP, D.finalize(OUTP), "slides")
