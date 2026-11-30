"""Progress chart and log for the local weight-editing search (autoresearch style): every experiment in order, its
score, a running-best step line, kept changes labelled, guardrail failures marked.

Score: dev VLMBias OTHER topics accuracy (the categories no leg fix reached: the generalization target).
Guardrail: dev unedited originals within 5 points of the untrained model; otherwise the run is invalid however it scores.
Kept: valid and at least 2.5 points (3 items) above every earlier valid run (noise is ~ +-3 points at n = 120).

    python3 tools/weights/progress.py      -> reports/weights/local_progress.png, reports/weights/LOCAL_LOG.md
Notes per experiment (hypothesis / why) come from the run's "note" field or reports/weights/local_notes.json.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

W = Path(__file__).resolve().parents[2] / "reports" / "weights"
SCORE, GUARD, TOL, MIN_GAIN = "dev_other", "dev_originals", 5.0, 2.5


def main():
    allruns = [json.loads(l) for l in (W / "local_lab.jsonl").read_text().splitlines() if l.strip()]
    runs = [r for r in allruns if not r["label"].startswith("TEST")]  # held-back test half: reported separately
    tests = [r for r in allruns if r["label"].startswith("TEST")]
    notes = json.loads((W / "local_notes.json").read_text()) if (W / "local_notes.json").exists() else {}
    base = next(r for r in runs if r["label"] == "base")["results"]
    floor = base[GUARD]["acc"] - TOL
    best, rows = -1.0, []
    for i, r in enumerate(runs, 1):
        res = r["results"]
        s, g = res[SCORE]["acc"], res[GUARD]["acc"]
        if g < floor:
            status = "invalid"
        elif best < 0 or s >= best + MIN_GAIN:  # >= 3 items better: smaller gains are within noise (n = 120)
            status, best = "keep", s
        else:
            status = "discard"
        rows.append({"i": i, "label": r["label"], "note": r.get("note") or notes.get(r["label"], ""), "score": s, "guard": g,
                     "best": best if best >= 0 else None, "status": status, "res": res})

    fig, (ax, ax2) = plt.subplots(2, 1, figsize=(14, 7.5), sharex=True, gridspec_kw={"height_ratios": [3, 1.2]})
    xs = [r["i"] for r in rows]
    for st, kw in (("discard", dict(color="#b9b8b3", s=28, zorder=3)), ("invalid", dict(color="#e0a090", marker="x", s=36, zorder=3)),
                   ("keep", dict(color="#1baf7a", s=60, zorder=4, edgecolor="#0b0b0b", linewidth=0.6))):
        pts = [r for r in rows if r["status"] == st]
        ax.scatter([r["i"] for r in pts], [r["score"] for r in pts], label={"discard": "discarded", "invalid": "originals broke (guardrail)",
                                                                           "keep": "kept (new best)"}[st], **kw)
    ax.step(xs, [r["best"] for r in rows], where="post", color="#1baf7a", lw=1.8, zorder=2, label="best so far")
    for r in rows:
        if r["status"] == "keep":
            ax.annotate(r["label"], (r["i"], r["score"]), xytext=(4, 6), textcoords="offset points", fontsize=8, rotation=20, color="#0b0b0b")
    ax.axhline(base[SCORE]["acc"], color="#eb6834", ls="--", lw=1, label="untrained model")
    ax.set_ylabel("dev VLMBias other topics (%)"); ax.legend(frameon=False, fontsize=9, loc="upper left")
    ax.set_title("Local weight-editing search (Qwen3.5-4B, forced direct answer, proxy sets)", loc="left")
    ax.yaxis.grid(True, color="#e4e3df")
    ax2.plot(xs, [r["guard"] for r in rows], "-o", ms=3, color="#104281", label="dev originals")
    ax2.plot(xs, [r["res"]["dev_animals"]["acc"] for r in rows], "-o", ms=3, color="#6250d6", alpha=0.7, label="dev animals")
    ax2.axhline(floor, color="#eb6834", ls=":", lw=1, label="guardrail (untrained originals - 5)")
    ax2.set_ylabel("%"); ax2.set_xlabel("experiment #"); ax2.legend(frameon=False, fontsize=8, ncol=3, loc="lower left")
    ax2.yaxis.grid(True, color="#e4e3df"); ax2.set_ylim(0, 105)
    from matplotlib.ticker import MaxNLocator
    for a in (ax, ax2):
        a.spines[["top", "right"]].set_visible(False); a.xaxis.set_major_locator(MaxNLocator(integer=True))
    fig.tight_layout(); fig.savefig(W / "local_progress.png", dpi=150); plt.close(fig)

    g = lambda r, k: (f"{r['res'][k]['acc']:.1f}" if k in r["res"] else "–")
    m = lambda r, k: (f"{r['res'][k]['margin']:+.2f}" if k in r["res"] and r["res"][k].get("margin") is not None else "–")
    lines = ["# Local weight-editing search: log", "",
             f"Score: dev VLMBias other topics (n = {base[SCORE]['n']}). Guardrail: dev originals >= {floor:.1f} "
             f"(untrained {base[GUARD]['acc']:.1f} - {TOL:.0f}). Kept = valid and >= {MIN_GAIN} points above the best so far. Margin m = logit(true) - logit(familiar) on edited items.",
             "Chart: `local_progress.png`. Forced direct answer, Qwen3.5-4B on MPS, proxy sets (dev half of VLMBias by subject).", "",
             "| # | experiment | other (m) | animals (m) | originals | non-leg parts | visible legs | status | note |",
             "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['i']} | {r['label']} | {g(r, 'dev_other')} ({m(r, 'dev_other')}) | {g(r, 'dev_animals')} ({m(r, 'dev_animals')}) | "
                     f"{g(r, 'dev_originals')} | {g(r, 'ctrl_nonleg_parts')} | {g(r, 'ctrl_visible_legs')} | {r['status']} | {r['note']} |")
    if tests:
        lines += ["", "## Held-back test half (subjects never used in the search)", "",
                  "| run | other (m) | animals (m) | originals |", "|---|---|---|---|"]
        for r in ({"label": t["label"], "res": t["results"]} for t in tests):
            lines.append(f"| {r['label'][6:]} | {g(r, 'test_other')} ({m(r, 'test_other')}) | {g(r, 'test_animals')} ({m(r, 'test_animals')}) | "
                         f"{g(r, 'test_originals')} |")
    (W / "LOCAL_LOG.md").write_text("\n".join(lines) + "\n")
    print(f"{len(rows)} experiments; best valid score {best:.1f} (untrained {base[SCORE]['acc']:.1f}); wrote {W}/local_progress.png, LOCAL_LOG.md")


if __name__ == "__main__":
    main()
