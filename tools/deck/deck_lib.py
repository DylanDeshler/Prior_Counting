"""Slide helpers shared by the deck update scripts (same look as the original builder). Call load(path) first."""
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN  # noqa: F401
from pptx.util import Emu, Inches, Pt

prs = None
BLANK = None


def load(path):
    global prs, BLANK
    prs = Presentation(path); BLANK = prs.slide_layouts[6]
    return prs


INK, INK2, MUTED, ACC, LIGHT = (RGBColor(0x0b, 0x0b, 0x0b), RGBColor(0x52, 0x51, 0x4e), RGBColor(0x8a, 0x89, 0x84),
                                RGBColor(0x2a, 0x78, 0xd6), RGBColor(0xf3, 0xf2, 0xee))
ORANGE, GREEN = RGBColor(0xeb, 0x68, 0x34), RGBColor(0x1b, 0xaf, 0x7a)
FONT = "Arial"



# ---- helpers (same look as the original builder) ----------------------------------------------------------------
def text(s, x, y, w, h, paras, size=16, color=INK, bold=False):
    tb = s.shapes.add_textbox(x, y, w, h); tf = tb.text_frame; tf.word_wrap = True
    for i, p in enumerate(paras if isinstance(paras, list) else [paras]):
        p = {"t": p} if isinstance(p, str) else p
        para = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        r = para.add_run(); r.text = ("•  " if p.get("bullet") else "") + p["t"]
        r.font.name = FONT; r.font.size = Pt(p.get("size", size)); r.font.bold = p.get("bold", bold)
        r.font.color.rgb = p.get("color", color); para.space_after = Pt(p.get("after", 6))
    return tb


def B(t, **k):
    return {"t": t, "bullet": True, **k}


def new_slide(title, kicker, notes=""):
    s = prs.slides.add_slide(BLANK)
    text(s, Inches(0.6), Inches(0.35), Inches(12), Inches(0.4), kicker.upper(), size=13, color=ACC, bold=True)
    text(s, Inches(0.6), Inches(0.65), Inches(12.1), Inches(1.0), title, size=28, bold=True)
    s.notes_slide.notes_text_frame.text = notes
    pn = text(s, Inches(12.2), Inches(7.0), Inches(0.9), Inches(0.35), "0", size=11, color=MUTED)
    pn.text_frame.paragraphs[0].alignment = PP_ALIGN.RIGHT
    return s


def verdict(s, hyp, res, nxt=None, y=Inches(1.45)):
    r = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.6), y, Inches(12.1), Inches(0.62 if not nxt else 0.9))
    r.fill.solid(); r.fill.fore_color.rgb = LIGHT; r.line.fill.background(); r.adjustments[0] = 0.06
    lines = [{"t": "Hypothesis: " + hyp, "size": 13, "color": INK2, "after": 2}, {"t": "Result: " + res, "size": 13, "bold": True, "after": 2}]
    if nxt:
        lines.append({"t": "Led to: " + nxt, "size": 13, "color": ACC})
    text(s, Inches(0.8), y + Inches(0.04), Inches(11.8), Inches(0.9), lines, size=13)


def pic(s, path, x, y, w=None, h=None):
    return s.shapes.add_picture(str(path), x, y, width=w, height=h)


def table(s, rows, x, y, w, h, widths, size=12, first_bold=True, accent_col=None):
    t = s.shapes.add_table(len(rows), len(rows[0]), x, y, w, h).table
    for c, wd in enumerate(widths):
        t.columns[c].width = Inches(wd)
    for r_, row in enumerate(rows):
        t.rows[r_].height = Emu(int(h / len(rows)))
        for c, v in enumerate(row):
            cell = t.cell(r_, c); cell.text = str(v)
            cell.margin_top = cell.margin_bottom = Emu(20000)
            p = cell.text_frame.paragraphs[0]; p.font.name = FONT; p.font.size = Pt(size)
            p.font.bold = (r_ == 0 or (first_bold and c == 0))
            p.font.color.rgb = ACC if (accent_col is not None and c == accent_col and r_) else INK
            cell.fill.solid(); cell.fill.fore_color.rgb = LIGHT if r_ == 0 else RGBColor(255, 255, 255)
    return t


def title_of(slide):
    texts = [sh.text_frame.text for sh in slide.shapes if sh.has_text_frame and sh.text_frame.text.strip()]
    return texts[1] if len(texts) > 1 else (texts[0] if texts else "")


def index_of(title_start):
    for i, sl in enumerate(prs.slides):
        if title_of(sl).startswith(title_start):
            return i
    raise KeyError(title_start)


def move_last_to(idx):
    lst = prs.slides._sldIdLst
    el = lst[-1]; lst.remove(el); lst.insert(idx, el)


PENDING_DELETE = []


def delete(idx):
    """Mark a slide for deletion. Deletion happens after all new slides exist: deleting first made python-pptx reuse
    an existing slide's part name for a new slide (duplicate zip entries, blank slides)."""
    PENDING_DELETE.append(prs.slides._sldIdLst[idx])


def index_of_live(title_start):
    for i, sl in enumerate(prs.slides):
        if prs.slides._sldIdLst[i] in PENDING_DELETE:
            continue
        if title_of(sl).startswith(title_start):
            return i
    raise KeyError(title_start)


def finalize(path):
    """Drop slides marked for deletion, renumber, save."""
    lst = prs.slides._sldIdLst
    for el in PENDING_DELETE:
        prs.part.drop_rel(el.rId); lst.remove(el)
    for i, sl in enumerate(prs.slides, start=1):
        for sh in sl.shapes:
            if sh.has_text_frame and sh.text_frame.text.strip().isdigit() and sh.left > Inches(11.5) and sh.top > Inches(6.8):
                runs = sh.text_frame.paragraphs[0].runs
                if runs:
                    runs[0].text = str(i)
    prs.save(path)
    return len(prs.slides)
