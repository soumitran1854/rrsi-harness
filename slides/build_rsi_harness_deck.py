"""Builds the 4-slide "RSI harness improvement" deck.

Run with the isolated slide environment:
  .ppt-env/bin/python slides/build_rsi_harness_deck.py
"""

from __future__ import annotations

from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.dml import MSO_LINE_DASH_STYLE
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Inches, Pt

OUT = Path(__file__).resolve().parent / "RSI_Harness_Improvement.pptx"
FONT = "Arial"

BG = RGBColor(0xF1, 0xF3, 0xF6)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
TEXT = RGBColor(0x20, 0x21, 0x24)
MUTED = RGBColor(0x5F, 0x63, 0x68)
BORDER = RGBColor(0xDA, 0xDC, 0xE0)
LINE = RGBColor(0x9A, 0xA0, 0xA6)
BLUE = RGBColor(0x1A, 0x73, 0xE8)
BLUE_DARK = RGBColor(0x17, 0x4E, 0xA6)
BLUE_TINT = RGBColor(0xE8, 0xF0, 0xFE)
GREEN = RGBColor(0x18, 0x80, 0x38)
GREEN_TINT = RGBColor(0xE6, 0xF4, 0xEA)
AMBER = RGBColor(0xB0, 0x60, 0x00)
AMBER_TINT = RGBColor(0xFE, 0xF7, 0xE0)
RED = RGBColor(0xC5, 0x22, 0x1F)
RED_TINT = RGBColor(0xFC, 0xE8, 0xE6)

TOTAL_SLIDES = 4


# ---------------------------------------------------------------------------
# Drawing helpers
# ---------------------------------------------------------------------------
def rounded(slide, x, y, w, h, fill, border=None, radius=0.12, dashed=False):
  shp = slide.shapes.add_shape(
      MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h)
  )
  shp.adjustments[0] = min(0.5, radius / min(w, h))
  if fill is None:
    shp.fill.background()
  else:
    shp.fill.solid()
    shp.fill.fore_color.rgb = fill
  if border is None:
    shp.line.fill.background()
  else:
    shp.line.color.rgb = border
    shp.line.width = Pt(1.25 if dashed else 0.75)
    if dashed:
      shp.line.dash_style = MSO_LINE_DASH_STYLE.DASH
  shp.shadow.inherit = False
  shp.text_frame.text = ""
  return shp


def oval(slide, x, y, d, fill, label="", color=WHITE, size=12):
  shp = slide.shapes.add_shape(
      MSO_SHAPE.OVAL, Inches(x), Inches(y), Inches(d), Inches(d)
  )
  shp.fill.solid()
  shp.fill.fore_color.rgb = fill
  shp.line.fill.background()
  shp.shadow.inherit = False
  tf = shp.text_frame
  for side in ("margin_left", "margin_right", "margin_top", "margin_bottom"):
    setattr(tf, side, 0)
  tf.vertical_anchor = MSO_ANCHOR.MIDDLE
  p = tf.paragraphs[0]
  p.alignment = PP_ALIGN.CENTER
  r = p.add_run()
  r.text = label
  _style(r.font, size, color, True)
  return shp


def _style(font, size, color, bold=False, italic=False):
  font.name = FONT
  font.size = Pt(size)
  font.color.rgb = color
  font.bold = bold
  font.italic = italic


def text(
    slide,
    x,
    y,
    w,
    h,
    paras,
    size=14,
    color=TEXT,
    bold=False,
    align=PP_ALIGN.LEFT,
    anchor=MSO_ANCHOR.TOP,
    space_after=0,
    line_spacing=None,
    margin=0.0,
    fill=None,
    name=None,
):
  """Adds a text box. `paras` is a list; each item is a str or a list of runs.

  A run is `(text, opts)` where opts may set size, color, bold, italic.
  A paragraph may also be a dict: {"runs": [...], "bullet": True, ...overrides}.
  """
  tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
  if name:
    tb.name = name
  tf = tb.text_frame
  tf.word_wrap = True
  m = Inches(margin)
  tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = m
  tf.vertical_anchor = anchor
  if isinstance(paras, str):
    paras = [paras]
  if fill is not None:
    tb.fill.solid()
    tb.fill.fore_color.rgb = fill
  for i, para in enumerate(paras):
    p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
    opts = {}
    runs = para
    if isinstance(para, dict):
      opts = para
      runs = para["runs"]
    if isinstance(runs, str):
      runs = [(runs, {})]
    p.alignment = opts.get("align", align)
    sa = opts.get("space_after", space_after)
    if sa:
      p.space_after = Pt(sa)
    if line_spacing:
      p.line_spacing = line_spacing
    if opts.get("bullet"):
      _bullet(p, opts.get("bullet_color", BLUE))
    for run_text, ro in runs:
      r = p.add_run()
      r.text = run_text
      _style(
          r.font,
          ro.get("size", opts.get("size", size)),
          ro.get("color", opts.get("color", color)),
          ro.get("bold", opts.get("bold", bold)),
          ro.get("italic", False),
      )
  return tb


def _bullet(paragraph, color):
  pPr = paragraph._p.get_or_add_pPr()
  pPr.set("marL", str(Inches(0.22)))
  pPr.set("indent", str(-Inches(0.22)))
  for tag in ("a:buClr", "a:buFont", "a:buChar", "a:buNone"):
    for el in pPr.findall(qn(tag)):
      pPr.remove(el)
  bu_clr = pPr.makeelement(qn("a:buClr"), {})
  srgb = bu_clr.makeelement(qn("a:srgbClr"), {"val": str(color)})
  bu_clr.append(srgb)
  bu_font = pPr.makeelement(qn("a:buFont"), {"typeface": FONT})
  bu_char = pPr.makeelement(qn("a:buChar"), {"char": "•"})
  pPr.append(bu_clr)
  pPr.append(bu_font)
  pPr.append(bu_char)


def pill(slide, x, y, w, h, label, fill, color, size=10.5):
  shp = rounded(slide, x, y, w, h, fill, radius=h / 2)
  tf = shp.text_frame
  for side in ("margin_left", "margin_right", "margin_top", "margin_bottom"):
    setattr(tf, side, 0)
  tf.vertical_anchor = MSO_ANCHOR.MIDDLE
  tf.word_wrap = True
  p = tf.paragraphs[0]
  p.alignment = PP_ALIGN.CENTER
  r = p.add_run()
  r.text = label
  _style(r.font, size, color, True)
  return shp


def arrow(slide, x1, y1, x2, y2, color=LINE, width=1.5, head=True):
  c = slide.shapes.add_connector(
      MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y1), Inches(x2), Inches(y2)
  )
  c.line.color.rgb = color
  c.line.width = Pt(width)
  if head:
    ln = c.line._get_or_add_ln()
    tail = ln.makeelement(
        qn("a:tailEnd"), {"type": "triangle", "w": "med", "len": "med"}
    )
    ln.append(tail)
  return c


def frame(prs, idx, breadcrumb, title_dark, title_blue, tag_left, tag_right):
  slide = prs.slides.add_slide(prs.slide_layouts[6])
  bg = slide.background.fill
  bg.solid()
  bg.fore_color.rgb = BG
  text(
      slide,
      0.5,
      0.3,
      5.9,
      0.36,
      [[
          ("WORKFLOW  ·  ", {"color": MUTED}),
          (f"RSI EXPERIMENTATION  ·  {breadcrumb}  ({idx} OF {TOTAL_SLIDES})",
           {"color": BLUE, "bold": True}),
      ]],
      size=12,
      anchor=MSO_ANCHOR.MIDDLE,
  )
  pill(slide, 12.83 - 2.95, 0.3, 2.95, 0.36, tag_right, GREEN_TINT, GREEN)
  pill(slide, 12.83 - 2.95 - 0.15 - 3.25, 0.3, 3.25, 0.36, tag_left,
       BLUE_TINT, BLUE_DARK)
  text(
      slide,
      0.5,
      0.78,
      12.33,
      1.15,
      [[(title_dark, {"color": TEXT}), (title_blue, {"color": BLUE})]],
      size=30,
      bold=True,
      anchor=MSO_ANCHOR.TOP,
      line_spacing=0.95,
  )
  return slide


# ---------------------------------------------------------------------------
# Slide 1 — the idea
# ---------------------------------------------------------------------------
def slide_idea(prs):
  s = frame(
      prs, 1, "HARNESS",
      "Harness Improvement: ",
      "the same frozen Flash model, a better harness around it",
      "PAPER  ·  ARXIV:2609.24972 (RRSI)", "✓ LEARNS ACROSS TASKS",
  )

  # Left: harness diagram
  rounded(s, 0.5, 2.05, 6.3, 5.0, WHITE, BORDER, radius=0.25)
  pill(s, 0.75, 2.25, 2.95, 0.34, "THE HARNESS  ·  5 EDITABLE PARTS",
       BLUE_TINT, BLUE_DARK)
  pill(s, 3.85, 2.25, 2.7, 0.34, "✓ MODEL NEVER RETRAINED", GREEN_TINT, GREEN)
  rounded(s, 0.8, 2.8, 5.7, 3.55, None, BLUE, radius=0.3, dashed=True)

  model_x, model_y, model_w, model_h = 3.0, 4.1, 1.3, 0.95
  loci = [
      # (x, y, w, title, subtitle)
      (1.0, 3.0, 1.85, "System prompt", "standing instructions"),
      (4.45, 3.0, 1.85, "Completion gate", "checks before “done”"),
      (0.95, 4.13, 1.8, "Memory summarizer", "what survives long runs"),
      (4.55, 4.13, 1.8, "Output interceptor", "edits what the agent sees"),
      (2.725, 5.33, 1.85, "Skills library", "how-to notes it can open"),
  ]
  mcx, mcy = model_x + model_w / 2, model_y + model_h / 2
  box_h = 0.85
  for x, y, w, _, _ in loci:
    bcx, bcy = x + w / 2, y + box_h / 2
    # connect nearest edges
    if abs(bcy - mcy) < 0.2:  # same row
      sx = model_x if bcx < mcx else model_x + model_w
      ex = x + w if bcx < mcx else x
      arrow(s, sx, mcy, ex, bcy, LINE, 1.25, head=False)
    else:
      sy = model_y if bcy < mcy else model_y + model_h
      ey = y + box_h if bcy < mcy else y
      arrow(s, mcx, sy, bcx, ey, LINE, 1.25, head=False)
  for x, y, w, title, sub in loci:
    rounded(s, x, y, w, box_h, BLUE_TINT, radius=0.12)
    text(s, x, y, w, box_h,
         [title, [(sub, {"size": 10.5, "color": MUTED, "bold": False})]],
         size=12, bold=True, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE,
         margin=0.05)
  rounded(s, model_x, model_y, model_w, model_h, BLUE, radius=0.12)
  text(s, model_x, model_y, model_w, model_h,
       ["Gemini Flash",
        [("frozen weights", {"size": 10.5, "bold": False, "italic": True})]],
       size=13, bold=True, color=WHITE, align=PP_ALIGN.CENTER,
       anchor=MSO_ANCHOR.MIDDLE, margin=0.04)
  text(s, 0.8, 6.45, 5.7, 0.45,
       [[("task + input files", {"bold": True, "color": TEXT}),
         ("   →   Flash works inside the harness   →   ", {}),
         ("deliverable", {"bold": True, "color": TEXT}),
         (" (.docx / .xlsx / .pdf)", {})]],
       size=12, color=MUTED, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)

  # Right: core idea
  rx, rw = 7.1, 5.73
  rounded(s, rx, 2.05, rw, 1.1, BLUE_TINT, radius=0.2)
  text(s, rx + 0.25, 2.05, 2.0, 1.1, ["Better", "procedure"], size=24,
       bold=True, color=BLUE, anchor=MSO_ANCHOR.MIDDLE, line_spacing=0.95)
  text(s, rx + 2.35, 2.05, rw - 2.55, 1.1,
       [[("Never retrain the model", {"bold": True})],
        [("Improve what surrounds it: instructions, checks, memory and skills",
          {"size": 12, "color": MUTED})]],
       size=14, anchor=MSO_ANCHOR.MIDDLE, space_after=3)

  rounded(s, rx, 3.3, rw, 2.3, WHITE, BORDER, radius=0.2)
  text(s, rx + 0.25, 3.42, rw - 0.5, 2.1, [
      {"runs": [("What the harness decides: ", {"bold": True}),
                ("whether the agent reads every input to the end, recomputes "
                 "numbers, and saves the right files.", {})],
       "bullet": True, "space_after": 9},
      {"runs": [("What RSI automates: ", {"bold": True}),
                ("a stronger model reads failed runs and rewrites the harness; "
                 "a change is kept only if the judged score measurably rises.",
                 {})],
       "bullet": True, "space_after": 9},
      {"runs": [("What carries over: ", {"bold": True}),
                ("generic rules reused on every task, never task-specific "
                 "answers.", {})],
       "bullet": True},
  ], size=13, anchor=MSO_ANCHOR.MIDDLE)

  text(s, rx, 5.72, rw, 0.32, "WHAT A BETTER HARNESS CAN FIX", size=11,
       bold=True, color=MUTED, anchor=MSO_ANCHOR.MIDDLE)
  chips = [
      ("✓", GREEN, GREEN_TINT, "Spec & process slips"),
      ("✓", GREEN, GREEN_TINT, "Incomplete reading"),
      ("~", AMBER, AMBER_TINT, "Calculation errors"),
      ("~", AMBER, AMBER_TINT, "Missing facts via web search"),
  ]
  cw = (rw - 3 * 0.15) / 4
  for i, (sym, col, tint, label) in enumerate(chips):
    cx = rx + i * (cw + 0.15)
    rounded(s, cx, 6.08, cw, 0.97, tint, radius=0.15)
    oval(s, cx + (cw - 0.36) / 2, 6.15, 0.36, col, sym, WHITE, 13)
    text(s, cx + 0.05, 6.54, cw - 0.1, 0.48, label, size=11, bold=True,
         color=TEXT, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)

  s.notes_slide.notes_text_frame.text = (
      "Core message: the model's weights are frozen behind the API. What we "
      "can change is the harness: the standing instructions, the check the "
      "agent must pass before it says it is done, what is kept when its "
      "context is summarized, how terminal output is shown to it, and the "
      "skills it can open. RRSI (arXiv:2609.24972) shows that evolving the "
      "harness, with regularization, improves agents without retraining. "
      "Harness edits mostly fix process: spec slips, incomplete reading, "
      "unverified calculations. Missing facts are partly fixable by giving the "
      "harness a web-search tool; gaps in the model's reasoning remain."
  )


# ---------------------------------------------------------------------------
# Slide 2 — the loop
# ---------------------------------------------------------------------------
def slide_loop(prs):
  s = frame(
      prs, 2, "HARNESS",
      "The RSI Loop: ",
      "propose an edit, screen it, test it, and keep it only if the gain is real",
      "RRSI  ·  ALGORITHMS 1 & 2", "✓ KEEPS ONLY MEASURED GAINS",
  )
  steps = [
      ("STEP 1 · RUN", "Run the incumbent",
       "Flash solves each task k times; the judge scores it against the rubric"),
      ("STEP 2 · PROPOSE", "Diagnose & edit",
       "Argon reads failed runs and past edits; changes at most b_t parts"),
      ("STEP 3 · SCREEN", "Leakage check",
       "Pro critic + token scanner reject task names or answers before any run"),
      ("STEP 4 · TEST", "Run & judge",
       "Same tasks and k; scored by Pro, re-scored by Flash"),
      ("STEP 5 · GATE", "Accept or reject",
       "Keep only if the gain beats noise band δ and its token cost is justified"),
  ]
  w, gap, y, h = 2.28, 0.23, 2.05, 1.95
  for i, (tag, title, desc) in enumerate(steps):
    x = 0.5 + i * (w + gap)
    is_gate = i == len(steps) - 1
    rounded(s, x, y, w, h, WHITE, GREEN if is_gate else BORDER, radius=0.2)
    pill(s, x + 0.15, y + 0.15, w - 0.3, 0.3, tag,
         GREEN_TINT if is_gate else BLUE_TINT, GREEN if is_gate else BLUE_DARK,
         size=10)
    text(s, x + 0.15, y + 0.55, w - 0.3, 0.36, title, size=14, bold=True)
    text(s, x + 0.15, y + 0.92, w - 0.3, 0.95, desc, size=12, color=MUTED)
    if i < len(steps) - 1:
      arrow(s, x + w + 0.02, y + h / 2, x + w + gap - 0.02, y + h / 2,
            BLUE, 2.0)

  # loop-back path: from step 5 bottom to step 1 bottom
  x1 = 0.5 + w / 2
  x5 = 0.5 + 4 * (w + gap) + w / 2
  ly = y + h + 0.32
  arrow(s, x5, y + h, x5, ly, GREEN, 2.0, head=False)
  arrow(s, x5, ly, x1, ly, GREEN, 2.0, head=False)
  arrow(s, x1, ly, x1, y + h + 0.02, GREEN, 2.0)
  text(s, (x1 + x5) / 2 - 4.1, ly - 0.17, 8.2, 0.34,
       [[("  accepted → ", {"bold": True, "color": GREEN}),
         ("new incumbent      ", {}),
         ("rejected → ", {"bold": True, "color": RED}),
         ("logged as evidence for the next proposal      ", {}),
         ("≤ 5 rounds per batch  ", {"bold": True})]],
       size=11.5, color=TEXT, align=PP_ALIGN.CENTER,
       anchor=MSO_ANCHOR.MIDDLE, fill=BG)

  # Who does what
  by, bh = 4.65, 2.4
  rounded(s, 0.5, by, 5.1, bh, WHITE, BORDER, radius=0.2)
  pill(s, 0.7, by + 0.15, 2.1, 0.32, "WHO DOES WHAT", BLUE_TINT, BLUE_DARK)
  roles = [
      ("Worker", "Gemini Flash", "does the tasks"),
      ("Proposer", "Gemini Argon", "writes the edits"),
      ("Leakage critic", "Gemini Pro", "blocks leaky edits"),
      ("Judge", "Pro (+ Flash)", "scores the outputs"),
  ]
  for i, (role, model, why) in enumerate(roles):
    ry = by + 0.58 + i * 0.37
    text(s, 0.7, ry, 1.45, 0.38, role, size=13, bold=True,
         anchor=MSO_ANCHOR.MIDDLE)
    text(s, 2.15, ry, 1.6, 0.38, model, size=13, bold=True, color=BLUE,
         anchor=MSO_ANCHOR.MIDDLE)
    text(s, 3.75, ry, 1.75, 0.38, why, size=11, color=MUTED,
         anchor=MSO_ANCHOR.MIDDLE)
  text(s, 0.7, by + 2.06, 4.8, 0.26,
       "Proposer ≠ judge, so the loop can’t learn to please its own grader",
       size=11, color=MUTED, anchor=MSO_ANCHOR.TOP)

  # Regularizers
  gx, gw = 5.85, 6.98
  rounded(s, gx, by, gw, bh, WHITE, BORDER, radius=0.2)
  pill(s, gx + 0.2, by + 0.15, 3.9, 0.32,
       "RRSI REGULARIZERS  ·  WHY THE GAINS ARE REAL", GREEN_TINT, GREEN)
  cells = [
      ("Leakage critic + scanner", "stops memorized answers"),
      ("Noise band δ", "stops chasing random wins"),
      ("Cost rule  ΔC ≤ β0 + β1·ΔS", "stops buying score with tokens"),
      ("Shrinking edit budget + pruning", "stops prompt bloat"),
  ]
  cw, ch, cg = (gw - 0.4 - 0.15) / 2, 0.58, 0.1
  for i, (guard, effect) in enumerate(cells):
    cx = gx + 0.2 + (i % 2) * (cw + 0.15)
    cy = by + 0.6 + (i // 2) * (ch + cg)
    rounded(s, cx, cy, cw, ch, BG, radius=0.12)
    text(s, cx + 0.15, cy, cw - 0.3, ch,
         [guard, [(effect, {"size": 11.5, "bold": False, "color": GREEN})]],
         size=12.5, bold=True, anchor=MSO_ANCHOR.MIDDLE)
  text(s, gx + 0.2, by + 0.6 + 2 * ch + cg + 0.06, gw - 0.4, 0.42,
       [[("Paper ablation: ", {"bold": True, "color": TEXT}),
         ("without the acceptance guards, the tuned-set score rose 90.5 → 91.5 "
          "but held-out fell 43.6 → 41.0, using ~50% more tokens.", {})]],
       size=11, color=MUTED)

  s.notes_slide.notes_text_frame.text = (
      "One round: run the current best harness, let Argon propose a small "
      "edit from the failed runs, screen it for task-specific content before "
      "spending any compute, run and judge it on the same tasks, then accept "
      "it only if the gain clears the noise band and the extra tokens are "
      "justified. Rejected ideas stay in the history as negative evidence. "
      "Numbers on the right are from the RRSI ablation (rrsi.pdf, Section "
      "4.3): removing the acceptance guards made the tuned-set score look "
      "better but generalization worse."
  )


# ---------------------------------------------------------------------------
# Slide 3 — where it fits
# ---------------------------------------------------------------------------
def slide_axes(prs):
  s = frame(
      prs, 3, "HARNESS",
      "Where My Track Fits: ",
      "two complementary ways to improve",
      "RSI  ·  TRT WORKFLOW", "✓ COMPLEMENTARY AXES",
  )
  axes = [
      ("MY TRACK", True, "RSI harness", "improves the harness, learns across tasks",
       [("WHEN IT ACTS", "Offline, before evaluation"),
        ("WHAT CARRIES OVER", "Generic rules & skills, every task"),
        ("EXTRA TEST-TIME COST", "≈ none")]),
      ("TEAMMATES", False, "TRT workflow", "improves one task’s answer at test time",
       [("WHEN IT ACTS", "During each task, over attempts"),
        ("WHAT CARRIES OVER", "Nothing across tasks"),
        ("EXTRA TEST-TIME COST", "More attempts + critic calls")]),
  ]
  w, gap, y, h = 3.7, 0.2, 2.05, 3.15
  for i, (tag, mine, name, sub, rows) in enumerate(axes):
    x = 0.5 + i * (w + gap)
    rounded(s, x, y, w, h, WHITE, GREEN if mine else BORDER, radius=0.2)
    pill(s, x + 0.2, y + 0.15, 1.3, 0.28, tag,
         GREEN_TINT if mine else BLUE_TINT, GREEN if mine else BLUE_DARK,
         size=9.5)
    text(s, x + 0.2, y + 0.52, w - 0.4, 0.4, name, size=17, bold=True)
    text(s, x + 0.2, y + 0.9, w - 0.4, 0.32, sub, size=12,
         color=GREEN if mine else BLUE)
    for j, (k, v) in enumerate(rows):
      ry = y + 1.32 + j * 0.6
      text(s, x + 0.2, ry, w - 0.4, 0.25, k, size=9.5, bold=True,
           color=MUTED)
      text(s, x + 0.2, ry + 0.23, w - 0.4, 0.32, v, size=12.5, color=TEXT)

  # How the TRT workflow catches mistakes
  sy, sh = 5.4, 1.65
  rounded(s, 0.5, sy, 7.6, sh, WHITE, BORDER, radius=0.2)
  pill(s, 0.7, sy + 0.15, 3.3, 0.3, "INSIDE TRT: FRESH-CONTEXT CRITIC",
       BLUE_TINT, BLUE_DARK)
  chain = [
      "Worker attempts the task",
      "Critic subagent checks the output only",
      "Worker refines from the fault list",
  ]
  bw, bg_ = 2.05, 0.42
  for i, label in enumerate(chain):
    bx = 0.7 + i * (bw + bg_)
    rounded(s, bx, sy + 0.6, bw, 0.62, GREEN_TINT if i == 1 else BLUE_TINT,
            radius=0.12)
    text(s, bx + 0.08, sy + 0.6, bw - 0.16, 0.62, label, size=12, bold=True,
         align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
    if i < len(chain) - 1:
      arrow(s, bx + bw + 0.05, sy + 0.91, bx + bw + bg_ - 0.05, sy + 0.91,
            BLUE, 2.0)
  text(s, 0.7, sy + 1.27, 7.2, 0.3,
       "The subagent never sees the worker’s reasoning, so it is not "
       "anchored on the worker’s mistakes",
       size=11, color=MUTED, anchor=MSO_ANCHOR.MIDDLE)

  # Fair comparison
  fx, fw = 8.35, 4.48
  rounded(s, fx, 2.05, fw, 5.0, WHITE, BORDER, radius=0.2)
  pill(s, fx + 0.2, 2.2, 3.4, 0.32, "FAIR COMPARISON  ·  SAME TASKS & JUDGES",
       BLUE_TINT, BLUE_DARK, size=10)
  arms = [
      ("Baseline, single attempt", False),
      ("Baseline + best-of-N at TRT’s token budget", False),
      ("TRT, worker critiques itself", False),
      ("TRT + fresh-context critic", False),
      ("RSI-evolved harness", True),
      ("RSI harness + TRT", False),
  ]
  for i, (label, mine) in enumerate(arms):
    ay = 2.68 + i * 0.52
    oval(s, fx + 0.25, ay + 0.05, 0.36, GREEN if mine else BLUE, str(i + 1),
         WHITE, 12)
    text(s, fx + 0.75, ay, fw - 0.95, 0.46, label, size=13, bold=mine,
         color=GREEN if mine else TEXT, anchor=MSO_ANCHOR.MIDDLE)
  text(s, fx + 0.75, 2.68 + 1 * 0.52 + 0.38, fw - 0.95, 0.22,
       "control: same compute, no new method", size=10, color=MUTED)
  rounded(s, fx + 0.2, 6.0, fw - 0.4, 0.88, BLUE_TINT, radius=0.15)
  text(s, fx + 0.35, 6.0, fw - 0.7, 0.88,
       [[("Plot score against tokens, ", {"bold": True, "color": BLUE_DARK}),
         ("not score alone: TRT and critics spend more compute per task.", {})]],
       size=12.5, anchor=MSO_ANCHOR.MIDDLE)

  s.notes_slide.notes_text_frame.text = (
      "Two axes on the team. My track evolves the harness offline and "
      "carries generic rules to every task. The teammates' TRT workflow "
      "improves each task's answer at test time: the worker attempts, a "
      "critic subagent with a fresh context (no access to the worker's "
      "reasoning) lists faults, and the worker refines. The subagent exists "
      "to avoid context contamination. The two stack: TRT can run on top of "
      "the RSI-evolved harness. For a fair comparison, run all arms on the "
      "same 4 tasks and judges, include best-of-N at TRT's token budget, and "
      "compare self-critique against the fresh-context critic to measure "
      "what the subagent adds."
  )


# ---------------------------------------------------------------------------
# Slide 4 — plan
# ---------------------------------------------------------------------------
def slide_plan(prs):
  s = frame(
      prs, 4, "HARNESS",
      "Plan on the Team Benchmark: ",
      "measure the baseline first, then run one RSI batch of up to 5 iterations",
      "CLOUDTOP  ·  GEMINI API", "✓ BASELINE FIRST",
  )
  stats = [
      ("4", "team tasks, fixed IDs"),
      ("≤ 5", "iterations per batch"),
      ("Flash", "worker; Argon proposes"),
      ("Pro + Flash", "primary judge + cross-check"),
  ]
  tw, tg = (12.33 - 3 * 0.2) / 4, 0.2
  for i, (big, small) in enumerate(stats):
    tx = 0.5 + i * (tw + tg)
    rounded(s, tx, 2.05, tw, 1.15, WHITE, BORDER, radius=0.2)
    text(s, tx + 0.25, 2.1, tw - 0.5, 0.62, big, size=26, bold=True,
         color=BLUE, anchor=MSO_ANCHOR.MIDDLE)
    text(s, tx + 0.25, 2.7, tw - 0.5, 0.38, small, size=12, color=MUTED,
         anchor=MSO_ANCHOR.TOP)

  steps = [
      ("Baseline (H0)",
       "Stock harness on all 4 tasks × 3 trials, both judges → baseline, "
       "noise band δ, judge agreement"),
      ("Leak guards",
       "Proposer never sees rubric text; rubric names and numbers go on the "
       "forbidden list"),
      ("RSI batch",
       "5 rounds × 2 candidates; every proposal, score and rejection logged"),
      ("Final comparison",
       "H0 vs champion with fresh trials, same window, same budget"),
  ]
  line_y = 3.78
  centers = [0.5 + i * (tw + tg) + tw / 2 for i in range(4)]
  arrow(s, centers[0], line_y, centers[-1], line_y, BORDER, 3.0, head=False)
  for i, (title, desc) in enumerate(steps):
    cx = centers[i]
    last = i == len(steps) - 1
    oval(s, cx - 0.25, line_y - 0.25, 0.5, GREEN if last else BLUE,
         str(i + 1), WHITE, 15)
    text(s, cx - tw / 2 + 0.1, line_y + 0.38, tw - 0.2, 0.36, title,
         size=14, bold=True, align=PP_ALIGN.CENTER)
    text(s, cx - tw / 2 + 0.15, line_y + 0.75, tw - 0.3, 0.95, desc,
         size=12, color=MUTED, align=PP_ALIGN.CENTER)

  ry, rh = 5.6, 1.45
  rounded(s, 0.5, ry, 12.33, rh, WHITE, BORDER, radius=0.2)
  pill(s, 0.7, ry + 0.15, 3.3, 0.3, "WHAT WE REPORT  ·  TEAM PROTOCOL",
       GREEN_TINT, GREEN, size=10)
  report = [
      ("Dual score", "H0 vs RSI per task, same time window"),
      ("Two judges", "Pro primary, Flash secondary; flag gaps > 15 pts"),
      ("Regressions", "failure-mode label + mitigation for every drop"),
      ("Scope", "in-sample on 4 tasks only; a gain must beat the noise band δ"),
  ]
  iw = (12.33 - 0.4 - 3 * 0.25) / 4
  for i, (k, v) in enumerate(report):
    ix = 0.7 + i * (iw + 0.25)
    text(s, ix, ry + 0.55, iw, 0.8,
         [k, [(v, {"size": 11.5, "bold": False, "color": MUTED})]],
         size=13, bold=True, space_after=2)

  s.notes_slide.notes_text_frame.text = (
      "Plan: first measure the baseline harness on the 4 team tasks with 3 "
      "trials and both judges. That gives the baseline score, the noise band "
      "and how often the judges agree. Then add leak guards so the proposer "
      "never sees rubric answers, run one 5-iteration RSI batch, and finish "
      "with a fresh baseline-vs-champion comparison in the same window. "
      "Results go into the team's experiment sheet following the team "
      "protocol. No results yet: this deck describes the method and plan."
  )


def main() -> None:
  prs = Presentation()
  prs.slide_width = Inches(13.333)
  prs.slide_height = Inches(7.5)
  prs.core_properties.title = "RSI Harness Improvement"
  prs.core_properties.author = "soumitran"
  slide_idea(prs)
  slide_loop(prs)
  slide_axes(prs)
  slide_plan(prs)
  prs.save(OUT)
  print(f"Wrote {OUT}")


if __name__ == "__main__":
  main()
