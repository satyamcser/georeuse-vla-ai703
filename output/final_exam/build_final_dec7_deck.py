#!/usr/bin/env python3
"""Build the final 10-minute Dec 7 deck around four research questions.

Source: the 18-slide Dec 7 comparator deck (unchanged). Output: a new deck with 13 main
slides (title, bottom line, problem, architecture, novelty, agenda, Q1-Q4 evidence, achieved
vs left, conclusion) and a Backup section of explainers plus the remaining evidence slides.
Speaker notes hold the spoken script with timing cues; the conclusion notes hold Q&A prep.
Run from the repository root.
"""

from __future__ import annotations

import copy
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Emu, Pt

SRC = Path("output/final_exam/GeoReuse_VLA_Comparator_Presentation_Dec7.pptx")
OUT = Path("output/final_exam/GeoReuse_VLA_Final_Dec7.pptx")
OUT_NOTES = Path("output/final_exam/GeoReuse_VLA_Final_Dec7_Speaker_Notes.md")
VIDEO = Path("output/final_exam/media/reuse_overlay_task0_seed7.mp4")
POSTER = Path("output/final_exam/media/reuse_overlay_poster.png")
VIDEO2 = Path("output/final_exam/media/wrist_correspondence_task0_seed7.mp4")
POSTER2 = Path("output/final_exam/media/wrist_correspondence_poster.png")

INK, MUTED, TEAL, SLATE = "10283B", "425769", "007A70", "3F6587"
BAND, CPU_FILL, GPU_FILL, RULE = "E4F4F2", "EAF0F6", "E4F4F2", "75A6A1"
W, H = 12192000, 6858000


def rgb(h):
    return RGBColor.from_string(h)


def shape(slide, name):
    hits = [s for s in slide.shapes if s.name == name]
    assert len(hits) == 1, (name, len(hits))
    return hits[0]


def set_text(sh, text):
    paras = sh.text_frame.paragraphs
    for p in paras[1:]:
        p._p.getparent().remove(p._p)
    runs = paras[0].runs
    runs[0].text = text
    for r in runs[1:]:
        r._r.getparent().remove(r._r)


def text(slide, left, top, width, height, paras, *, anchor=MSO_ANCHOR.TOP, name=None, fill=None,
         line=None, shape_type=MSO_SHAPE.RECTANGLE, margin=Emu(0)):
    """paras: list of (text, size_pt, bold, color_hex[, align])."""
    sh = slide.shapes.add_shape(shape_type, Emu(left), Emu(top), Emu(width), Emu(height))
    if name:
        sh.name = name
    if fill:
        sh.fill.solid()
        sh.fill.fore_color.rgb = rgb(fill)
    else:
        sh.fill.background()
    if line:
        sh.line.color.rgb = rgb(line)
        sh.line.width = Pt(1.25)
    else:
        sh.line.fill.background()
    sh.shadow.inherit = False
    tf = sh.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    tf.margin_left = tf.margin_right = margin
    tf.margin_top = tf.margin_bottom = Emu(0) if margin == 0 else Emu(int(margin * 0.6))
    for i, p in enumerate(paras):
        t, size, bold, color = p[:4]
        align = p[4] if len(p) > 4 else PP_ALIGN.LEFT
        para = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        para.alignment = align
        run = para.add_run()
        run.text = t
        f = run.font
        f.size, f.bold, f.name = Pt(size), bold, "Arial"
        f.color.rgb = rgb(color)
        if i:
            para.space_before = Pt(size * 0.6)
    return sh


def header(slide, title, subtitle, source, *, title_size=32):
    text(slide, 590550, 304800, 11049000, 609600, [(title, title_size, True, INK)],
         anchor=MSO_ANCHOR.MIDDLE, name="Title")
    if subtitle:
        text(slide, 609600, 952500, 10953750, 523875, [(subtitle, 18, False, MUTED)],
             anchor=MSO_ANCHOR.MIDDLE, name="Subtitle")
    if source:
        text(slide, 609600, 6400800, 10858500, 238125, [(source, 10.5, False, MUTED)],
             anchor=MSO_ANCHOR.MIDDLE, name="Source")


def tag(slide, label):
    text(slide, 609600, 95250, 6000000, 230000, [(label, 12, True, TEAL)], anchor=MSO_ANCHOR.MIDDLE,
         name="Question tag")


def arrow(slide, kind, left, top, width, height):
    a = slide.shapes.add_shape(kind, Emu(left), Emu(top), Emu(width), Emu(height))
    a.fill.solid()
    a.fill.fore_color.rgb = rgb(RULE)
    a.line.fill.background()
    a.shadow.inherit = False
    return a


def blank(prs):
    layout = next(l for l in prs.slide_layouts if l.name == "Blank")
    s = prs.slides.add_slide(layout)
    for sh in list(s.shapes):
        sh._element.getparent().remove(sh._element)
    return s


def clone_autoshapes(prs, src):
    new = blank(prs)
    for s in src.shapes:
        assert s.shape_type == 1
        new.shapes._spTree.append(copy.deepcopy(s._element))
    bg = src._element.find("{http://schemas.openxmlformats.org/presentationml/2006/main}cSld")
    return new


def notes(slide, body):
    slide.notes_slide.notes_text_frame.text = body


# ---------------------------------------------------------------- spoken script
CUES: list[int] = []  # filled from word counts at 130 words per minute


def cue(i):
    secs = CUES[i]
    cum = sum(CUES[: i + 1])
    return f"[{secs // 60}:{secs % 60:02d}, cumulative {cum // 60}:{cum % 60:02d}]"


SCRIPT = [
    # 1 title
    "Good afternoon. I'm Satyam Mishra. This talk asks one question. Can depth and camera pose make "
    "KV-cache reuse in a robot policy safer and faster? I'll give you the answer first, then the evidence.",
    # 2 bottom line
    "Here is the bottom line. On LIBERO-Spatial, geometry-aware reuse did not pay off. "
    "In a live three-arm run, GeoReuse was 12.6 milliseconds per query slower than VLA-Cache. "
    "And VLA-Cache itself saved only 3.3 milliseconds over full inference. So there was very little time to win back. "
    "On success, every arm completed every episode. That held even when we moved the camera by 20 centimetres "
    "and every reused primary token was geometry-unsafe. "
    "So the components work in isolation, but end to end this benchmark left nothing to win. "
    "These are engineering runs on a loaded host, not certification. But the direction matched our earlier idle-host measurements.",
    # 3 problem
    "First, the problem. A vision-language-action model like OpenVLA-OFT encodes two camera images "
    "into 512 visual tokens every query, then runs a 7-billion-parameter decoder over them. "
    "On our A6000 that is about 160 to 175 milliseconds per query. "
    "VLA-Cache saves work by reusing the cached keys and values of image patches that look unchanged. "
    "It keeps patches whose pixels match the previous frame, and drops the ones the text attends to most. "
    "But it keys reuse by pixel position. When the camera moves, the same pixel shows a different surface. "
    "The wrist camera moves every step, and a shifted head camera does too. "
    "In our earlier trace, 98 percent of the wrist tokens VLA-Cache reused were geometry-unsafe. Our idea: key reuse by the 3D surface a token shows, not by its pixel position. If the surface is still visible, we can reuse it, even at a new position.",
    # 4 architecture
    "This is the GeoReuse pipeline, per query. "
    "Step one, capture RGB, depth, intrinsics and camera pose, and bind them to the query and to the cache epoch, "
    "so geometry and cache always refer to the same frame. "
    "Then we back-project each pixel to 3D, re-project it into the cached frame's camera, and map it onto the 16 by 16 token grid. "
    "Next, a validity check. Depth must agree within 3 centimetres, and two sources may not land on one target. "
    "Each token then gets a decision. Reuse it in place, transport its keys and values from where the surface used to be, or recompute. "
    "A wrist-risk guard falls back to plain VLA-Cache when the wrist view changes too much. "
    "Finally, the GPU gathers and scatters the moved keys and values, and the decoder runs on the merged cache. "
    "Note the colours. Blue runs on the host CPU, green on the GPU. Almost all the overhead is on the CPU side: 3.85 milliseconds for capture and 2.04 for the join. Remember those two numbers. They come back when we talk about cost.",
    # 5 novelty
    "What is new, stated modestly. "
    "First, validity is decided per token by depth and pose, not by pixel similarity. "
    "Second, cached keys and values can be moved to the token where their surface now appears. "
    "Third, a frame contract that ties geometry to the cache epoch. It exposed that upstream VLA-Cache compares each frame with itself. "
    "And fourth, a freshness ranking inside VLA-Cache's own budget. "
    "What is not new: VLA token caching, depth-aware VLA acceleration, position-independent KV reuse, and geometry-aware policies. "
    "Our claim is a measured systems study, not a new policy. We wanted to know where geometry-addressed reuse helps a VLA, and where it does not. That question has a useful answer even when the result is negative.",
    # 6 agenda
    "The rest of the talk answers four questions. "
    "One, can geometry tell which cached tokens are still valid? "
    "Two, can we reuse better at the same budget? "
    "Three, is it cheap enough? "
    "And four, does it change task outcomes? "
    "The short answers are on the slide: yes, yes for fidelity, no, and no.",
    # 7 Q1 shift
    "Question one. We moved the head camera once, after the second query, and logged exactly which tokens VLA-Cache reused next. "
    "At 3 centimetres, 62 percent of its reused primary tokens were geometry-unsafe. At 5 centimetres, 65 percent. "
    "With no shift, zero. The wrist was 100 percent unsafe in every case, because it moves with the arm. "
    "These are not projections. They are VLA-Cache's real final reuse sets, joined with geometry captured at the same query. So geometry clearly detects stale reuse. "
    "And yet, all three arms still succeeded in every episode. Detecting staleness is not the same as preventing failure.",
    # 8 Q1 video
    "This replay shows why the no-shift number is zero. "
    "Green squares are tokens VLA-Cache reused, and geometry agrees they are still valid. "
    "Watch the arm move. The reused tokens stay on the background and never sit on the arm. "
    "With correct frame bookkeeping, VLA-Cache's own pixel test already avoids moving parts. "
    "An earlier trace showed 4.4 percent unsafe only because upstream code compared each frame with itself. On the right is the wrist camera. Each line shows where a surface moved between two queries. Almost nothing stays in place, which is why the wrist needs transport or recomputation.",
    # 9 Q2
    "Question two: can we reuse better at the same budget? "
    "We kept VLA-Cache's exact number of reused slots and only changed which ones, preferring recently computed entries. "
    "Mean value error fell 30 percent, from 0.51 to 0.36, and key error fell 31 percent. "
    "Geometry and age-only ranking chose the same slots, so the gain comes from freshness. "
    "In eight of nine queries the error went down, and the first query tied. The caveat: one episode, offline, and fidelity, not success. So this is a promising signal, not a result we can generalise yet.",
    # 10 Q3
    "Question three: is it cheap enough? No. "
    "We ran all three arms live on one A6000: four tasks, three seeds, two repeats, in rotated order. "
    "Everything succeeded. But GeoReuse was 12.6 milliseconds per query slower than VLA-Cache, "
    "and VLA-Cache was only 3.3 milliseconds faster than full inference. "
    "The host was heavily loaded, and our geometry runs on the CPU, so load likely hurts us most. "
    "On an idle host in October the gap was 2.39 milliseconds. Either way, the room to win is only a few milliseconds. And our verified optimisations, such as the batched copy kernel at 2.82 times faster, add up to only about 0.07 milliseconds per query. Micro-optimisation cannot close this gap. Only a cheaper capture path could.",
    # 11 Q4
    "Question four: does any of this change task outcomes? "
    "Overnight we swept the camera change: 3, 5, 10 and 20 centimetres, and a 10-degree yaw. "
    "At 10 centimetres and beyond, every token VLA-Cache reused on the head camera was geometry-unsafe. "
    "Still, every arm succeeded in every episode. "
    "One honest caveat. Our three seeds replay identical rollouts, so each cell is four distinct episodes. "
    "Pooled, that is 72 of 72, with a Wilson interval of 95 to 100 percent. "
    "The camera change did alter behaviour: episode lengths changed with the shift. It just never changed the outcome. So on this benchmark, stale reuse does not hurt, and geometry has nothing to protect.",
    # 12 achieved vs left
    "What we achieved: an exact batched KV copy, geometry validity and transport running inside a live OpenVLA-OFT loop, "
    "a measured shift test and a six-condition sweep, the 4.4 versus 0 explanation, and reproducible scripts with hashes. "
    "What is left: more initial states and harder suites such as LIBERO-Long, a faster capture path, "
    "re-rotating moved keys for RoPE, a learned staleness predictor, and timing on an idle host. The most important item is the first one. We need a benchmark where VLA-Cache actually fails.",
    # 13 conclusion
    "To conclude. Geometry does detect stale reuse very well. But on LIBERO-Spatial, stale reuse never cost success, "
    "and there were only milliseconds to save. The next step is a setting where stale reuse actually hurts, and where the vision part dominates latency. Only there can geometry earn its overhead. Thank you, I'm happy to take questions.",
]

QA = [
    ("Why does VLA-Cache save only 3.3 ms?",
     "Full inference took 163.1 ms and VLA-Cache 159.8 ms per warmed query; it reuses roughly 35-44% of primary patches. "
     "We did not reproduce the paper's hardware, so this only bounds the room on our setup."),
    ("Isn't +12.6 ms just host load?",
     "Partly, likely: load averaged 87 on 64 cores and our geometry runs on the CPU. On an idle host on 3 Oct the gap was +2.39 ms, "
     "so the sign held both times."),
    ("Why is geometry slower at all?",
     "Capture costs 3.85 ms and the join 2.04 ms per query. All verified optimisations save about 0.07 ms, about 3% of the idle gap."),
    ("Four episodes per cell is tiny.",
     "Yes: seeds replay identical rollouts, so each cell is 4 distinct episodes, Wilson 51-100%. Pooled 72/72 gives 95-100%, "
     "which rules out a large drop on these four tasks only."),
    ("4.4% vs 0% unsafe: which is right?",
     "Both. The 30 Sep trace used upstream bookkeeping that compares each frame with itself (39 of 157 moved patches reused). "
     "With cache-epoch frames VLA-Cache reused 0 of 695 moved patches."),
    ("Wrist is 100% unsafe yet everything succeeds?",
     "Unsafe means the token's surface moved beyond 3 cm, not that it hurts the policy. The wrist moves every step; "
     "the policy is robust to stale wrist features here, and we have not separated why."),
    ("What would make geometry worthwhile?",
     "A setting where VLA-Cache's success drops and GeoReuse restores it, and where reuse saves more than a few ms, "
     "e.g. longer-horizon suites or vision-dominated latency. Camera shifts up to 20 cm and 10 deg were not enough."),
    ("The freshness rule was tuned on one episode.",
     "Fair. It has no tuned threshold and improved 8 of 9 queries, but a held-out episode is needed before claiming it generalises."),
    ("Is the comparison fair to VLA-Cache?",
     "Published code at a490988, published thresholds, same GPU, rotated order. Cache-epoch frames make VLA-Cache's pixel test "
     "motion-aware, which helps it."),
    ("What is the contribution if the result is negative?",
     "A measured negative result with its mechanism, verified components (2.82x exact copy, 1.50x faster wrist mapping than DIS-FAST), "
     "and the upstream frame-bookkeeping finding."),
    ("If all reuse is unsafe at 20 cm and the robot succeeds, is geometry protecting anything?",
     "Not on this benchmark. The shift changed behaviour (episode lengths changed) but not outcomes, so there was nothing to protect."),
    ("What exactly is new versus VLA-Cache?",
     "VLA-Cache decides reuse by pixel similarity at a fixed position. We decide by depth and pose, can move KV to a new token, "
     "and bind geometry to the cache epoch. Token caching itself is not new."),
    ("Moved keys keep their old RoPE rotation. Isn't that wrong?",
     "Yes. Our transport copies K and V bytes without re-rotating keys by (n-m)theta. It is listed as left; transport was rare "
     "(24 of 258 historical queries had staged moves), so it cannot explain the timing result."),
    ("Why not correct the centre crop?",
     "The 0.9-area crop shifts patch centres by about 5 px at 256 px. Neither our tracer nor the projection corrects it; "
     "it would move a few boundary tokens, not the 62-100% shift results."),
    ("Why does the wrist guard fall back to VLA-Cache rather than recompute?",
     "To never do worse than the baseline: if wrist correspondence is poor (valid < 50%, mean motion > 64 px, collisions > 20%), "
     "we use VLA-Cache's own decision for that query."),
    ("Which parts run on GPU?",
     "Only the KV gather and scatter and the model itself. Capture, back-projection, re-projection, validity and the join run on the host CPU."),
]


def set_cues() -> None:
    raw = [len(x.split()) * 60 / 130 for x in SCRIPT]
    CUES[:] = [int(5 * round(r / 5)) for r in raw]


def main() -> int:
    set_cues()
    prs = Presentation(SRC)
    src = list(prs.slides)
    assert len(src) == 18, len(src)
    n_src = len(src)
    T = {i + 1: s for i, s in enumerate(src)}

    # --- 1 title
    s1 = T[1]
    set_text(shape(s1, "Subtitle"), "Can depth and pose make VLA KV-cache reuse safer and faster?")

    # --- 2 bottom line (clone closing cards)
    bl = clone_autoshapes(prs, T[18])
    set_text(shape(bl, "Title"), "Bottom line: geometry-aware reuse did not pay off")
    set_text(shape(bl, "Subtitle"), "LIBERO-Spatial, OpenVLA-OFT, live runs on 5 December 2026")
    set_text(shape(bl, "Demand label"), "GeoReuse vs VLA-Cache, per query (loaded host)")
    set_text(shape(bl, "Scenario label"), "VLA-Cache vs full inference: all the room there was")
    set_text(shape(bl, "Break-even label"), "Success in every arm, up to 20 cm and 10° yaw")
    set_text(shape(bl, "Budget context"),
             "The components work in isolation. End to end, this benchmark left nothing to win.")

    # --- 3 problem (clone the three-step slide)
    pr = clone_autoshapes(prs, T[3])
    set_text(shape(pr, "Title"), "Pixel-keyed reuse breaks when the camera moves")
    set_text(shape(pr, "Subtitle"), "How OpenVLA-OFT spends a query, and how VLA-Cache saves part of it")
    set_text(shape(pr, "Source"), "OpenVLA-OFT LIBERO-Spatial checkpoint; VLA-Cache revision a490988; live A6000 runs, 5 December 2026")
    set_text(shape(pr, "Step1 title"), "Cost")
    set_text(shape(pr, "Step1 description"),
             "2 cameras → 512 image tokens → 7B decoder, ~160–175 ms per query")
    set_text(shape(pr, "Step2 title"), "VLA-Cache")
    set_text(shape(pr, "Step2 description"),
             "Reuse KV of patches whose pixels match the last frame, minus top-attention ones")
    set_text(shape(pr, "Step3 title"), "Failure mode")
    set_text(shape(pr, "Step3 description"),
             "A moving camera puts a different surface under the same pixel")
    set_text(shape(pr, "Fallback note"), "Idea: key reuse by the 3D surface a token shows, not by its pixel position.")

    # --- 4 architecture
    ar = blank(prs)
    header(ar, "GeoReuse architecture, per query", "Geometry decides, token by token, whether cached keys and values are still valid",
           "Instrumented overhead buckets from 258 warmed queries, 3 October 2026; buckets overlap. GeoReuse mode: KV transport inline filter with wrist-risk guard, layers ≥ 2.")
    bw, bh, gap = 2450000, 1150000, 330000
    xs = [609600 + i * (bw + gap) for i in range(4)]
    y1, y2, y3 = 1560000, 3130000, 4700000
    row1 = [("1  Capture", "RGB-D, intrinsics, pose; bound to query + cache epoch", "3.85 ms"),
            ("2  Back-project", "Depth → 3D points in the world frame", ""),
            ("3  Re-project", "Into the cached frame's camera", ""),
            ("4  Register to tokens", "16×16 grid, 180° turn (crop not corrected)", "steps 2–4: 0.81 ms")]
    row2 = [("5  Validity check", "Depth within 3 cm; target collisions → recompute", ""),
            ("6  Per-token decision", "Reuse in place · transport KV · recompute", "join 2.04 ms"),
            ("7  Wrist-risk guard", "Too much wrist change → fall back to VLA-Cache", "0.10 ms"),
            ("8  KV transport", "Gather then scatter, layers ≥ 2, exact bytes", "")]

    def box(x, y, t, d, tm, gpu=False):
        paras = [(t, 15, True, INK), (d, 12, False, MUTED)]
        if tm:
            paras.append((tm, 12, True, TEAL if gpu else SLATE))
        text(ar, x, y, bw, bh, paras, fill=GPU_FILL if gpu else CPU_FILL, line=TEAL if gpu else SLATE,
             shape_type=MSO_SHAPE.ROUNDED_RECTANGLE, margin=Emu(110000), name="Arch box")

    for i, (t, d, tm) in enumerate(row1):
        box(xs[i], y1, t, d, tm)
        if i < 3:
            arrow(ar, MSO_SHAPE.RIGHT_ARROW, xs[i] + bw + 50000, y1 + bh // 2 - 110000, gap - 100000, 220000)
    arrow(ar, MSO_SHAPE.DOWN_ARROW, xs[3] + bw // 2 - 110000, y1 + bh + 60000, 220000, y2 - y1 - bh - 120000)
    for j, (t, d, tm) in enumerate(row2):
        x = xs[3 - j]
        box(x, y2, t, d, tm, gpu=(j == 3))
        if j < 3:
            arrow(ar, MSO_SHAPE.LEFT_ARROW, x - gap + 50000, y2 + bh // 2 - 110000, gap - 100000, 220000)
    arrow(ar, MSO_SHAPE.DOWN_ARROW, xs[0] + bw // 2 - 110000, y2 + bh + 60000, 220000, y3 - y2 - bh - 120000)
    text(ar, xs[0], y3, xs[2] + bw - xs[0], 800000,
         [("9  OpenVLA-OFT decoder (Llama 2, 7B) on the merged KV cache  →  8 actions", 15, True, INK)],
         fill=GPU_FILL, line=TEAL, shape_type=MSO_SHAPE.ROUNDED_RECTANGLE, anchor=MSO_ANCHOR.MIDDLE,
         margin=Emu(140000), name="Arch decoder")
    text(ar, xs[3], y3, bw, 800000,
         [("Host CPU", 13, True, SLATE), ("GPU", 13, True, TEAL),
          ("Overhead lives on the CPU: capture + join ≈ 5.9 ms", 11, False, MUTED)],
         name="Arch legend")
    lg = ar.shapes.add_shape(MSO_SHAPE.RECTANGLE, Emu(xs[3] - 260000), Emu(y3 + 30000), Emu(180000), Emu(180000))
    lg.fill.solid(); lg.fill.fore_color.rgb = rgb(CPU_FILL); lg.line.color.rgb = rgb(SLATE)
    lg2 = ar.shapes.add_shape(MSO_SHAPE.RECTANGLE, Emu(xs[3] - 260000), Emu(y3 + 300000), Emu(180000), Emu(180000))
    lg2.fill.solid(); lg2.fill.fore_color.rgb = rgb(GPU_FILL); lg2.line.color.rgb = rgb(TEAL)

    # --- 5 novelty
    nv = blank(prs)
    header(nv, "What is new, and what is not", "Stated modestly: a systems study of geometry-addressed KV reuse inside a VLA",
           "Novelty audit from the GeoReuse-VLA research specification; re-check before any publication claim.")
    colw = 5300000
    text(nv, 609600, 1650000, colw, 3200000, [
        ("New in this work", 22, True, TEAL),
        ("Validity per token from depth and pose, not pixel similarity", 17, False, INK),
        ("KV transport: move cached K/V to the token where the surface now appears", 17, False, INK),
        ("A frame contract binding geometry to the cache epoch; it exposed upstream comparing a frame with itself", 17, False, INK),
        ("Freshness ranking inside VLA-Cache's own reuse budget", 17, False, INK)], name="New column")
    text(nv, 6263000, 1650000, colw, 3200000, [
        ("Not new", 22, True, SLATE),
        ("VLA token caching (VLA-Cache, NeurIPS 2025)", 17, False, MUTED),
        ("Depth-aware VLA acceleration (DepthCache)", 17, False, MUTED),
        ("Position-independent multimodal KV reuse (Kamera)", 17, False, MUTED),
        ("Geometry-aware VLA policies (GeomVLA and others)", 17, False, MUTED)], name="Not new column")
    text(nv, 609600, 5050000, 10953750, 800000,
         [("Claim: a measured study of where geometry-addressed reuse helps a VLA, and where it does not.", 20, True, INK)],
         fill=BAND, anchor=MSO_ANCHOR.MIDDLE, margin=Emu(210000), name="Claim band")

    # --- 6 agenda
    ag = blank(prs)
    header(ag, "Four questions", "Each answered by one measurement in the next slides",
           "All live runs: LIBERO-Spatial tasks 0/1/2/9 on one RTX A6000, December 2026. Engineering runs, not certification.")
    qs = [("Q1", "Can geometry tell which cached tokens are still valid?",
           "Yes. After a camera shift, 62–100% of VLA-Cache's reuse is unsafe; under natural motion, 0%."),
          ("Q2", "Can we reuse better at the same budget?",
           "For fidelity, yes: 30% lower value error at VLA-Cache's own budget (one episode)."),
          ("Q3", "Is it cheap enough?",
           "No. GeoReuse +12.6 ms vs VLA-Cache; VLA-Cache itself saves only 3.3 ms."),
          ("Q4", "Does it change task outcomes?",
           "No. Every arm succeeded, even at 20 cm and 10° yaw (72/72 distinct episodes).")]
    for i, (q, qt, ans) in enumerate(qs):
        y = 1650000 + i * 1120000
        text(ag, 609600, y, 800000, 800000, [(q, 22, True, "FFFFFF", PP_ALIGN.CENTER)], fill=TEAL,
             anchor=MSO_ANCHOR.MIDDLE, shape_type=MSO_SHAPE.ROUNDED_RECTANGLE, name="Q chip")
        text(ag, 1600000, y, 9950000, 900000, [(qt, 19, True, INK), (ans, 15, False, MUTED)], name="Q text")

    # --- 7 Q1 shift (source 13), 9 Q2 (10), 10 Q3 (17), 11 Q4 (14)
    tag(T[13], "Q1 · Validity")
    tag(T[10], "Q2 · Reuse quality")
    tag(T[17], "Q3 · Cost")
    tag(T[14], "Q4 · Outcomes")
    tag(T[11], "Backup · Q1")
    set_text(shape(T[12], "Budget context"),
             "Unsafe reuse has not yet been shown to hurt the policy. The Q1 and Q4 shift tests ask that.")
    set_text(shape(T[12], "Protocol note"),
             "¹ Upstream VLA-Cache compared each frame with itself, so its static test could not see motion. "
             "With cache-epoch frames the share is 0% (Q1 slides).")
    set_text(shape(T[16], "Pending status"),
             "The live 3-arm engineering run is the Q3 slide. Certification and observer checks remain pending.")

    # --- 8 Q1 video
    vd = blank(prs)
    tag(vd, "Q1 · Validity")
    header(vd, "What geometry sees as the robot moves",
           "Left: VLA-Cache's reused tokens, 603 of 603 safe.  Right: wrist surfaces move every query.",
           "Simulation replay, LIBERO-Spatial task 0, seed 7, 4 Oct 2026 capture (VLA-Cache on, GeoReuse off, cache-epoch frames). Playback cadence illustrative.")
    vw, vh = 5400000, 3375000
    vd.shapes.add_movie(str(VIDEO), Emu(609600), Emu(1700000), Emu(vw), Emu(vh),
                        poster_frame_image=str(POSTER), mime_type="video/mp4")
    vd.shapes.add_movie(str(VIDEO2), Emu(W - 609600 - vw), Emu(1700000), Emu(vw), Emu(vh),
                        poster_frame_image=str(POSTER2), mime_type="video/mp4")
    text(vd, 609600, 5200000, 10953750, 700000,
         [("Under natural motion the head camera's reuse is safe; the wrist view needs transport or recomputation.",
           17, False, MUTED)], name="Video caption")

    # --- 12 achieved vs left
    al = blank(prs)
    header(al, "What we achieved, and what is left", None,
           "Commits on dec7-prep; private repository satyamcser/georeuse-vla-ai703.")
    text(al, 609600, 1150000, 5300000, 4900000, [
        ("Achieved", 22, True, TEAL),
        ("Exact two-kernel KV copy: 2.82× at 30 layers, byte-identical", 17, False, INK),
        ("Geometry validity and KV transport inside a live OpenVLA-OFT loop, three arms", 17, False, INK),
        ("Measured shift kill-test and a 6-condition sweep (54 runs)", 17, False, INK),
        ("4.4% vs 0% explained: upstream frame bookkeeping", 17, False, INK),
        ("An honest negative result with its mechanism; scripts, hashes, private repo", 17, False, INK)],
        name="Achieved column")
    text(al, 6263000, 1150000, 5300000, 4900000, [
        ("Left", 22, True, SLATE),
        ("More initial states and harder suites (LIBERO-Long, LIBERO-Plus)", 17, False, INK),
        ("Faster capture path (3.85 ms per query today)", 17, False, INK),
        ("RoPE-correct key transport (re-rotate moved keys)", 17, False, INK),
        ("Learned staleness predictor instead of fixed thresholds", 17, False, INK),
        ("Idle-host certification timing; held-out episodes for freshness", 17, False, INK)],
        name="Left column")

    # --- backup divider
    bk = clone_autoshapes(prs, T[18])
    for s in list(bk.shapes):
        if s.name not in ("Title", "Subtitle"):
            s._element.getparent().remove(s._element)
    t = shape(bk, "Title")
    set_text(t, "Backup")
    t.top, t.height = Emu(2552700), Emu(990600)
    t.text_frame.paragraphs[0].runs[0].font.size = Pt(44)
    st = shape(bk, "Subtitle")
    set_text(st, "Explainers, then the remaining evidence slides")
    st.top = Emu(3600450)

    def explainer(title, subtitle, lines, source, size=16):
        s = blank(prs)
        tag(s, "Backup · Explainer")
        header(s, title, subtitle, source)
        text(s, 609600, 1650000, 10953750, 4500000, [(l, size, False, INK) for l in lines], name="Body")
        return s

    ex = [
        explainer("KV cache and attention in one slide", "Why reusing keys and values saves work",
                  ["Every token produces a query q, key k and value v at each decoder layer.",
                   "Attention for a token: softmax(q · kᵀ / √d) · v over all earlier tokens.",
                   "A query's prefill over 512 image tokens plus text is the expensive part.",
                   "A KV cache stores k and v, so a reused token skips its own computation.",
                   "Reuse is only correct if the token still shows the same content, at the same position."],
                  "Standard transformer decoding; OpenVLA-OFT uses a Llama 2 7B decoder."),
        explainer("RoPE: why moved keys need re-rotation", "Llama 2 encodes position by rotating q and k",
                  ["Each pair of dimensions i of q and k at position m is rotated by angle m·θᵢ.",
                   "So q at position m and k at position n interact through (m − n)·θᵢ only.",
                   "A key computed at position m and copied to slot n still carries rotation m.",
                   "Correct transport re-rotates it by (n − m)·θᵢ; values need no change.",
                   "Our transport copies K and V bytes as they are: keys are not re-rotated (listed as left).",
                   "Transport was rare: 24 of 258 historical queries staged any move."],
                  "Su et al., RoFormer (RoPE); GeoReuse kv_transport.py."),
        explainer("Projection math", "From a pixel in the current frame to a token in the cached frame",
                  ["Back-project:  X_c = d · K⁻¹ [u, v, 1]ᵀ,   X_w = T_wc · X_c",
                   "Re-project into the cached camera:  X' = T_c′w · X_w,   [u′, v′, 1]ᵀ ∝ K′ · X′",
                   "Token:  ⌊v′ / 16⌋ · 16 + ⌊u′ / 16⌋ on the 256 px image, then rotated 180° to model order",
                   "Valid if (u′, v′) is in frame and the cached depth at (u′, v′) agrees with z′ within 3 cm",
                   "Same token → reuse in place; other token → transport; no valid source → recompute",
                   "Not corrected: the 0.9-area centre crop (about 5 px at 256 px)."],
                  "Pinhole model with robosuite intrinsics and camera poses; georeuse/experiments/libero_correspondence.py."),
        explainer("VLA-Cache selection details", "Published code, revision a490988",
                  ["Images resized to 224 px and cut into 14 px patches: 16 × 16 = 256 patches per camera.",
                   "Static patches: pixel similarity to the previous frame ≥ 0.996, top 150 kept.",
                   "Task relevance: text-to-vision attention at layer 15; the top 100 patches are recomputed.",
                   "Reused set = static minus task-relevant; per-layer reuse share set from attention entropy.",
                   "Upstream passes the current frame as 'previous', so the static test cannot see motion.",
                   "Our cache-epoch frames pass the frame the cache came from (all December runs)."],
                  "VLA-Cache, NeurIPS 2025, arXiv:2502.02175; vla_cache_utils.py; run_libero_eval.py."),
        explainer("Wilson intervals and deterministic seeds", "How confident is 100% success?",
                  ["Wilson 95% interval for k successes in n trials, z = 1.96:",
                   "   (p + z²/2n ± z·√(p(1−p)/n + z²/4n²)) / (1 + z²/n)",
                   "Seeds 7, 11 and 13 replayed byte-identical rollouts (identical geometry traces and episode lengths):",
                   "the policy is deterministic and LIBERO starts from the same initial state.",
                   "So each arm × condition = 4 distinct episodes: 4/4 → 51–100%.",
                   "Pooled sweep: 72/72 → 95–100%; shifted only 60/60 → 94–100%. Task C repeats were timing repeats."],
                  "runs/dec7-shift-sweep-62-20261206; analysis/shift_sweep_report.py."),
    ]

    setup = blank(prs)
    tag(setup, "Backup · Explainer")
    header(setup, "Experimental setup", None, "Owner waived the 75% host-load rule and Stage 1 gates 4, 6 and 8 for these runs.")
    rows = [("Model", "OpenVLA-OFT 7B, LIBERO-Spatial checkpoint; VLA-Cache revision a490988"),
            ("Live GPU", "One RTX A6000 (lab host .62, GPU 7); component studies on a local RTX 2080 Ti"),
            ("Host load", "1-minute load ≈ 87 on 64 cores during all December live runs"),
            ("Tasks", "LIBERO-Spatial 0, 1, 2, 9; one trial each; seeds 7, 11, 13 (identical rollouts)"),
            ("Arms", "Full (no cache) · VLA-Cache (cache-epoch frames) · GeoReuse (KV transport + wrist guard, layers ≥ 2)"),
            ("Geometry", "3 cm depth tolerance, 16×16 tokens, 180° registration, no crop correction"),
            ("Timing", "CUDA-synchronised get_action; first 3 queries per process and 2 per task excluded"),
            ("Shift", "Agentview moved once after query 1 and kept: 0/3/5/10/20 cm along x, or 10° yaw")]
    tbl = setup.shapes.add_table(len(rows), 2, Emu(609600), Emu(1250000), Emu(10953750), Emu(4800000)).table
    tbl.columns[0].width = Emu(1900000)
    tbl.columns[1].width = Emu(10953750 - 1900000)
    for r, (k, v) in enumerate(rows):
        for c, val in enumerate((k, v)):
            cell = tbl.cell(r, c)
            cell.text = val
            cell.fill.solid()
            cell.fill.fore_color.rgb = rgb(BAND if r % 2 == 0 else "FFFFFF")
            for p in cell.text_frame.paragraphs:
                for run in p.runs:
                    run.font.size, run.font.name = Pt(14), "Arial"
                    run.font.bold = c == 0
                    run.font.color.rgb = rgb(INK)
    ex.append(setup)

    # ---------------------------------------------------------- ordering
    ids = list(prs.slides._sldIdLst)
    by_src = {i + 1: ids[i] for i in range(n_src)}
    new_ids = ids[n_src:]
    BL, PR, AR, NV, AG, VD, AL, BK, *EX = new_ids
    main_order = [by_src[1], BL, PR, AR, NV, AG, by_src[13], VD, by_src[10], by_src[17], by_src[14], AL, by_src[18]]
    backup_order = [BK, *EX, by_src[12], by_src[11], by_src[15], by_src[9], by_src[2], by_src[5], by_src[7],
                    by_src[6], by_src[8], by_src[16], by_src[4], by_src[3]]
    lst = prs.slides._sldIdLst
    for el in ids:
        lst.remove(el)
    for el in main_order + backup_order:
        lst.append(el)

    # ---------------------------------------------------------- notes
    slides = list(prs.slides)
    for i in range(13):
        s = slides[i]
        old = s.notes_slide.notes_text_frame.text if s.has_notes_slide else ""
        src_lines = old[old.index("Sources"):] if "Sources" in old else ""
        body = f"{cue(i)}\n{SCRIPT[i]}"
        if i == 12:
            body += "\n\nQ&A PREP\n" + "\n".join(f"Q{k + 1}. {q}\nA. {a}" for k, (q, a) in enumerate(QA))
        if src_lines:
            body += "\n\n" + src_lines
        notes(s, body)
    for s in slides[13:]:
        if not s.has_notes_slide or not s.notes_slide.notes_text_frame.text.strip():
            notes(s, "Backup slide for questions.")
    prs.save(OUT)

    # ---------------------------------------------------------- notes markdown
    words = sum(len(x.split()) for x in SCRIPT)
    md = ["# GeoReuse VLA, final Dec 7 deck: script and Q&A", "",
          f"10-minute talk, 13 main slides, about {words} spoken words (~130 words per minute). "
          "Slides after \"Backup\" are for questions only.", ""]
    for i, s in enumerate(slides):
        title = next((x.text_frame.text for x in s.shapes if x.name == "Title"), "Title slide")
        md.append(f"## {i + 1}. {title}")
        md.append("")
        md.append(s.notes_slide.notes_text_frame.text.strip() if s.has_notes_slide else "")
        md.append("")
    OUT_NOTES.write_text("\n".join(md))
    print("slides", len(slides), "main 13", "spoken words", words, "cues", CUES, "total s", sum(CUES))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
