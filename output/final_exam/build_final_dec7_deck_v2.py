#!/usr/bin/env python3
"""Build v2 of the final Dec 7 deck: a fuller story with motivation, prior work with citations,
pictures on every main slide, a results table and an honest novelty-achieved table.

Input: v1 (GeoReuse_VLA_Final_Dec7.pptx, built by build_final_dec7_deck.py), kept unchanged.
Output: GeoReuse_VLA_Final_Dec7_v2.pptx with 15 main slides, then Backup (references,
explainers, remaining evidence). Speaker notes carry a 10:00 spoken script with timing cues;
the conclusion notes carry the Q&A prep. Run from the repository root.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

from pptx import Presentation
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Emu, Pt

HERE = Path("output/final_exam")
spec = importlib.util.spec_from_file_location("v1", HERE / "build_final_dec7_deck.py")
v1 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(v1)
text, header, tag, blank, shape, set_text, rgb = (v1.text, v1.header, v1.tag, v1.blank, v1.shape,
                                                   v1.set_text, v1.rgb)
INK, MUTED, TEAL, SLATE, BAND = v1.INK, v1.MUTED, v1.TEAL, v1.SLATE, v1.BAND

SRC = HERE / "GeoReuse_VLA_Final_Dec7.pptx"
OUT = HERE / "GeoReuse_VLA_Final_Dec7_v2.pptx"
OUT_NOTES = HERE / "GeoReuse_VLA_Final_Dec7_v2_Speaker_Notes.md"
M = HERE / "media"
W = 12192000

GREEN, AMBER, RED = "D8F0E4", "FBEBC8", "F8D8D4"


def table(slide, left, top, width, rows, col_w, *, size=12, header_fill=TEAL, row_h=None, fills=None):
    t = slide.shapes.add_table(len(rows), len(rows[0]), Emu(left), Emu(top), Emu(width),
                               Emu(row_h * len(rows) if row_h else 3000000)).table
    for j, w in enumerate(col_w):
        t.columns[j].width = Emu(w)
    for i, row in enumerate(rows):
        if row_h:
            t.rows[i].height = Emu(row_h)
        for j, val in enumerate(row):
            c = t.cell(i, j)
            c.text = val
            c.margin_left = c.margin_right = Emu(70000)
            c.margin_top = c.margin_bottom = Emu(30000)
            c.vertical_anchor = MSO_ANCHOR.MIDDLE
            c.fill.solid()
            if i == 0:
                c.fill.fore_color.rgb = rgb(header_fill)
            elif fills and fills.get((i, j)):
                c.fill.fore_color.rgb = rgb(fills[(i, j)])
            else:
                c.fill.fore_color.rgb = rgb(BAND if i % 2 else "FFFFFF")
            for p in c.text_frame.paragraphs:
                for r in p.runs:
                    r.font.name, r.font.size = "Arial", Pt(size)
                    r.font.bold = i == 0 or j == 0
                    r.font.color.rgb = rgb("FFFFFF" if i == 0 else INK)
    return t


def picture(slide, path, left, top, width=None, height=None):
    return slide.shapes.add_picture(str(path), Emu(left), Emu(top),
                                    Emu(width) if width else None, Emu(height) if height else None)


SCRIPT = [
    # 1 title
    "Good afternoon. I'm Satyam Mishra. My question: can depth and camera pose make KV-cache reuse in a "
    "robot policy safer and faster? Short answer: geometry detects stale reuse very well, but on our benchmark it did not pay off.",
    # 2 motivation
    "Why care? A robot policy runs in a closed loop. Every query, OpenVLA-OFT encodes two camera images into "
    "512 visual tokens and runs a 7-billion-parameter decoder. On our A6000 that is about 160 to 175 milliseconds. "
    "But look at the frames. From one query to the next, the head camera barely changes. Recomputing all of it is waste. "
    "The wrist camera is different: it changes every query, because it rides on the arm. "
    "So reuse is the obvious lever, and camera motion is the obvious risk. Every query produces eight actions, so a slow query delays the whole chunk.",
    # 3 prior work
    "There is a lot of prior work on this lever. OpenVLA-OFT is the policy we accelerate. "
    "VLA-Cache, at NeurIPS 2025, reuses keys and values of image patches that look static, and recomputes the ones the instruction attends to. "
    "Others prune tokens, compress the KV cache, learn a caching policy from optical flow, or use depth to merge tokens. "
    "Kamera reuses multimodal KV across positions, but outside robotics. "
    "The common gap: reuse is keyed by the pixel position. None of them asks which 3D surface a cached token belongs to. LIBERO is the benchmark we use, and LIBERO-Plus adds perturbations we want to try next. The full references are in the backup.",
    # 4 gap
    "Here is that gap in one picture. Two consecutive wrist frames. Each line shows where a surface moved between queries. "
    "Pixel-keyed reuse assumes the token at the same position still shows the same thing. Here, almost nothing stays in place. "
    "Our hypothesis: key reuse by the 3D surface instead. If depth and pose say a surface is still visible, "
    "reuse its keys and values, even at a new token position. If not, recompute. The bet is that this is both safer and cheap enough to win time back. The rest of the talk tests both halves of that bet.",
    # 5 architecture
    "This is the GeoReuse pipeline, per query. We capture RGB, depth, intrinsics and pose, bound to the query and the cache epoch. "
    "We back-project to 3D, re-project into the cached camera, and map onto the 16 by 16 token grid. "
    "A validity check requires depth to agree within 3 centimetres. "
    "Each token is then reused in place, transported from its old position, or recomputed. "
    "A wrist guard falls back to plain VLA-Cache when the wrist view changes too much. "
    "On the GPU we gather and scatter the moved keys and values, and the decoder runs on the merged cache. "
    "Blue is host CPU, green is GPU. The overhead lives on the CPU: 3.85 milliseconds for capture, 2.04 for the join.",
    # 6 novelty claimed
    "What we claim is new. First, validity per token from depth and pose, not pixel similarity. "
    "Second, KV transport to the token where a surface now appears. "
    "Third, a frame contract that binds geometry to the cache epoch. "
    "Fourth, a freshness ranking inside VLA-Cache's own budget. "
    "On the right is what one decision looks like on a real wrist frame: nothing can be reused in place, "
    "122 tokens can be transported, and 134 must be recomputed. Token caching, depth-aware VLAs and positional KV reuse are not new; we build on them. Our contribution is to combine geometry with a real VLA cache and measure it honestly.",
    # 7 four questions
    "We test this with four questions. One, can geometry tell which cached tokens are still valid? "
    "Two, can we reuse better at the same budget? Three, is it cheap enough? Four, does it change task outcomes? "
    "Each has one measurement, shown in the thumbnails. The short answers: yes, partly, no, and no. Let me show you each one.",
    # 8 Q1 shift
    "Question one. We shifted the head camera once during the episode and logged exactly which tokens VLA-Cache reused next. "
    "At 3 centimetres, 62 percent were geometry-unsafe. At 5, 65 percent. With no shift, zero. "
    "The wrist was 100 percent unsafe throughout. So geometry clearly detects stale reuse. "
    "These are VLA-Cache's real final reuse sets, joined with geometry captured at the same query, not a projection. Yet every arm still succeeded in every episode. Detecting staleness is not the same as preventing failure.",
    # 9 Q1 videos
    "These two replays show what geometry sees. Left: every head-camera token VLA-Cache reused is green, 603 of 603 safe. "
    "They stay on the background and never on the moving arm. "
    "An earlier trace showed 4.4 percent unsafe only because upstream code compared each frame with itself. "
    "With correct frame bookkeeping, VLA-Cache's own pixel test already avoids moving parts of the head view. Right: the wrist view, where surfaces move every query. Almost nothing stays in place, so the wrist needs transport or recomputation.",
    # 10 Q2
    "Question two: can we reuse better at the same budget? We kept VLA-Cache's exact number of reused slots and preferred fresher entries. "
    "Mean value error fell 30 percent and key error 31 percent, better in eight of nine queries. "
    "Geometry and age-only ranking chose the same slots, so the gain comes from freshness, not from geometry. Caveat: one episode, offline, fidelity rather than success. A held-out episode is the next check.",
    # 11 Q3
    "Question three: is it cheap enough? No. Live, on one A6000, with four tasks and all three arms, everything succeeded. "
    "But GeoReuse was 12.6 milliseconds per query slower than VLA-Cache, and VLA-Cache saved only 3.3 milliseconds over full inference. "
    "The host was heavily loaded, which likely hurts our CPU-side geometry most. On an idle host the gap was 2.39. "
    "Either way, there were only a few milliseconds to win. Our verified optimisations add up to about 0.07 milliseconds per query, so micro-optimisation cannot close the gap. Only a cheaper capture path could.",
    # 12 Q4
    "Question four: does it change outcomes? We swept the camera change up to 20 centimetres and a 10-degree yaw. "
    "Beyond 10 centimetres, every token VLA-Cache reused on the head camera was unsafe. Still, every arm succeeded. "
    "Our seeds replay identical rollouts, so each cell is four distinct episodes; pooled, 72 of 72, a Wilson interval of 95 to 100 percent. "
    "The shift did change behaviour: episode lengths changed. It never changed the outcome. On this benchmark, stale reuse does not hurt, so geometry has nothing to protect.",
    # 13 what we got
    "Here is everything we got, with conditions and sample sizes. "
    "Component wins: an exact batched KV copy, 2.82 times faster at 30 layers. Wrist mapping 1.5 times faster than optical flow, though less accurate. "
    "Freshness lowers error by 30 percent. Geometry flags 62 to 100 percent of reuse as unsafe after a shift. "
    "And the 4.4 versus 0 percent puzzle is explained. End to end: plus 12.6 milliseconds, and 100 percent success everywhere. Green cells are wins, amber are mixed, red are losses.",
    # 14 novelty achieved
    "So, novelty claimed versus achieved. Per-token geometric validity: demonstrated, live. "
    "KV transport: demonstrated byte-exact, but keys are not yet re-rotated for RoPE. "
    "The frame contract: demonstrated, and it explained the 4.4 versus 0 discrepancy. "
    "Freshness: only partly, one episode offline. A speed-up or a success gain: not shown. That is the honest summary. The mechanism works, the payoff did not appear on this benchmark.",
    # 15 conclusion
    "To conclude. Geometry detects stale reuse, but on LIBERO-Spatial stale reuse never cost success, "
    "and there were only milliseconds to save. What is left: harder suites such as LIBERO-Long and LIBERO-Plus, "
    "a faster capture path, RoPE-correct transport, and idle-host timing. The lesson is general. Before engineering a smarter cache, check that the baseline cache actually fails and that there is time left to save. Thank you, I'm happy to take questions.",
]


def set_cues():
    return [int(5 * round(len(x.split()) * 60 / 130 / 5)) for x in SCRIPT]


def main() -> int:
    cues = set_cues()
    prs = Presentation(SRC)
    old = list(prs.slides)
    assert len(old) == 32, len(old)
    O = {i + 1: s for i, s in enumerate(old)}

    # 2 motivation
    mo = blank(prs)
    header(mo, "Fast control loops, mostly redundant frames",
           "One LIBERO-Spatial episode from our saved capture, head and wrist cameras",
           "Simulation frames, LIBERO-Spatial task 0, seed 7 (4 Oct 2026 capture). Latency: live A6000 runs, 5 December 2026.",
           title_size=28)
    picture(mo, M / "motivation_cameras.png", 609600, 1500000, height=4700000)
    x = 609600 + int(4700000 * 1920 / 1280) + 250000
    cw = W - 609600 - x
    for i, (big, small) in enumerate((("512", "visual tokens per query (2 cameras × 256)"),
                                      ("~165 ms", "per query, 7B decoder, one A6000"),
                                      ("8", "actions per query, so every query counts"))):
        text(mo, x, 1650000 + i * 1450000, cw, 1300000, [(big, 32, True, TEAL), (small, 14, False, MUTED)],
             name="Motivation number")

    # 3 prior work
    pw = blank(prs)
    header(pw, "Prior work: reuse and pruning are keyed by pixels",
           "What each does, and what it assumes about camera motion",
           "Full citations on the References backup slide. Venues and years from our related-work audit.", title_size=30)
    rows = [("Work", "What it does", "Relation to camera motion"),
            ("OpenVLA-OFT (Kim et al., 2025; arXiv 2502.19645)", "Fast VLA: parallel decoding, 8-action chunks", "Our policy; recomputes all 512 image tokens"),
            ("VLA-Cache (Xu et al., NeurIPS 2025; arXiv 2502.02175)", "Reuses KV of pixel-static, low-attention tokens", "Same position only"),
            ("Adaptive visual token caching (arXiv 2602.00686)", "Learned cache selection from image and optical flow", "2D motion cue, no 3D address"),
            ("SpecPrune-VLA (2509.05614); KV-Efficient VLA (2509.21354)", "Prune visual tokens; shrink the KV cache", "No cross-view re-addressing that we know of"),
            ("DepthCache (arXiv 2603.10469)", "Depth-guided token merging", "Depth used to compress, not to re-address"),
            ("Kamera (arXiv 2606.23581)", "Position-invariant multimodal KV reuse", "Not robot geometry"),
            ("LIBERO (Liu et al., NeurIPS 2023); LIBERO-Plus (2510.13626)", "Manipulation benchmarks; perturbed variant", "Where we test; harder settings next")]
    table(pw, 609600, 1500000, 10953750, rows, [3900000, 3700000, 3353750], size=12, row_h=560000)

    # 4 gap / hypothesis
    gp = blank(prs)
    header(gp, "The gap: the same pixel no longer shows the same surface",
           "Two consecutive wrist frames; lines show where each surface moved between queries",
           "Simulation replay, LIBERO-Spatial task 0, seed 7 (4 Oct 2026). Correspondence from metric depth and camera pose.",
           title_size=30)
    picture(gp, M / "wrist_correspondence_poster.png", 609600, 1550000, width=6300000)
    gx = 609600 + 6300000 + 300000
    gw = W - 609600 - gx
    text(gp, gx, 1600000, gw, 3000000, [
        ("Pixel-keyed (VLA-Cache)", 17, True, SLATE),
        ("Reuse token i if patch i looks unchanged", 14, False, MUTED),
        ("World-keyed (ours)", 17, True, TEAL),
        ("Reuse a token if its 3D surface is still visible, even at a new token index", 14, False, MUTED)],
        name="Gap text")
    text(gp, gx, 4300000, gw, 1300000,
         [("Hypothesis: world-keyed reuse is safer under camera motion, at a cost low enough to pay off.", 15, True, INK)],
         fill=BAND, anchor=MSO_ANCHOR.MIDDLE, margin=Emu(150000), name="Hypothesis")

    # 6 novelty claimed (replace v1 novelty)
    nv = blank(prs)
    header(nv, "What we contribute", "Claimed contributions; the novelty-achieved table near the end checks each one",
           "Wrist query 3 of the saved capture: 0 tokens reusable in place, 122 transportable, 134 to recompute.")
    claims = [("1", "Per-token validity from depth and pose", "not pixel similarity"),
              ("2", "KV transport", "move cached K/V to the token where the surface now appears"),
              ("3", "Cache-epoch frame contract", "geometry and cache always refer to the same frame"),
              ("4", "Freshness ranking", "inside VLA-Cache's own reuse budget")]
    for i, (n, t, d) in enumerate(claims):
        y = 1600000 + i * 1050000
        text(nv, 609600, y, 620000, 620000, [(n, 20, True, "FFFFFF", PP_ALIGN.CENTER)], fill=TEAL,
             anchor=MSO_ANCHOR.MIDDLE, shape_type=MSO_SHAPE.OVAL, name="Claim chip")
        text(nv, 1380000, y - 30000, 5000000, 900000, [(t, 17, True, INK), (d, 13, False, MUTED)], name="Claim")
    text(nv, 609600, 5800000, 5800000, 450000,
         [("Not new: token caching, depth-aware VLAs, positional KV reuse (see prior work).", 12, False, MUTED)],
         name="Not new")
    picture(nv, M / "geometry_decision_wrist.png", 6700000, 1450000, height=4850000)

    # 7 four questions: add thumbnails to v1 agenda
    ag = O[6]
    for s in ag.shapes:
        if s.name == "Q text":
            s.width = Emu(7300000)
    for i, name in enumerate(("thumb_q1_shift.png", "thumb_q2_freshness.png", "thumb_q3_latency.png",
                              "thumb_q4_sweep.png")):
        picture(ag, M / name, 9050000, 1600000 + i * 1120000, width=2500000)
    set_text(shape(ag, "Subtitle"), "Each answered by one measurement; thumbnails show the evidence slides")

    # 13 what we got
    wg = blank(prs)
    header(wg, "What we got: all key results", None,
           "Live runs on one RTX A6000 at host load 87/64 (engineering, not certification); component studies on an RTX 2080 Ti.")
    rows = [("Result", "Number", "Conditions and n"),
            ("Batched KV copy", "2.82× faster, byte-exact", "30 layers, 27 moves, 64 timed pairs; 26/26 configs exact"),
            ("Wrist mapping vs DIS-FAST", "1.50× faster; DIS more accurate", "0.920 vs 1.384 ms; error 0.863 vs 0.853; 9 pairs"),
            ("Freshness at equal budget", "−30.2% value error, −31.2% key", "603 slots, 9 queries, one episode, offline"),
            ("Validity after camera shift", "62% → 65% → 100% unsafe", "3 / 5 / ≥10 cm and 10° yaw; 0% without shift"),
            ("4.4% vs 0% natural-motion unsafe", "Explained", "Upstream compares a frame with itself; 0 of 695 moved patches reused"),
            ("Live latency", "GeoReuse +12.6 ms vs VLA-Cache", "VLA-Cache −3.3 ms vs full; 6 paired blocks"),
            ("Task success", "100% in every arm", "Up to 20 cm and 10° yaw; 72/72 distinct episodes, Wilson 95–100%")]
    fills = {(r, 1): GREEN for r in (1, 3, 4, 5)}
    fills.update({(2, 1): AMBER, (6, 1): RED, (7, 1): AMBER})
    table(wg, 609600, 1250000, 10953750, rows, [3000000, 3300000, 4653750], size=13, row_h=600000, fills=fills)

    # 14 novelty achieved vs claimed
    na = blank(prs)
    header(na, "Novelty: claimed vs achieved", None, "Status is our own assessment against the evidence in this deck.")
    rows = [("Claimed contribution", "Status", "Evidence"),
            ("Per-token validity from depth and pose", "Demonstrated", "Live in the OpenVLA-OFT loop; flags 62–100% of reuse after a shift"),
            ("KV transport to new token positions", "Partly", "Byte-exact gather/scatter; keys not yet re-rotated for RoPE"),
            ("Cache-epoch frame contract", "Demonstrated", "Explained 4.4% vs 0%: upstream compared each frame with itself"),
            ("Freshness ranking at equal budget", "Partly", "−30% value error, one episode, offline only"),
            ("Faster inference than VLA-Cache", "Not shown", "+12.6 ms per query under load (+2.39 ms idle, October)"),
            ("Higher task success under camera motion", "Not shown", "All arms 100%; nothing to protect on LIBERO-Spatial")]
    st = {"Demonstrated": GREEN, "Partly": AMBER, "Not shown": RED}
    fills = {(i, 1): st[r[1]] for i, r in enumerate(rows) if i}
    table(na, 609600, 1250000, 10953750, rows, [3900000, 1800000, 5253750], size=14, row_h=680000, fills=fills)

    # 15 conclusion: add "left" line under the band of v1's conclusion
    cc = O[13]
    text(cc, 609600, 5700000, 10953750, 500000,
         [("Left: LIBERO-Long / LIBERO-Plus · faster capture · RoPE-correct transport · learned staleness · idle-host timing",
           14, False, MUTED)], name="Left line")

    # references backup
    rf = blank(prs)
    tag(rf, "Backup · References")
    header(rf, "References", None, "arXiv identifiers as recorded in the project's reference audit and baseline pins.")
    refs = ["Kim et al. Fine-tuning vision-language-action models (OpenVLA-OFT). 2025. arXiv:2502.19645",
            "Xu et al. VLA-Cache: efficient VLA manipulation via adaptive token caching. NeurIPS 2025. arXiv:2502.02175",
            "Learning to accelerate VLA models through adaptive visual token caching. 2026. arXiv:2602.00686",
            "SpecPrune-VLA. arXiv:2509.05614          KV-Efficient VLA. arXiv:2509.21354",
            "DepthCache: depth-guided training-free visual token merging for VLA inference. 2026. arXiv:2603.10469",
            "Kamera: unified position-invariant multimodal KV cache for training-free reuse. 2026. arXiv:2606.23581",
            "EfficientVLA: training-free acceleration and compression for VLA models. NeurIPS 2025",
            "Liu et al. LIBERO: benchmarking knowledge transfer for lifelong robot learning. NeurIPS 2023 D&B. arXiv:2306.03310",
            "LIBERO-Plus. arXiv:2510.13626",
            "Kroeger et al. Fast optical flow using dense inverse search (DIS). ECCV 2016. arXiv:1603.03590",
            "Su et al. RoFormer: enhanced transformer with rotary position embedding. arXiv:2104.09864"]
    text(rf, 609600, 1250000, 10953750, 5000000, [(r, 13, False, INK) for r in refs], name="Refs")

    # ------------------------------------------------------------ ordering
    ids = list(prs.slides._sldIdLst)
    oid = {i + 1: ids[i] for i in range(32)}
    MO, PW, GP, NV, WG, NA, RF = ids[32:]
    main_ids = [oid[1], MO, PW, GP, oid[4], NV, oid[6], oid[7], oid[8], oid[9], oid[10], oid[11], WG, NA, oid[13]]
    backup_ids = [oid[14], RF] + [oid[i] for i in range(15, 21)] + [oid[12], oid[2]] + [oid[i] for i in range(21, 33)]
    drop = [oid[3], oid[5]]  # v1 problem and v1 novelty, replaced by the gap and contribution slides
    lst = prs.slides._sldIdLst
    for el in ids:
        lst.remove(el)
    for el in main_ids + backup_ids:
        lst.append(el)
    for el in drop:
        prs.part.drop_rel(el.rId)

    # ------------------------------------------------------------ notes
    slides = list(prs.slides)
    assert len(slides) == 15 + len(backup_ids)
    for i in range(15):
        s = slides[i]
        prev = s.notes_slide.notes_text_frame.text if s.has_notes_slide else ""
        srcs = prev[prev.index("Sources"):] if "Sources" in prev and "Q&A PREP" not in prev[:prev.index("Sources")] else ""
        cum = sum(cues[: i + 1])
        body = f"[{cues[i] // 60}:{cues[i] % 60:02d}, cumulative {cum // 60}:{cum % 60:02d}]\n{SCRIPT[i]}"
        if i == 14:
            body += "\n\nQ&A PREP\n" + "\n".join(f"Q{k + 1}. {q}\nA. {a}" for k, (q, a) in enumerate(v1.QA))
        if srcs:
            body += "\n\n" + srcs
        s.notes_slide.notes_text_frame.text = body
    for s in slides[15:]:
        if not s.has_notes_slide or not s.notes_slide.notes_text_frame.text.strip():
            s.notes_slide.notes_text_frame.text = "Backup slide for questions."
        elif s.notes_slide.notes_text_frame.text.startswith("["):
            t = s.notes_slide.notes_text_frame.text
            s.notes_slide.notes_text_frame.text = "Backup. " + t.split("\n", 1)[1] if "\n" in t else t
    prs.save(OUT)

    words = sum(len(x.split()) for x in SCRIPT)
    md = ["# GeoReuse VLA, final Dec 7 deck v2: script and Q&A", "",
          f"10-minute talk, 15 main slides, {words} spoken words at ~130 words per minute "
          f"({sum(cues) // 60}:{sum(cues) % 60:02d}). Slides after \"Backup\" are for questions only.", "",
          "| # | Slide | Time | Cumulative |", "|---:|---|---:|---:|"]
    cum = 0
    for i in range(15):
        cum += cues[i]
        title = next((x.text_frame.text for x in slides[i].shapes if x.name == "Title"), "Title slide")
        md.append(f"| {i + 1} | {title} | {cues[i] // 60}:{cues[i] % 60:02d} | {cum // 60}:{cum % 60:02d} |")
    md.append("")
    for i, s in enumerate(slides):
        title = next((x.text_frame.text for x in s.shapes if x.name == "Title"), "Title slide")
        md += [f"## {i + 1}. {title}", "", s.notes_slide.notes_text_frame.text.strip(), ""]
    OUT_NOTES.write_text("\n".join(md))
    print("slides", len(slides), "words", words, "cues", cues, "total", sum(cues))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
