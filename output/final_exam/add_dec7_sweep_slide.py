#!/usr/bin/env python3
"""Insert the camera-shift size-sweep slide after the measured shift slide of the 17-slide
Dec 7 deck and update the closing and live-run wording for the sweep (run from repo root).
The main deck is then rebuilt from this deck by build_dec7_main_deck.py."""

from __future__ import annotations

import copy
from pathlib import Path

from pptx import Presentation

DECK = Path("output/final_exam/GeoReuse_VLA_Comparator_Presentation_Dec7.pptx")
CHART = Path("runs/dec7-shift-sweep-62-20261206/shift_sweep_chart.png")
SHIFT_TITLE = "Shift made most reuse geometry-unsafe, yet success held"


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


NOTES = """Notes
The overnight sweep asks whether larger camera changes finally cost success. After query 1 of every episode we moved the agentview camera along world x by 3, 5, 10 or 20 cm, or yawed it 10 degrees, and left it there for the rest of the episode. Full inference, VLA-Cache and GeoReuse ran on tasks 0, 1, 2 and 9.
Right panel: at the first shifted query, 62% of VLA-Cache's final reused primary tokens were geometry-unsafe at 3 cm and 65% at 5 cm. At 10 cm, 20 cm and the 10-degree yaw, every one was unsafe (1,149, 1,158 and 939 tokens). With no shift, none were.
Left panel: every episode succeeded in every arm and condition. Seeds 7, 11 and 13 replayed byte-identical rollouts, because the policy is deterministic and LIBERO uses the same initial state, so each cell has 4 distinct episodes (Wilson 51 to 100 percent). Pooled, 72 of 72 distinct episodes succeeded (95 to 100 percent), and 60 of 60 under a shift (94 to 100 percent).
So on LIBERO-Spatial even fully stale primary reuse did not cost success. The camera change does alter behaviour: full-inference episode lengths changed with the shift. It just did not change the outcome.
Latency: no consistent arm ordering. Means of condition means were 173.4 ms full, 176.8 ms VLA-Cache and 174.4 ms GeoReuse, with per-condition pairs swinging by about 10 ms either way. Geometry tracing was on in every arm and the host load was 87 on 64 cores, so these do not replace the Task C timing.
Engineering run, not certification.

Sources
runs/dec7-shift-sweep-62-20261206/result.md
runs/dec7-shift-sweep-62-20261206/result.json
artifacts/remote/shift-sweep-62gpu7-20261205T1400Z
analysis/shift_sweep_report.py"""


def main() -> int:
    prs = Presentation(DECK)
    slides = list(prs.slides)
    assert len(slides) == 17, len(slides)
    idx = next(i for i, s in enumerate(slides)
               if any(x.name == "Title" and x.text_frame.text == SHIFT_TITLE for x in s.shapes))
    src = slides[idx]
    new = prs.slides.add_slide(src.slide_layout)
    for s in list(new.shapes):
        s._element.getparent().remove(s._element)
    for s in src.shapes:
        if s.name != "Chart":
            new.shapes._spTree.append(copy.deepcopy(s._element))
    old = shape(src, "Chart")
    pic = new.shapes.add_picture(str(CHART), old.left, old.top, old.width, old.height)
    pic.name = "Chart"
    set_text(shape(new, "Title"), "Even 20 cm shifts and a 10° yaw did not cost success")
    set_text(shape(new, "Subtitle"),
             "Agentview changed once after query 1, tasks 0/1/2/9, full / VLA-Cache / GeoReuse")
    set_text(shape(new, "Source"), "Camera-shift size sweep on one RTX A6000, 5 December 2026. "
             "Engineering run, host load 87/64, not certification.")
    set_text(shape(new, "Scaling comparison"),
             "Primary unsafe 62% at 3 cm, 100% at ≥10 cm and yaw   •   72/72 succeeded")
    set_text(shape(new, "Scaling qualification"),
             "Seeds replayed identical rollouts: n=4 per cell (Wilson 51–100%), pooled 72/72 (95–100%).")
    new.notes_slide.notes_text_frame.text = NOTES
    # Move the new slide right after the shift slide.
    lst = prs.slides._sldIdLst
    el = list(lst)[-1]
    lst.remove(el)
    lst.insert(idx + 1, el)

    slides = list(prs.slides)
    closing, live = slides[17], slides[16]
    assert shape(closing, "Title").text_frame.text.startswith("On LIBERO-Spatial")
    set_text(shape(closing, "Break-even label"), "Success in every episode, up to 20 cm and 10° yaw")
    n = closing.notes_slide.notes_text_frame.text
    old_s = ("Success: every arm succeeded in every episode, 72 of 72 in the matched run and 28 of 28 in the "
             "shift capture, including 3 and 5 cm camera shifts that made about two thirds of VLA-Cache's "
             "primary reuse geometry-unsafe.")
    assert old_s in n, "closing notes changed"
    closing.notes_slide.notes_text_frame.text = n.replace(old_s, (
        "Success: every arm succeeded in every episode, including the overnight sweep up to 20 cm shifts "
        "and a 10-degree yaw, where all of VLA-Cache's primary reuse was geometry-unsafe. Seeds replay "
        "identical rollouts, so that is 4 distinct episodes per arm and condition, 72 of 72 pooled."))
    assert shape(live, "Title").text_frame.text.startswith("Live 3-arm run")
    n = live.notes_slide.notes_text_frame.text
    i = n.index("\n\nSources")
    live.notes_slide.notes_text_frame.text = n[:i] + (
        "\nSeeds 7, 11 and 13 replayed identical rollouts (same episode lengths per arm), so 24 of 24 is "
        "4 distinct episodes per arm repeated six times; the repeats are timing repeats.") + n[i:]
    prs.save(DECK)
    print("inserted at slide", idx + 2, "total", len(prs.slides))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
