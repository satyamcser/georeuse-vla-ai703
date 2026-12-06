#!/usr/bin/env python3
"""Build v3 of the final Dec 7 deck: v2 plus the recorded shift rollouts as their own slide
right after the Q4 sweep slide, with the spoken script re-timed to stay within 10:00.
v2 is read, not modified. Run from the repository root."""

from __future__ import annotations

import importlib.util
from pathlib import Path

from pptx import Presentation
from pptx.util import Emu

HERE = Path("output/final_exam")
spec = importlib.util.spec_from_file_location("v2", HERE / "build_final_dec7_deck_v2.py")
v2 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(v2)
v1 = v2.v1

SRC = HERE / "GeoReuse_VLA_Final_Dec7_v2.pptx"
OUT = HERE / "GeoReuse_VLA_Final_Dec7_v3.pptx"
OUT_NOTES = HERE / "GeoReuse_VLA_Final_Dec7_v3_Speaker_Notes.md"
VIDEO = HERE / "media" / "shift_rollouts_task0_seed7.mp4"
POSTER = HERE / "media" / "shift_rollouts_poster.png"
W = 12192000

NEW = ("Here is what that looks like. Three rollouts we recorded today, same task and seed. "
       "Left, no shift. Middle, the camera moves 20 centimetres. Right, it turns 10 degrees. "
       "From query two, every token VLA-Cache reuses on the head camera is geometry-unsafe: 99 of 99, and 77 of 77. "
       "And all three still finish the task.")

TRIMS = [
    (2, " LIBERO is the benchmark we use, and LIBERO-Plus adds perturbations we want to try next. The full references are in the backup.",
     " The full references are in the backup."),
    (11, "The shift did change behaviour: episode lengths changed. It never changed the outcome. ", ""),
    (12, " Green cells are wins, amber are mixed, red are losses.", ""),
    (0, " Short answer: geometry detects stale reuse very well, but on our benchmark it did not pay off.",
     " Short answer: geometry detects stale reuse, but here it did not pay off."),
]


def main() -> int:
    script = list(v2.SCRIPT)
    for i, old, new in TRIMS:
        assert old in script[i], (i, old[:40])
        script[i] = script[i].replace(old, new)
    script.insert(12, NEW)  # after Q4 sweep (index 11)
    cues = [int(5 * round(len(x.split()) * 60 / 130 / 5)) for x in script]

    prs = Presentation(SRC)
    slides = list(prs.slides)
    assert len(slides) == 37
    vs = v1.blank(prs)
    v1.tag(vs, "Q4 · Outcomes")
    v1.header(vs, "Recorded today: camera moves, robot still succeeds",
              "Head camera, LIBERO-Spatial task 0, seed 7, VLA-Cache; camera changed after query 1",
              "Simulation rollouts recorded 6 Dec 2026 on one RTX A6000 (.62 GPU 7); one frame per policy query, playback illustrative. "
              "Unsafe counts from the same runs' geometry trace.")
    vw = 9700000
    vh = int(vw * 510 / 1056)
    vs.shapes.add_movie(str(VIDEO), Emu((W - vw) // 2), Emu(1500000), Emu(vw), Emu(vh),
                        poster_frame_image=str(POSTER), mime_type="video/mp4")

    lst = prs.slides._sldIdLst
    ids = list(lst)
    new_el = ids[-1]
    lst.remove(new_el)
    lst.insert(12, new_el)  # 0-based position 12 = slide 13, right after the Q4 sweep slide

    slides = list(prs.slides)
    for i in range(16):
        s = slides[i]
        prev = s.notes_slide.notes_text_frame.text if s.has_notes_slide else ""
        srcs = ""
        if "Sources" in prev and "Q&A PREP" not in prev:
            srcs = prev[prev.index("Sources"):]
        if i == 12:
            srcs = "Sources\nartifacts/remote/shift-record-62gpu7-20261206T1350Z\nanalysis/dec7_shift_rollout_video.py"
        cum = sum(cues[: i + 1])
        body = f"[{cues[i] // 60}:{cues[i] % 60:02d}, cumulative {cum // 60}:{cum % 60:02d}]\n{script[i]}"
        if i == 15:
            body += "\n\nQ&A PREP\n" + "\n".join(f"Q{k + 1}. {q}\nA. {a}" for k, (q, a) in enumerate(v1.QA))
        if srcs:
            body += "\n\n" + srcs
        s.notes_slide.notes_text_frame.text = body
    prs.save(OUT)

    words = sum(len(x.split()) for x in script)
    md = ["# GeoReuse VLA, final Dec 7 deck v3: script and Q&A", "",
          f"10-minute talk, 16 main slides, {words} spoken words at ~130 words per minute "
          f"({sum(cues) // 60}:{sum(cues) % 60:02d}). Slides after \"Backup\" are for questions only.", "",
          "| # | Slide | Time | Cumulative |", "|---:|---|---:|---:|"]
    cum = 0
    for i in range(16):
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
