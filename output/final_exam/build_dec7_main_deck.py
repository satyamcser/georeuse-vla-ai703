#!/usr/bin/env python3
"""Build the tightened Dec 7 main deck from the 17-slide Dec 7 comparator deck.

Main: title, bottom line, method, evidence, live runs, closing. Backup: copy-kernel
details (old slides 5-7) and wrist value transport (old 8). Old slide 15 (historical
policy gap) is merged into the live 3-arm slide. The 17-slide source is not modified.

Usage: python3 build_dec7_main_deck.py   (run from the repository root)
"""

from __future__ import annotations

import copy
import re
from pathlib import Path

from pptx import Presentation
from pptx.util import Emu, Pt

SRC = Path("output/final_exam/GeoReuse_VLA_Comparator_Presentation_Dec7.pptx")
SRC_NOTES = Path("output/final_exam/GeoReuse_VLA_Comparator_Dec7_Speaker_Notes.md")
OUT = Path("output/final_exam/GeoReuse_VLA_Presentation_Dec7_Main.pptx")
OUT_NOTES = Path("output/final_exam/GeoReuse_VLA_Presentation_Dec7_Main_Speaker_Notes.md")

# Final order, as 1-based slide numbers of the source deck; "BL" = bottom-line slide,
# "BK" = backup divider.
ORDER = [1, "BL", 3, 4, 2, 9, 10, 11, 14, 12, 13, 16, 17, "BK", 5, 6, 7, 8]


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


def clone_autoshape_slide(prs, src):
    """Clone a slide made only of autoshapes (no relationships) to the end."""
    new = prs.slides.add_slide(src.slide_layout)
    for s in list(new.shapes):
        s._element.getparent().remove(s._element)
    for s in src.shapes:
        assert s.shape_type == 1, "clone supports autoshapes only"
        new.shapes._spTree.append(copy.deepcopy(s._element))
    return new


def main() -> int:
    prs = Presentation(SRC)
    src = list(prs.slides)
    assert len(src) == 17
    closing = src[16]

    # Bottom-line slide, cloned from the closing slide.
    bl = clone_autoshape_slide(prs, closing)
    set_text(shape(bl, "Title"), "Bottom line: geometry-aware reuse did not pay off")
    set_text(shape(bl, "Subtitle"), "LIBERO-Spatial, OpenVLA-OFT, live runs on 5 December 2026")
    set_text(shape(bl, "Demand label"), "GeoReuse vs VLA-Cache, per query (loaded host)")
    set_text(shape(bl, "Scenario label"), "VLA-Cache vs full inference: all the room there was")
    set_text(shape(bl, "Break-even label"), "Success in every arm, including camera shifts")
    set_text(shape(bl, "Budget context"),
             "The components work in isolation. End to end, this benchmark left nothing to win.")
    bl.notes_slide.notes_text_frame.text = (
        "Notes\nStart with the answer, then show how we got there. On LIBERO-Spatial, geometry-aware "
        "reuse paid off neither in speed nor in success.\nSpeed: in the live 3-arm run GeoReuse was "
        "12.6 ms per query slower than VLA-Cache, and VLA-Cache itself was only 3.3 ms faster than full "
        "inference. Engineering run on a loaded host (87 on 64 cores), not certification.\nSuccess: every "
        "arm succeeded in every episode, including 3 and 5 cm camera shifts that made about two thirds of "
        "VLA-Cache's primary reuse geometry-unsafe.\nThe rest of the talk: what geometry does, what the "
        "components achieved, and why that did not add up end to end.\n\nSources\n"
        "runs/dec7-taskc-matched3-20261205T084057Z/result.json\n"
        "runs/dec7-shift-capture-62-20261205T085159Z/result.json")

    # Backup divider, cloned from the closing slide and stripped to title + subtitle.
    bk = clone_autoshape_slide(prs, closing)
    for s in list(bk.shapes):
        if s.name not in ("Title", "Subtitle"):
            s._element.getparent().remove(s._element)
    t, st = shape(bk, "Title"), shape(bk, "Subtitle")
    set_text(t, "Backup")
    t.top, t.height = Emu(2552700), Emu(990600)
    t.text_frame.paragraphs[0].runs[0].font.size = Pt(44)
    set_text(st, "Copy-kernel details and wrist value transport")
    st.top = Emu(3600450)
    bk.notes_slide.notes_text_frame.text = (
        "Notes\nBackup slides for questions about the batched copy kernel and wrist value transport.")

    # Merge old slide 15 (historical gap) into the live 3-arm slide.
    live = src[15]
    set_text(shape(live, "Scaling qualification"),
             "Idle-host history: +2.39 ms (208.36 vs 205.97 ms, 24/24 each). Load likely inflates CPU geometry.")
    n = live.notes_slide.notes_text_frame.text
    marker = "\n\nSources"
    i = n.index(marker)
    live.notes_slide.notes_text_frame.text = (
        n[:i] + "\nHistory, formerly its own slide: in the 3 October paired cache-epoch profile on an idle "
        "host, official VLA-Cache took 205.97 ms and GeoReuse 208.36 ms per warmed query, a +2.39 ms gap, "
        "with 24 of 24 successes each. Under today's load the gap grew to +12.6 ms." + n[i:]
        + "\nanalysis/stage1_paired_cache_epoch_production_20261003_report.md")

    # Fix cross-references that depended on old slide numbers.
    harm, shift = src[11], src[12]
    set_text(shape(harm, "Protocol note"),
             "¹ Upstream VLA-Cache compared each frame with itself, so its static test could not see "
             "motion. With cache-epoch frames the share is 0% (next slide).")
    shift.notes_slide.notes_text_frame.text = shift.notes_slide.notes_text_frame.text.replace(
        "on slide 12", "on the previous slide")

    # Reorder and drop old slide 15.
    id_lst = prs.slides._sldIdLst
    ids = list(id_lst)
    by_key = {i + 1: ids[i] for i in range(17)}
    by_key["BL"], by_key["BK"] = ids[17], ids[18]
    drop = ids[14]
    for el in ids:
        id_lst.remove(el)
    for key in ORDER:
        id_lst.append(by_key[key])
    prs.part.drop_rel(drop.rId)
    prs.save(OUT)

    build_notes()
    print("slides", len(ORDER))
    return 0


def build_notes() -> None:
    text = SRC_NOTES.read_text()
    parts = re.split(r"^## (\d+)\. ", text, flags=re.M)
    sections = {int(parts[i]): "## {n}. " + parts[i + 1].rstrip() + "\n" for i in range(1, len(parts), 2)}
    extra = {
        "BL": "## {n}. Bottom line: geometry-aware reuse did not pay off\n\n"
              "- Start with the answer. On LIBERO-Spatial, geometry-aware reuse paid off neither in speed "
              "nor in success.\n- Speed: GeoReuse +12.6 ms per query vs VLA-Cache in the live 3-arm run; "
              "VLA-Cache only −3.3 ms vs full inference. Engineering run, host load 87/64, not certification.\n"
              "- Success: every arm succeeded in every episode, including 3 and 5 cm camera shifts that made "
              "about two thirds of VLA-Cache's primary reuse geometry-unsafe.\n- The rest of the talk: what "
              "geometry does, what the components achieved, and why it did not add up end to end.\n\n"
              "**Evidence**\n\n- `runs/dec7-taskc-matched3-20261205T084057Z/result.json`\n"
              "- `runs/dec7-shift-capture-62-20261205T085159Z/result.json`\n",
        "BK": "## {n}. Backup\n\n- Backup slides for questions about the batched copy kernel and wrist "
              "value transport.\n",
    }
    s16 = sections[16]
    s16 = s16.replace(
        "\n\n**Evidence**",
        "\n- History, formerly its own slide: in the 3 October paired cache-epoch profile on an idle host, "
        "official VLA-Cache took 205.97 ms and GeoReuse 208.36 ms per warmed query (+2.39 ms), with 24 of "
        "24 successes each. Under today's load the gap grew to +12.6 ms.\n\n**Evidence**", 1)
    s16 = s16.rstrip("\n") + "\n- `analysis/stage1_paired_cache_epoch_production_20261003_report.md`\n"
    sections[16] = s16
    sections[13] = sections[13].replace("on slide 12", "on the previous slide")
    out = ["# GeoReuse VLA, Dec 7 main deck\n\nSpeaker notes for the tightened 7 December 2026 "
           "presentation. Slides after \"Backup\" are for questions only.\n"]
    for n, key in enumerate(ORDER, 1):
        body = extra[key] if key in extra else sections[key]
        body = re.sub(r"^## (\{n\}|\d+)\. ", f"## {n}. ", body, count=1)
        out.append(body)
    OUT_NOTES.write_text("\n".join(out))


if __name__ == "__main__":
    raise SystemExit(main())
