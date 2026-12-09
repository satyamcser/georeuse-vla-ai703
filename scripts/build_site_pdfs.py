#!/usr/bin/env python3
"""Make sanitized public copies of the final deck and report, and export them to PDF for site/.

Removes lab host identifiers, GPU indices, load figures, internal run-root names and the private
repository name. Originals are not modified. Run from the repository root with python-pptx and
python-docx available; needs LibreOffice (soffice) on PATH.

Usage: build_site_pdfs.py <scratch_dir>
"""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

REPL = [
    (r"\s*\(lab host \.62, GPU 7\)", " (shared lab host)"),
    (r"\s*\(\.62,? GPU ?7\)", ""),
    (r"on a shared lab host \(\.62, GPU 7\)", "on a shared lab host"),
    (r"at host load 87/64", "on a shared, heavily loaded host"),
    (r"host load 87/64", "shared, heavily loaded host"),
    (r"1-minute load ≈ 87 on 64 cores during all December live runs", "Shared, heavily loaded host during all December live runs"),
    (r"1-minute load mean [\d.]+ on 64 cores during the live 3-arm run; the 75% admission rule was waived by the owner",
     "Shared, heavily loaded host during the live runs"),
    (r"The host load averaged [\d.]+ on 64 cores, which", "The host was shared and heavily loaded, which"),
    (r"a 1-minute load of about \d+ on 64 cores", "a shared, heavily loaded host"),
    (r"Owner waived the 75% host-load rule and Stage 1 gates 4, 6 and 8 for these runs\.", "Engineering runs, not certification."),
    (r"\s*\(?private repository satyamcser/georeuse-vla-ai703\)?", ""),
    (r"Mirrored raw run roots .*", "Raw run folders were mirrored from the lab host and verified against its SHA-256 lists; they are not published."),
    (r"Final technical report\s+·\s+Satyam Mishra\s+·\s+AI\.703\s+·\s+December 2026",
     "Final technical report · Satyam Mishra · Instructor (Lecturer): Prof. Dr. Sehoon Kim (김세훈) · Course: AI.70300 Systems and Applications of Artificial Intelligence and Machine Learning, Fall 2026, KAIST"),
    (r"62gpu7", "a6000"),
    (r"shift-capture-62-", "shift-capture-"),
    (r"shift-sweep-62-", "shift-sweep-"),
]


def clean(text: str) -> str:
    for a, b in REPL:
        text = re.sub(a, b, text)
    return text


def fix_runs(paragraph) -> None:
    for r in paragraph.runs:
        new = clean(r.text)
        if new != r.text:  # never rewrite untouched runs: that would drop embedded pictures
            r.text = new
    full = "".join(r.text for r in paragraph.runs)
    if clean(full) != full and paragraph.runs:  # pattern spans runs: collapse into the first run
        paragraph.runs[0].text = clean(full)
        for r in paragraph.runs[1:]:
            if r.text:
                r.text = ""


def deck(src: Path, dst: Path) -> None:
    import copy
    from pptx import Presentation
    from pptx.util import Emu
    p = Presentation(src)
    author = next(sh for sh in p.slides[0].shapes if sh.name == "Author and date")
    paras = author.text_frame.paragraphs
    assert [x.text for x in paras] == ["Satyam Mishra", "7 December 2026"], [x.text for x in paras]
    for text in ("Instructor (Lecturer): Prof. Dr. Sehoon Kim (김세훈)", "Systems and Applications of AI and ML", "AI.70300, Fall 2026, KAIST"):
        new = copy.deepcopy(paras[1]._p)
        paras[1]._p.addprevious(new)
        new_runs = new.findall("{http://schemas.openxmlformats.org/drawingml/2006/main}r")
        new_runs[0].find("{http://schemas.openxmlformats.org/drawingml/2006/main}t").text = text
    author.top = Emu(author.top - 750000)
    author.height = Emu(author.height + 750000)
    author.width = Emu(5400000)
    for s in p.slides:
        for sh in s.shapes:
            frames = [sh.text_frame] if sh.has_text_frame else []
            if sh.has_table:
                frames += [c.text_frame for r in sh.table.rows for c in r.cells]
            for tf in frames:
                for para in tf.paragraphs:
                    fix_runs(para)
        if s.has_notes_slide:
            s.notes_slide.notes_text_frame.text = ""
    p.core_properties.author = "Satyam Mishra"
    p.core_properties.title = "GeoReuse-VLA slides"
    p.core_properties.last_modified_by = "Satyam Mishra"
    p.save(dst)


def report(src: Path, dst: Path) -> None:
    import docx
    d = docx.Document(src)
    # The public copy drops the internal commit list (its subjects mention decks and notes).
    for t in list(d.tables):
        if t.cell(0, 0).text.strip() == "Commit":
            t._tbl.getparent().remove(t._tbl)
    for para in list(d.paragraphs):
        if para.text.startswith("Table 6. Commits"):
            para._p.getparent().remove(para._p)
    paras = list(d.paragraphs)
    for t in d.tables:
        for r in t.rows:
            for c in r.cells:
                paras += c.paragraphs
    for para in paras:
        fix_runs(para)
    d.core_properties.author = "Satyam Mishra"
    d.core_properties.title = "GeoReuse-VLA technical report"
    d.core_properties.last_modified_by = "Satyam Mishra"
    d.save(dst)


def main() -> int:
    scratch = Path(sys.argv[1])
    scratch.mkdir(parents=True, exist_ok=True)
    d_pptx = scratch / "GeoReuse_VLA_Deck.pptx"
    d_docx = scratch / "GeoReuse_VLA_Report.docx"
    deck(Path("output/final_exam/GeoReuse_VLA_Final_Dec7_v3.pptx"), d_pptx)
    report(Path("output/report/GeoReuse_VLA_Final_Report.docx"), d_docx)
    for f in (d_pptx, d_docx):
        subprocess.run(["soffice", f"-env:UserInstallation=file://{scratch}/lo", "--headless", "--convert-to", "pdf",
                        "--outdir", "site/assets/pdf", str(f)], check=True, capture_output=True, timeout=600)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
