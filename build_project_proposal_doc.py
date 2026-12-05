from pathlib import Path

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.style import WD_STYLE_TYPE
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor


OUT = Path("/home/satyam/Documents/AI.703/output/docx/GeoReuse_VLA_Project_Proposal.docx")


def set_run_black(run):
    run.font.color.rgb = RGBColor(0, 0, 0)


def set_cell_border(cell, color="D9D9D9", size="4"):
    tc = cell._tc
    tc_pr = tc.get_or_add_tcPr()
    borders = tc_pr.first_child_found_in("w:tcBorders")
    if borders is None:
        borders = OxmlElement("w:tcBorders")
        tc_pr.append(borders)
    for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
        tag = "w:" + edge
        element = borders.find(qn(tag))
        if element is None:
            element = OxmlElement(tag)
            borders.append(element)
        element.set(qn("w:val"), "single")
        element.set(qn("w:sz"), size)
        element.set(qn("w:space"), "0")
        element.set(qn("w:color"), color)


def set_cell_margins(cell, top=90, start=110, bottom=90, end=110):
    tc = cell._tc
    tc_pr = tc.get_or_add_tcPr()
    tc_mar = tc_pr.first_child_found_in("w:tcMar")
    if tc_mar is None:
        tc_mar = OxmlElement("w:tcMar")
        tc_pr.append(tc_mar)
    for margin, value in (("top", top), ("start", start), ("bottom", bottom), ("end", end)):
        node = tc_mar.find(qn("w:" + margin))
        if node is None:
            node = OxmlElement("w:" + margin)
            tc_mar.append(node)
        node.set(qn("w:w"), str(value))
        node.set(qn("w:type"), "dxa")


def style_paragraph(paragraph, space_after=6, first_line=True):
    fmt = paragraph.paragraph_format
    fmt.space_after = Pt(space_after)
    fmt.line_spacing = 1.08
    if first_line:
        fmt.first_line_indent = Inches(0.25)
    for run in paragraph.runs:
        set_run_black(run)


def add_body(doc, text):
    p = doc.add_paragraph(style="Normal")
    p.add_run(text)
    style_paragraph(p)
    return p


def add_bullet(doc, text):
    p = doc.add_paragraph(style="List Bullet")
    p.add_run(text)
    style_paragraph(p, space_after=3, first_line=False)
    p.paragraph_format.left_indent = Inches(0.25)
    return p


def add_heading(doc, text, level=1):
    p = doc.add_paragraph(style="Heading 1" if level == 1 else "Heading 2")
    p.add_run(text)
    p.paragraph_format.keep_with_next = True
    p.paragraph_format.space_before = Pt(10 if level == 1 else 7)
    p.paragraph_format.space_after = Pt(4)
    p.paragraph_format.line_spacing = 1.0
    for run in p.runs:
        set_run_black(run)
    return p


doc = Document()
section = doc.sections[0]
section.page_width = Inches(8.5)
section.page_height = Inches(11)
section.top_margin = Inches(0.72)
section.bottom_margin = Inches(0.72)
section.left_margin = Inches(0.82)
section.right_margin = Inches(0.82)

styles = doc.styles
normal = styles["Normal"]
normal.font.name = "Arial"
normal._element.rPr.rFonts.set(qn("w:eastAsia"), "Arial")
normal.font.size = Pt(12)
normal.font.color.rgb = RGBColor(0, 0, 0)

for style_name, size in (("Title", 16), ("Heading 1", 14), ("Heading 2", 14)):
    style = styles[style_name]
    style.font.name = "Arial"
    style._element.rPr.rFonts.set(qn("w:eastAsia"), "Arial")
    style.font.size = Pt(size)
    style.font.bold = True
    style.font.color.rgb = RGBColor(0, 0, 0)

for style_name in ("List Bullet", "List Number"):
    style = styles[style_name]
    style.font.name = "Arial"
    style._element.rPr.rFonts.set(qn("w:eastAsia"), "Arial")
    style.font.size = Pt(12)
    style.font.color.rgb = RGBColor(0, 0, 0)

title = doc.add_paragraph(style="Title")
title.alignment = WD_ALIGN_PARAGRAPH.CENTER
title.add_run("GeoReuse VLA Project Proposal")
title.paragraph_format.space_after = Pt(3)
for run in title.runs:
    set_run_black(run)

subtitle = doc.add_paragraph()
subtitle.alignment = WD_ALIGN_PARAGRAPH.CENTER
subtitle.add_run("Geometry Aware Cache Reuse for Faster Robot Inference")
subtitle.paragraph_format.space_after = Pt(10)
subtitle.paragraph_format.line_spacing = 1.0
for run in subtitle.runs:
    run.font.name = "Arial"
    run.font.size = Pt(12)
    set_run_black(run)

info = doc.add_table(rows=4, cols=2)
info.autofit = False
info.columns[0].width = Inches(1.55)
info.columns[1].width = Inches(5.15)
metadata = [
    ("Student", "Satyam Mishra"),
    ("Team member", "____________________________"),
    ("Course", "AI.70300 Systems and Applications of Artificial Intelligence and Machine Learning"),
    ("Deadline", "October 19"),
]
for row, (label, value) in zip(info.rows, metadata):
    for cell in row.cells:
        set_cell_border(cell)
        set_cell_margins(cell)
    row.cells[0].text = label
    row.cells[1].text = value
    for idx, cell in enumerate(row.cells):
        for paragraph in cell.paragraphs:
            paragraph.paragraph_format.space_after = Pt(0)
            paragraph.paragraph_format.line_spacing = 1.0
            for run in paragraph.runs:
                run.font.name = "Arial"
                run.font.size = Pt(12)
                run.font.bold = idx == 0
                set_run_black(run)

add_heading(doc, "1 Motivation", level=1)
add_body(
    doc,
    "Vision language action models can connect a language instruction and a camera image to the next robot movement. The difficulty is that a robot does this repeatedly during one task. It observes the scene, predicts an action, moves, observes again, and repeats the same expensive model computation. This makes inference time part of the robotics problem. A model may be accurate, but if each control step takes too long, the robot can react late or move less smoothly."
)
add_body(
    doc,
    "Our project focuses on a specific source of repeated work. Neighboring camera frames often contain the same table, wall, or object, but camera motion can move that physical region to a different image position. A cache based only on an image-token position can therefore miss a useful reuse opportunity. Reusing an old state after the scene has changed can be worse, because the robot may act on stale information. We want to study whether 3D scene correspondence can make this reuse decision more reliable."
)

add_heading(doc, "2 Proposed Idea", level=1)
add_body(
    doc,
    "We propose GeoReuse VLA, an inference-side method for reusing visual computation according to a physical scene region rather than only according to a token number. The system will compare the current camera observation with a previous observation using depth and camera motion. If a candidate region still represents the same part of the scene, its cached model state can be transported to the new image-token position. If the region is occluded, moved, affected by contact, or too uncertain, the cache entry will be rejected and the model will compute that part again."
)
add_body(
    doc,
    "The main point is not to change the policy training or to claim that every cached state is safe. The point is to build a small runtime layer that makes reuse conditional. The cache will store the source frame, token location, layer information, device and validity information together with the tensor. This gives us a way to inspect why a state was reused and when it was invalidated."
)

add_heading(doc, "3 Planned Approach", level=1)
add_body(
    doc,
    "We will use an OpenVLA style policy and a controlled manipulation benchmark as the first implementation target. The project will be organized as an adapter around the existing inference loop so that the original full-inference path remains available for comparison. The main steps are:"
)
add_bullet(doc, "Build a baseline path that records frame inputs, model time, end-to-end control-loop time, and the relevant cache state without changing the policy.")
add_bullet(doc, "Use depth and camera pose to project a candidate region from the earlier frame into the current view and compare its position and local geometry.")
add_bullet(doc, "Move or copy only the selected neural state to the current token location, while keeping the source metadata and a validity epoch attached to it.")
add_bullet(doc, "Add conservative invalidation checks for depth disagreement, large pose changes, occlusion, robot interaction, and low correspondence confidence.")
add_bullet(doc, "Keep a simple fallback to full inference when the checks fail. This makes the system easier to debug and prevents a cache decision from silently changing the task input.")

add_heading(doc, "4 Feasibility and Milestones", level=1)
add_body(
    doc,
    "The project is feasible for the course because it starts with one model, one benchmark setting, and an inference-time modification. We do not need to train a new 7-billion-parameter policy. The existing model and baseline runtime give us a reference path, while the cache logic can first be tested with recorded observations before it is connected to a live GPU run."
)
add_bullet(doc, "Milestone 1: reproduce the baseline control loop and record matched timing and action outputs.")
add_bullet(doc, "Milestone 2: implement the geometry correspondence and cache metadata checks on saved frame pairs.")
add_bullet(doc, "Milestone 3: connect the accepted correspondence to layer-wise state transport and test rollback to the original state.")
add_bullet(doc, "Milestone 4: compare full inference, a simple temporal cache, and GeoReuse on the same inputs and hardware.")
add_bullet(doc, "Milestone 5: summarize useful reuse, stale reuse, action differences, task results, and timing overhead, including cases where the method falls back to full inference.")

add_heading(doc, "5 Evaluation Plan", level=1)
add_body(
    doc,
    "The evaluation will use matched conditions. The same model checkpoint, task inputs, random seeds where applicable, warm-up procedure, GPU, software environment, and timing boundaries will be used for the compared methods. We will not treat a higher cache-hit rate as success by itself. A reuse event is useful only if it reduces computation without causing an unacceptable action or task result change."
)
add_body(
    doc,
    "We will compare three main conditions: full policy inference, a position-based temporal reuse baseline, and GeoReuse VLA. The primary measurements will be end-to-end control-loop latency, model-only GPU latency, cache hit rate, useful reuse rate, stale or rejected reuse, action difference from the full baseline, and task success. We will also record the overhead of depth projection, correspondence checks, cache movement, and synchronization. This is important because a method that saves model operations can still be slower if its bookkeeping costs too much."
)
add_body(
    doc,
    "Our expected result is not that GeoReuse will reuse everything. We expect the benefit to depend on camera motion and scene interaction. The method would be useful if it gives lower latency in stable or moderately changing views, rejects reuse during risky changes, and keeps task behavior close to the full-inference baseline. If the geometry checks cost more than the saved computation, or if action differences remain large, we will report that limitation and use it to refine the design rather than hiding it."
)

add_heading(doc, "6 Expected Contribution", level=1)
add_body(
    doc,
    "This project aims to provide a practical way to study cross-view computation reuse in VLA inference. The contribution is a geometry-addressed cache protocol with explicit transport and invalidation rules, together with a matched evaluation of speed, reuse quality, and robot behavior. The project is intentionally narrow enough for the assignment: it focuses on whether physical scene correspondence can make temporal reuse safer and more useful in a closed-loop robot inference system."
)

for paragraph in doc.paragraphs:
    for run in paragraph.runs:
        set_run_black(run)

OUT.parent.mkdir(parents=True, exist_ok=True)
doc.save(OUT)
print(OUT)
