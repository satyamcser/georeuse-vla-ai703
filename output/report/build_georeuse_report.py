from pathlib import Path
from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
from docx.enum.section import WD_SECTION
from docx.oxml import OxmlElement
from docx.oxml.ns import qn


ROOT = Path('/home/satyam/Documents/AI.703')
OUT = ROOT / 'output' / 'report'
OUT.mkdir(parents=True, exist_ok=True)
REPORT = OUT / 'GeoReuse_VLA_Detailed_Technical_Report.docx'
FIGURES = OUT / 'figures'


BLACK = RGBColor(0, 0, 0)
GRAY = 'D9D9D9'
PALE = 'F2F2F2'
PALE_BLUE = 'D9E2F3'


def set_cell_shading(cell, fill):
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = tc_pr.find(qn('w:shd'))
    if shd is None:
        shd = OxmlElement('w:shd')
        tc_pr.append(shd)
    shd.set(qn('w:fill'), fill)


def set_cell_border(cell, **kwargs):
    tc = cell._tc
    tc_pr = tc.get_or_add_tcPr()
    borders = tc_pr.first_child_found_in('w:tcBorders')
    if borders is None:
        borders = OxmlElement('w:tcBorders')
        tc_pr.append(borders)
    for edge in ('top', 'left', 'bottom', 'right', 'insideH', 'insideV'):
        if edge in kwargs:
            edge_data = kwargs.get(edge)
            tag = 'w:{}'.format(edge)
            element = borders.find(qn(tag))
            if element is None:
                element = OxmlElement(tag)
                borders.append(element)
            for key in ['val', 'sz', 'space', 'color']:
                if key in edge_data:
                    element.set(qn('w:{}'.format(key)), str(edge_data[key]))


def set_run_font(run, name='Arial', size=12, bold=False, italic=False):
    run.font.name = name
    run._element.get_or_add_rPr().rFonts.set(qn('w:ascii'), name)
    run._element.get_or_add_rPr().rFonts.set(qn('w:hAnsi'), name)
    run.font.size = Pt(size)
    run.font.color.rgb = BLACK
    run.bold = bold
    run.italic = italic


def set_para_spacing(paragraph, before=0, after=6, line=1.08):
    fmt = paragraph.paragraph_format
    fmt.space_before = Pt(before)
    fmt.space_after = Pt(after)
    fmt.line_spacing = line


def clear_paragraph_borders(paragraph):
    p_pr = paragraph._p.get_or_add_pPr()
    borders = p_pr.find(qn('w:pBdr'))
    if borders is not None:
        p_pr.remove(borders)


def clear_style_borders(style):
    p_pr = style._element.get_or_add_pPr()
    borders = p_pr.find(qn('w:pBdr'))
    if borders is not None:
        p_pr.remove(borders)


def add_paragraph(doc, text='', style=None, before=0, after=6, line=1.08, align=None):
    p = doc.add_paragraph(style=style)
    if text:
        r = p.add_run(text)
        set_run_font(r)
    set_para_spacing(p, before, after, line)
    if align is not None:
        p.alignment = align
    return p


def add_heading(doc, text, level=1):
    p = doc.add_paragraph(style=f'Heading {level}')
    r = p.add_run(text)
    set_run_font(r, size=16 if level == 1 else 14, bold=True)
    p.paragraph_format.keep_with_next = True
    set_para_spacing(p, before=10 if level == 1 else 8, after=4, line=1.0)
    return p


def add_bullet(doc, text, level=0):
    p = doc.add_paragraph(style='List Bullet' if level == 0 else 'List Bullet 2')
    r = p.add_run(text)
    set_run_font(r)
    set_para_spacing(p, before=0, after=3, line=1.05)
    return p


def add_numbered(doc, number, text):
    p = doc.add_paragraph()
    r = p.add_run(f'{number}. {text}')
    set_run_font(r)
    set_para_spacing(p, before=0, after=3, line=1.05)
    return p


def add_table(doc, headers, rows, widths=None, font_size=9.5):
    table = doc.add_table(rows=1, cols=len(headers))
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.style = 'Table Grid'
    hdr = table.rows[0].cells
    for i, h in enumerate(headers):
        hdr[i].text = ''
        p = hdr[i].paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        set_para_spacing(p, 0, 0, 1.0)
        r = p.add_run(h)
        set_run_font(r, size=font_size, bold=True)
        set_cell_shading(hdr[i], PALE_BLUE)
        hdr[i].vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
    for ri, row in enumerate(rows):
        cells = table.add_row().cells
        for ci, value in enumerate(row):
            cells[ci].text = ''
            p = cells[ci].paragraphs[0]
            set_para_spacing(p, 0, 0, 1.0)
            r = p.add_run(str(value))
            set_run_font(r, size=font_size)
            if ri % 2 == 1:
                set_cell_shading(cells[ci], PALE)
            cells[ci].vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
    for row in table.rows:
        for cell in row.cells:
            set_cell_border(cell, top={'val':'single','sz':'4','color':GRAY}, bottom={'val':'single','sz':'4','color':GRAY}, left={'val':'single','sz':'4','color':GRAY}, right={'val':'single','sz':'4','color':GRAY})
    if widths:
        for row in table.rows:
            for i, width in enumerate(widths):
                row.cells[i].width = Inches(width)
    doc.add_paragraph().paragraph_format.space_after = Pt(2)
    return table


def add_formula(doc, text):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    set_para_spacing(p, before=4, after=8, line=1.0)
    r = p.add_run(text)
    set_run_font(r, name='Courier New', size=10.5)
    return p


def add_figure_image(doc, filename, width_inches=7.0):
    """Insert a rendered visual diagram centered at a readable physical size."""
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    set_para_spacing(p, before=2, after=7, line=1.0)
    run = p.add_run()
    run.add_picture(str(FIGURES / filename), width=Inches(width_inches))
    return p


def add_source(doc, label, path_or_url):
    p = doc.add_paragraph()
    set_para_spacing(p, after=3, line=1.0)
    r1 = p.add_run(label + ' ')
    set_run_font(r1, size=9.5, bold=True)
    r2 = p.add_run(str(path_or_url))
    set_run_font(r2, size=9.5)
    return p


def add_page_break(doc):
    doc.add_page_break()


def configure_styles(doc):
    styles = doc.styles
    normal = styles['Normal']
    normal.font.name = 'Arial'
    normal._element.rPr.rFonts.set(qn('w:ascii'), 'Arial')
    normal._element.rPr.rFonts.set(qn('w:hAnsi'), 'Arial')
    normal.font.size = Pt(12)
    normal.font.color.rgb = BLACK
    for name, size in [('Title', 20), ('Heading 1', 16), ('Heading 2', 14), ('Heading 3', 12)]:
        style = styles[name]
        clear_style_borders(style)
        style.font.name = 'Arial'
        style._element.rPr.rFonts.set(qn('w:ascii'), 'Arial')
        style._element.rPr.rFonts.set(qn('w:hAnsi'), 'Arial')
        style.font.size = Pt(size)
        style.font.bold = True
        style.font.color.rgb = BLACK


def add_footer(section):
    footer = section.footer
    p = footer.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.text = ''
    r = p.add_run('GeoReuse VLA Technical Report | Satyam Mishra')
    set_run_font(r, size=9)


def build():
    doc = Document()
    configure_styles(doc)
    section = doc.sections[0]
    section.top_margin = Inches(0.72)
    section.bottom_margin = Inches(0.68)
    section.left_margin = Inches(0.78)
    section.right_margin = Inches(0.78)
    add_footer(section)

    # Title page
    p = doc.add_paragraph(style='Title')
    clear_paragraph_borders(p)
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run('GeoReuse VLA Detailed Technical Report')
    set_run_font(r, size=20, bold=True)
    set_para_spacing(p, before=90, after=12, line=1.0)
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run('Geometry-aware key-value reuse for efficient vision-language-action inference')
    set_run_font(r, size=13, italic=True)
    set_para_spacing(p, after=28, line=1.0)
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run('Prepared for the final exam and project review')
    set_run_font(r, size=12)
    set_para_spacing(p, after=6, line=1.0)
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run('Satyam Mishra | November 2026')
    set_run_font(r, size=12)
    set_para_spacing(p, after=50, line=1.0)
    add_paragraph(doc, 'Document status: engineering evidence is documented; formal Stage 1 certification is not complete.', align=WD_ALIGN_PARAGRAPH.CENTER, after=18)
    add_paragraph(doc, 'This report explains the project in simple language and then gives the technical and mathematical detail needed for a research presentation. Results are separated from planned work and from unresolved infrastructure or acceptance-contract gaps.', align=WD_ALIGN_PARAGRAPH.CENTER, after=18)
    add_page_break(doc)

    # Executive summary
    add_heading(doc, 'Executive summary', 1)
    add_paragraph(doc, 'GeoReuse VLA studies whether a vision-language-action policy can reuse internal attention state when consecutive observations are similar. The main idea is to avoid recomputing visual and language processing at every control step. The reuse decision is guided by geometry and control risk rather than by image similarity alone.')
    add_paragraph(doc, 'The current evidence supports a focused engineering contribution. In the preserved comparison on the fixed 30-task study set, the official VLA-Cache reference reached 30/30, two simpler reuse variants reached 27/30, and the dynamic wrist-risk variant recovered 30/30. These numbers are recorded prior results, not a fresh certified rerun in the current window.')
    add_paragraph(doc, 'The project is not formally Stage 1 certified. The corrected live initialization witness remains pending because the current inventory found no admissible clean GPU, and the authoritative checkpoint, coverage, quality/timing, tolerance, and statistical acceptance contract has not been supplied. The correct conclusion is therefore: promising engineering evidence with a clear path to a publishable validation, but no certification claim yet.')

    add_heading(doc, 'Status at a glance', 2)
    add_table(doc, ['Area', 'Current evidence', 'Status'], [
        ['Research question', 'Geometry-aware reuse versus repeated full computation', 'Defined'],
        ['Method', 'Dynamic reuse gate using visual change, motion, wrist-risk, and boundary checks', 'Implemented in project scope'],
        ['Recorded comparison', '30/30 reference; 27/30 and 27/30 simpler variants; 30/30 dynamic wrist-risk', 'Promising prior evidence'],
        ['Runtime reconciliation', '41 runtime sources preserved; 54 expected full-policy sources; timing helper admitted', 'Regression evidence passed'],
        ['Live witness', 'One prior witness completed six loader calls and zero inference/get_action, but failed closed on identity/source evidence', 'Not accepted'],
        ['Formal Stage 1', 'Acceptance and statistical contract absent', 'NOT CERTIFIED'],
    ], widths=[1.55, 4.6, 1.25], font_size=9)

    add_heading(doc, 'What this report contains', 2)
    add_bullet(doc, 'A simple explanation of the problem and why caching matters for robot control.')
    add_bullet(doc, 'A technical description of the geometry, cache, policy, and evaluation pipeline.')
    add_bullet(doc, 'A mathematical formulation of correspondence, reuse decisions, latency, and quality constraints.')
    add_bullet(doc, 'A literature review covering foundational VLA work, OpenVLA, LIBERO, and VLA-Cache.')
    add_bullet(doc, 'A baseline comparison, novelty statement, exact evidence ledger, limitations, and publication path.')

    # Course concepts and visual method maps
    add_page_break(doc)
    add_heading(doc, 'Course concepts applied', 1)
    add_paragraph(doc, 'The project uses ideas from the course in a connected workflow: transformer attention and KV caching explain why state can be reused; projective geometry explains how image tokens are checked against physical locations; GPU systems concepts explain memory, synchronization, node selection, and profiling; and experimental-design concepts explain why seeds, denominators, controls, and acceptance rules must be fixed before measurement. The VLA framing is grounded in RT-1 and RT-2 [1, 2], the benchmark logic follows LIBERO [3], the open policy reference is OpenVLA [4], and the efficiency comparison is VLA-Cache [5].')
    add_heading(doc, 'Figure 1 Workflow diagram', 2)
    add_paragraph(doc, 'The workflow below shows the complete decision path. The gate is the intervention point: it can select reuse, but it must send uncertain cases back to recomputation.')
    add_figure_image(doc, 'georeuse_workflow.png', width_inches=7.05)
    add_paragraph(doc, 'Text citation for Figure 1: transformer state reuse follows [5]; the physical correspondence step uses the camera model described in the mathematical section; the action-quality check follows the controlled-evaluation logic of [3].', after=8)

    add_page_break(doc)
    add_heading(doc, 'Figure 2 Block architecture diagram', 2)
    add_paragraph(doc, 'The block view separates the unchanged policy from the new GeoReuse control path. This distinction matters for the novelty claim: GeoReuse is a cache-policy and validation layer around a VLA policy, not a newly trained policy.')
    add_figure_image(doc, 'georeuse_architecture.png', width_inches=7.05)
    add_paragraph(doc, 'Text citation for Figure 2: the VLA backbone is motivated by [1, 2, 4], while the explicit cache-policy intervention is compared with [5]. The hardware and evidence block applies course lessons on GPU memory hierarchy, synchronization, profiling, and reproducibility.', after=8)

    add_page_break(doc)
    add_heading(doc, 'Figure 3 GPU execution and optimization view', 2)
    add_paragraph(doc, 'The optimization target is end-to-end latency, not an isolated cache-hit number. The GPU path therefore includes CPU preparation and source checks, GPU memory loading, the reuse gate, synchronization, action decoding, and cleanup. A speedup is credible only when the saved model work is larger than geometry, transport, validation, and synchronization overhead.')
    add_figure_image(doc, 'georeuse_gpu_pipeline.png', width_inches=7.05)
    add_paragraph(doc, 'Text citation for Figure 3: the latency decomposition is given in Section 4.3. The GPU controls apply course material on parallel execution, memory capacity, synchronization, and experimental reproducibility. The current project has not converted this planned optimization into an accepted speedup claim because the corrected witness and formal contract remain incomplete.', after=8)

    # Simple explanation
    add_page_break(doc)
    add_heading(doc, '1 Simple explanation', 1)
    add_paragraph(doc, 'A robot policy receives an image, a language instruction, and robot state. It produces an action such as moving the arm, closing the gripper, or placing an object. In a sequential controller, the robot makes this decision many times per second. Consecutive frames are often similar, so recomputing the whole model from zero can waste time.')
    add_paragraph(doc, 'A transformer stores intermediate key and value tensors in a KV cache. Reusing those tensors can reduce repeated computation. The risk is that the cache becomes stale. A small camera movement may be harmless in one part of the scene but important near a wrist, an object boundary, an occlusion, or a contact event.')
    add_paragraph(doc, 'GeoReuse asks a practical question: can we decide when to reuse by checking whether the same physical content is still present at the same place? The project uses camera geometry, depth, motion, and a wrist-risk signal to make that decision. When the evidence is safe, it reuses state. When the evidence is uncertain, it recomputes.')

    add_heading(doc, 'A short example', 2)
    add_paragraph(doc, 'Suppose the robot is moving toward a cup. For several frames, the cup and table may project to nearly the same locations, and the wrist may be far from contact. Reuse is a reasonable choice. When the wrist approaches the cup or the camera viewpoint changes enough to alter the token correspondence, GeoReuse rejects reuse and recomputes the state. The method is therefore selective rather than always-on.')

    add_heading(doc, 'The main trade-off', 2)
    add_table(doc, ['Choice', 'Benefit', 'Risk'], [
        ['Full inference every step', 'Fresh state and simple correctness story', 'Highest repeated computation'],
        ['Always reuse', 'Low computation', 'Stale state can change actions'],
        ['Geometry-aware reuse', 'Targets reuse where physical correspondence is stable', 'Geometry and validation add overhead; thresholds must be measured'],
    ], widths=[1.7, 2.75, 2.95], font_size=9.3)

    # Problem and motivation
    add_heading(doc, '2 Problem definition and motivation', 1)
    add_paragraph(doc, 'Vision-language-action models combine visual encoders, language models, and action decoders. Their strength comes from processing rich multimodal context, but this also makes repeated inference expensive. Robot control is sequential, so the same scene can be processed many times even when only a small part of the observation has changed.')
    add_paragraph(doc, 'The central problem is not simply memory usage. A cache policy must satisfy two conditions at the same time: it should save enough neural computation to reduce latency, and it should preserve the action quality of full inference. A high cache-hit rate by itself is not a success if the robot acts incorrectly or if cache management costs more than recomputation.')
    add_paragraph(doc, 'The working specification therefore defines the target as a latency-quality Pareto improvement. It requires full inference and VLA-Cache baselines, measured geometry and correspondence, explicit cache boundaries, physical coherence checks, end-to-end timing, and statistical reporting.')

    add_heading(doc, 'Research question', 2)
    add_paragraph(doc, 'Can geometry-aware KV reuse reduce redundant computation in a VLA controller without reducing task success relative to full inference?')

    add_heading(doc, 'Hypothesis', 2)
    add_paragraph(doc, 'A dynamic reuse policy should be safer than a static reuse rule because it can recompute when geometry or control risk indicates that cached features may be stale. The expected benefit is not that every token can be reused. The benefit is that the system can reuse more aggressively in safe regions and reject reuse near important changes.')

    # Technical system
    add_heading(doc, '3 Technical system', 1)
    add_heading(doc, '3.1 End-to-end pipeline', 2)
    add_numbered(doc, 1, 'Read the current observation: RGB, optional metric depth, camera calibration, robot state, instruction, and timestamp.')
    add_numbered(doc, 2, 'Run the visual and language front end far enough to expose the selected cache boundary.')
    add_numbered(doc, 3, 'Compare current geometry and state against the previous cache entry.')
    add_numbered(doc, 4, 'Reject reuse if correspondence, visibility, age, wrist-risk, or boundary checks fail.')
    add_numbered(doc, 5, 'Reuse compatible state or recompute the affected state.')
    add_numbered(doc, 6, 'Continue the policy forward and decode the action.')

    add_heading(doc, '3.2 Geometry representation', 2)
    add_paragraph(doc, 'For a visual token or patch, the project associates an image location with depth and camera calibration. The point is backprojected into 3D camera coordinates, transformed into a world frame, and reprojected into the current image. This gives a physical correspondence test rather than relying only on pixel proximity or feature similarity.')
    add_paragraph(doc, 'The working interface records the following information: RGB and depth tensors, camera intrinsics, world-from-camera transforms, robot state, instruction, timestamp, camera names, token layout, patch-to-image mapping, position encoding, layer dimensions, and the exact cache boundary used for injection.')

    add_heading(doc, '3.3 Cache entry and decision evidence', 2)
    add_paragraph(doc, 'A cache entry contains a world position, optional surface normal, source view direction, descriptor, neural state, token position, source timestep, validation timestep, confidence, coherence state, and optional object identity. Each proposed reuse returns an inspectable decision instead of a hidden boolean. The decision records reuse, candidate score, depth residual, motion residual, swept-volume distance, age, and rejection reasons.')

    add_heading(doc, '3.4 Control-risk signal', 2)
    add_paragraph(doc, 'The project adds a wrist-risk signal because a cache error near the robot hand can be more damaging than the same error in a background region. The risk signal is intended to capture interaction proximity, contact, occlusion, boundary events, and other situations where stale visual state can change the action.')

    add_heading(doc, '3.5 What the project does not claim', 2)
    add_bullet(doc, 'It does not replace the base VLA policy with a new trained policy.')
    add_bullet(doc, 'It does not claim that image similarity alone is a safe reuse criterion.')
    add_bullet(doc, 'It does not claim that a high reuse rate proves useful speedup.')
    add_bullet(doc, 'It does not claim formal certification from the current engineering evidence.')

    # Mathematical
    add_heading(doc, '4 Mathematical explanation', 1)
    add_heading(doc, '4.1 Backprojection and reprojection', 2)
    add_paragraph(doc, 'Let p = (u, v) be a pixel or token-center location, z be its metric depth, K be the camera intrinsic matrix, and T₍w←c₎ be the world-from-camera transform. The corresponding 3D point is computed as follows:')
    add_formula(doc, 'X_c = z K⁻¹ [u, v, 1]ᵀ        and        X_w = T₍w←c₎ X_c')
    add_paragraph(doc, 'For the current camera, the point is transformed back and projected into the image. If π denotes perspective projection, the predicted current position is:')
    add_formula(doc, 'p′ = π(T₍c←w₎ X_w)')
    add_paragraph(doc, 'A candidate match is accepted only when the projected position is visible, its depth is consistent, its image residual is small, and collisions with other tokens are resolved deterministically. These checks turn a visual token into a physical correspondence candidate.')

    add_heading(doc, '4.2 Reuse score', 2)
    add_paragraph(doc, 'The current engineering policy can be described by a weighted risk score. The exact weights and thresholds must be frozen before the final validation; the equation below explains the intended structure rather than claiming a completed statistical contract.')
    add_formula(doc, 'S_t = w_v Δ_visual + w_m Δ_motion + w_r R_wrist + w_b B_boundary + w_a A_age')
    add_paragraph(doc, 'Here Δ_visual measures visual change, Δ_motion measures camera or token motion, R_wrist measures control-relevant interaction risk, B_boundary indicates an occlusion or scene-boundary event, and A_age penalizes stale entries. Reuse is allowed only when S_t is below a threshold and the hard correspondence checks pass.')

    add_heading(doc, '4.3 Latency model', 2)
    add_paragraph(doc, 'Let T_full be the cost of full inference. A reuse step contains gate, transport, validation, and partial recomputation costs. If r is the fraction of eligible state that is reused, an approximate model is:')
    add_formula(doc, 'T_full = T_encode + T_attention + T_head')
    add_formula(doc, 'T_reuse = T_gate + T_transport + T_validate + (1 − r) T_recompute + T_head')
    add_paragraph(doc, 'A speedup exists only when T_reuse is smaller than T_full after all geometry, lookup, validation, transport, synchronization, and policy costs are counted. This is why cache-hit rate is not sufficient evidence.')

    add_heading(doc, '4.4 Quality and equivalence', 2)
    add_paragraph(doc, 'For a task success rate SR, the study can report the difference between GeoReuse and full inference as ΔSR = SR_geo − SR_full. A formal acceptance rule would require a predeclared tolerance δ and a statistical method for the lower confidence bound of ΔSR. The project has not received an authoritative version of that contract, so no formal pass or fail claim is made here.')

    # Literature
    add_page_break(doc)
    add_heading(doc, '5 Literature review', 1)
    add_paragraph(doc, 'The project sits at the intersection of robot transformers, vision-language-action policies, robot-learning benchmarks, and efficient transformer inference. The closest prior work is VLA-Cache, which motivates adaptive reuse of unchanged visual tokens. GeoReuse adds a different decision signal: physical correspondence and control risk.')
    lit_rows = [
        ['RT-1', 'Brohan et al., 2022', 'Shows that a Robotics Transformer can learn general-purpose real-world control from large, diverse robot data.', 'Foundation for transformer-based robot control.'],
        ['RT-2', 'Brohan et al., 2023', 'Transfers web-scale vision-language knowledge into robotic control.', 'Motivates multimodal policies that connect semantic understanding to action.'],
        ['LIBERO', 'Liu et al., 2023', 'Benchmark for lifelong robot learning with procedurally generated manipulation tasks and four task suites.', 'Provides a controlled evaluation environment for task success.'],
        ['OpenVLA', 'Kim et al., 2024', 'Open-source 7B VLA combining visual encoders, a language model, and robot demonstrations.', 'Primary open policy family and reproducibility target in the project.'],
        ['VLA-Cache', 'Xu et al., 2025', 'Reuses unchanged visual-token computation through adaptive token selection and KV cache.', 'Closest efficiency baseline and direct motivation for the cache study.'],
    ]
    add_table(doc, ['Work', 'Reference', 'Main idea', 'Relation to GeoReuse'], lit_rows, widths=[0.8, 1.35, 3.35, 1.55], font_size=8.2)

    add_heading(doc, '5.1 What the literature establishes', 2)
    add_bullet(doc, 'Robot transformers can scale with data, model capacity, and task diversity, but inference cost matters for closed-loop control.')
    add_bullet(doc, 'VLA models combine language and vision with action generation, making their internal state richer and more expensive than a simple image-to-action network.')
    add_bullet(doc, 'KV caching is a standard way to avoid recomputing prior transformer state, but cached state can become invalid when the input changes.')
    add_bullet(doc, 'In robot manipulation, visual change is not the only issue. Camera motion, occlusion, contact, and the robot wrist can change the control consequence of a stale feature.')

    add_heading(doc, '5.2 Gap addressed by this project', 2)
    add_paragraph(doc, 'VLA-Cache provides an important token-change baseline. The GeoReuse hypothesis is that the cache decision should also know whether a token refers to the same physical location and whether that location is control-relevant. The proposed contribution is therefore a geometry-addressed, risk-aware cache policy rather than a generic cache eviction rule.')
    add_paragraph(doc, 'This is a hypothesis and engineering direction until the full matched validation is completed. The current report deliberately avoids calling it a universally superior method.')

    add_heading(doc, '5.3 Literature references', 2)
    refs = [
        ('[1] RT-1', 'https://arxiv.org/abs/2212.06817'),
        ('[2] RT-2', 'https://arxiv.org/abs/2307.15818'),
        ('[3] LIBERO', 'https://arxiv.org/abs/2306.03310'),
        ('[4] OpenVLA', 'https://arxiv.org/abs/2406.09246'),
        ('[5] VLA-Cache', 'https://arxiv.org/abs/2502.02175'),
    ]
    for label, url in refs:
        add_source(doc, label, url)

    # Baselines and novelty
    add_page_break(doc)
    add_heading(doc, '6 Baseline comparison', 1)
    add_paragraph(doc, 'The project compares the proposed policy against full inference and cache baselines. The table below uses the preserved 30-task comparison recorded in the project evidence. It should be described as an existing comparison, not a new run completed while no server passed the launch gates.')
    add_table(doc, ['Condition', 'Recorded success', 'Meaning in the study'], [
        ['Official VLA-Cache', '30 / 30', 'Reference cache result on the fixed task set'],
        ['Transport-target', '27 / 30', 'A simpler transport-oriented variant; quality loss was recorded'],
        ['Layer-aware KV', '27 / 30', 'A layer-aware variant; quality loss was recorded'],
        ['Dynamic wrist-risk', '30 / 30', 'The dynamic risk-aware variant recovered the target result'],
    ], widths=[1.65, 1.25, 4.15], font_size=9.2)

    add_heading(doc, '6.1 What a complete baseline table still needs', 2)
    add_bullet(doc, 'Full inference on the same checkpoint, tasks, seeds, and hardware.')
    add_bullet(doc, 'Official VLA-Cache with its exact upstream configuration and commit.')
    add_bullet(doc, 'GeoReuse variants with frozen thresholds and a separate geometry-overhead measurement.')
    add_bullet(doc, 'Success rate, latency distribution, cache reuse, memory, and adverse outcomes with fixed denominators.')
    add_bullet(doc, 'A matched statistical comparison with a predeclared equivalence tolerance.')

    add_page_break(doc)
    add_heading(doc, '7 Novelty and contribution', 1)
    add_heading(doc, '7.1 Simple novelty statement', 2)
    add_paragraph(doc, 'The project does not treat every visually similar token as equally safe to reuse. It uses geometry to ask whether the token still refers to the same physical place, and it uses wrist or boundary risk to decide whether a stale state could change the action.')

    add_heading(doc, '7.2 Technical novelty statement', 2)
    add_paragraph(doc, 'The proposed system combines position-addressed correspondence, cache-state transport, and deterministic coherence decisions inside a VLA inference path. The implementation exposes cache boundaries and reuse decisions so that the saved computation and rejected candidates can be measured instead of inferred from a hit-rate counter.')

    add_heading(doc, '7.3 What is genuinely defensible now', 2)
    add_paragraph(doc, 'The defensible contribution at the current stage is a geometry-aware cache-policy design with preserved evidence that the dynamic wrist-risk variant recovered the target task-success result in the recorded comparison. A stronger novelty claim requires a fresh matched validation, an end-to-end latency benefit after geometry overhead, and a frozen statistical contract.')

    add_heading(doc, '7.4 What would make it publishable', 2)
    add_bullet(doc, 'A clean initialization witness proving source, class, backend, processor, tokenizer, and state identity.')
    add_bullet(doc, 'A fixed benchmark and baseline manifest with all run IDs and source hashes.')
    add_bullet(doc, 'A small, sequential matched full-inference validation on one clean physical GPU.')
    add_bullet(doc, 'A measured latency-quality Pareto result with confidence intervals and an explicit tolerance.')
    add_bullet(doc, 'Failure analysis showing where the method rejects reuse and where it still fails.')

    # How we did
    add_page_break(doc)
    add_heading(doc, '8 How the work was done', 1)
    add_heading(doc, '8.1 Repository and scope', 2)
    add_paragraph(doc, 'The local repository stores the canonical research specification, a living implementation specification, environment notes, experiment structure, tests, and analysis records. The working specification separates the local development lane from the authoritative GPU experiment lane. Local work is intended for CPU tests, synthetic geometry, logs, plots, and documentation; the lab GPU server is the official platform for model inference and full evaluation.')

    add_heading(doc, '8.2 Engineering workflow', 2)
    add_numbered(doc, 1, 'Define the observation, model-adapter, geometry, cache-entry, and reuse-decision interfaces.')
    add_numbered(doc, 2, 'Preserve baseline and prior comparison artifacts rather than overwriting them.')
    add_numbered(doc, 3, 'Instrument the policy runtime and reconcile actual source references against the declared reference.')
    add_numbered(doc, 4, 'Add focused regression tests for the corrected timing helper and generated-class path.')
    add_numbered(doc, 5, 'Prepare an isolated private policy copy and require file-integrity, loader-consumption, and source-effect evidence before GPU execution.')
    add_numbered(doc, 6, 'Use a fresh, read-only inventory before any GPU launch and fail closed when capacity, CPU, source, or ownership conditions are not met.')

    add_heading(doc, '8.3 Runtime reconciliation work', 2)
    add_paragraph(doc, 'The current fast-track record preserves 41 runtime sources and 54 expected full-policy sources. One timing helper was independently admitted into the reference after source reconciliation. The local focused suite passed 32/32 tests, and the remote focused reconciliation check passed 6/6 tests. These tests prove the source-reconciliation logic and regression behavior; they do not prove live backend or policy acceptance.')

    add_heading(doc, '8.4 Witness history', 2)
    add_paragraph(doc, 'One earlier initialization-only witness ran on a permitted remote GPU. It initialized the real private policy, completed six required loader calls, made zero inference calls and zero get_action calls, and released the GPU. The witness failed closed because the full runtime composition included an undeclared source and the generated OpenVLAForActionPrediction plus GenerationMixin subclass did not match the loader-returned class identity. Initialization also created a preserved config backup file in that private copy. That copy was marked non-reusable and was not repaired or reused.')
    add_paragraph(doc, 'The latest read-only inventory found no admissible official GPU: .81, .68, and .80 were occupied; .28 was occupied; .62 had no free memory; .82 was unreachable; and .79 had an apparently free RTX 3090 but a load of 30.87 on 36 cores, or 85.75%, above the declared 75% limit. No process was changed. The local workstation has an RTX 2080 Ti with approximately 11 GiB VRAM, below the declared 23 GiB RTX 3090 or 37 GiB A6000 threshold for the official witness.')

    add_heading(doc, '8.5 Review-upgraded experiment design', 2)
    add_paragraph(doc, 'The reviewer-driven revision separates reproducibility evidence from task-quality evidence. The CPU lane validates source reconciliation, paired-case logic, protocol guards, and GPU-window selection. The GPU lane is a separate, predeclared matrix containing full inference, the official VLA-Cache control, and the GeoReuse dynamic wrist-risk condition. The official control is not silently treated as full inference, and no timing or quality result is promoted from one lane to the other.')
    add_table(doc, ['Review improvement', 'Operational rule', 'Current state'], [
        ['Paired comparison', 'Match task, seed, condition order, checkpoint, and physical GPU UUID.', 'Implemented in runner and validator'],
        ['Timing boundary', 'Warm up first; synchronize; measure end-to-end get_action latency including GeoReuse overhead.', 'Predeclared; GPU rerun pending'],
        ['Control separation', 'Keep full inference, official VLA-Cache, and GeoReuse as distinct conditions.', 'Protocol upgraded; full baseline pending'],
        ['Fail-closed launch', 'Stop on CPU/GPU occupancy, memory, UUID, source, or ownership mismatch.', 'Guard tests passed'],
    ], widths=[1.45, 3.45, 2.15], font_size=8.6)

    # Results and gates
    add_heading(doc, '9 Evidence and current results', 1)
    add_heading(doc, '9.1 Recorded task-success comparison', 2)
    add_paragraph(doc, 'The preserved comparison is the strongest current task-level result. It shows that the dynamic wrist-risk variant reached the same recorded 30/30 success count as the official VLA-Cache reference, while two simpler variants reached 27/30. This result supports continuing the study, but it does not establish speedup, equivalence confidence intervals, or formal certification.')

    add_heading(doc, '9.2 Current gate ledger', 2)
    add_table(doc, ['Gate', 'Current status', 'Reason'], [
        ['1 Actual source and config', 'FAIL', 'Runtime source composition and generated-class identity were not fully accepted against the declaration.'],
        ['2 Private bytes and loader consumption', 'FAIL', 'Six loader calls completed, but accepted association evidence was not reached.'],
        ['3 Processor tokenizer native backend', 'UNKNOWN', 'No accepted corrected live witness.'],
        ['4 Ownership and noninterference', 'UNKNOWN', 'No accepted corrected live witness; a new authoritative check remains pending.'],
        ['5 File effects', 'FAIL', 'A prior private copy contains a preserved upstream config backup write and is non-reusable.'],
        ['6 Capacity and duration', 'UNKNOWN', 'Inventory succeeded, but no permitted GPU passed clean occupancy and CPU-load gates.'],
        ['7 Exit mirror and GPU release', 'PASS for prior witness', 'The prior owned runner exited and released its GPU.'],
        ['8 Matched validation protocol', 'UNKNOWN / inadmissible', 'No full-inference validation is admissible until all engineering gates pass.'],
    ], widths=[1.55, 1.35, 4.15], font_size=8.8)

    add_heading(doc, '9.3 Denominators', 2)
    add_table(doc, ['Item', 'Planned', 'Attempted', 'Completed / accepted'], [
        ['Fresh private copy', '1', '1', '1 completed; 0 reusable'],
        ['Initialization-only witness', '1', '1 prior witness', '1 returned; 0 accepted'],
        ['Required loader files', '6', '6', '6 completed; 0 accepted association'],
        ['Inference calls', '0 in witness scope', '0', '0'],
        ['get_action calls', '0 in witness scope', '0', '0'],
        ['Matched full inference', '0 admissible', '0', '0'],
    ], widths=[2.3, 1.0, 1.3, 2.45], font_size=8.8)

    add_heading(doc, '9.4 What can be claimed', 2)
    add_bullet(doc, 'The engineering design and source-reconciliation tests are substantially complete for the current pass.')
    add_bullet(doc, 'The preserved comparison shows a dynamic wrist-risk variant at 30/30 on the fixed study set.')
    add_bullet(doc, 'The prior live witness proved that the private policy could initialize and consume the six required loader calls, but it failed the acceptance identity gate.')
    add_bullet(doc, 'There is no accepted full-inference speedup result and no formal Stage 1 certification.')

    add_heading(doc, '9.5 New review-validation result', 2)
    add_paragraph(doc, 'A new CPU-only review validation was run on 30 November 2026 using six source, timing, protocol, and GPU-selection test modules. It passed 39 tests and 64 subtests with zero failures in 0.17 seconds. This is a real reproducibility/guard result, not a policy-quality or latency result. The GPU/task denominator for this pass is 0/0 because no permitted GPU satisfied the predeclared occupancy and CPU-load gates, so no new task-success number is claimed.')
    add_table(doc, ['Evidence lane', 'Planned', 'Attempted', 'Completed', 'Interpretation'], [
        ['CPU review validation', '39 tests', '39', '39 passed; 64 subtests', 'Protocol/source guards pass'],
        ['Initialization-only GPU witness', '1', '0', '0', 'Blocked before launch'],
        ['Matched task validation', '1 matrix', '0', '0', 'Inadmissible until engineering gates pass'],
    ], widths=[2.0, 1.0, 1.0, 1.5, 2.0], font_size=8.6)

    # Reproducibility and limitations
    add_page_break(doc)
    add_heading(doc, '10 Reproducibility and limitations', 1)
    add_heading(doc, '10.1 Reproducibility controls', 2)
    add_bullet(doc, 'Local writes were kept under the project workspace and remote writes under the canonical project root.')
    add_bullet(doc, 'Prior negative, partial, and upstream-write evidence was preserved.')
    add_bullet(doc, 'GPU launches were required to use a fresh inventory, explicit GPU selection, unique run roots, and post-run release verification.')
    add_bullet(doc, 'The corrected source path was tested locally and remotely before a new witness could be considered.')
    add_bullet(doc, 'The project never treated a heartbeat arrival, a source test, or an initialization smoke as formal policy certification.')

    add_heading(doc, '10.2 Current limitations', 2)
    add_paragraph(doc, 'The main limitation is infrastructure and acceptance evidence, not a missing research question. The permitted servers were reachable for a read-only inventory, but none satisfied the declared clean-GPU and CPU-load gates; the local GPU is unsuitable for the official witness threshold. In addition, the project specification requires an authoritative predeclared acceptance contract, including checkpoint, coverage, quality/timing aggregation, tolerance, and statistical rules. That contract is absent from the current records.')
    add_paragraph(doc, 'Because of these constraints, the report does not convert planned latency or memory improvements into measured claims. It also does not repeat settled captures, expand optional fixtures, tune the evaluation set, train a new policy, or repair policy quality after inspecting results.')

    add_heading(doc, '10.3 Failure modes to discuss in the exam', 2)
    add_table(doc, ['Failure mode', 'Why it matters', 'Response'], [
        ['Stale visual state', 'May change the next action near contact or occlusion', 'Use geometry, wrist-risk, visibility, and age checks'],
        ['Runtime source drift', 'Can make a result impossible to reproduce exactly', 'Pin source references and fail closed on mismatch'],
        ['Upstream file mutation', 'Invalidates private-copy integrity and provenance', 'Preserve the write and mark the copy non-reusable'],
        ['Geometry overhead', 'Can erase the cache benefit', 'Measure gate, transport, validation, and synchronization time'],
        ['Weak acceptance contract', 'Makes formal success impossible to judge', 'Predeclare tolerance, coverage, seeds, and statistical test'],
    ], widths=[1.6, 2.65, 3.05], font_size=8.8)

    # Publication path
    add_heading(doc, '11 Minimal path to a publishable result', 1)
    add_paragraph(doc, 'The project should now follow a narrow finish path. The final exam can present the current engineering contribution and the preserved comparison, while the publication package needs one additional clean validation sequence.')
    add_numbered(doc, 1, 'Recheck the permitted remote project path and wait for one clean GPU without contacting the excluded host.')
    add_numbered(doc, 2, 'Independently derive and pin the four observed runtime sources and the generated callable class structure.')
    add_numbered(doc, 3, 'Materialize a new private checkpoint copy and complete the regular-file, link-count, inode, hash, and source-effect audit.')
    add_numbered(doc, 4, 'Run at most one corrected initialization-only witness with zero inference and zero get_action.')
    add_numbered(doc, 5, 'If all engineering gates pass, predeclare and run one small sequential matched validation on one clean physical GPU.')
    add_numbered(doc, 6, 'Report task success, latency, memory, reuse, denominators, confidence intervals, and every adverse outcome.')
    add_numbered(doc, 7, 'Only then decide whether the evidence supports formal Stage 1 certification or a paper claim.')

    add_heading(doc, 'Publication-ready contribution statement', 2)
    add_paragraph(doc, 'We study geometry-aware KV reuse for vision-language-action inference. The method combines physical correspondence with a control-risk gate so that cached state is reused only when the visual content is likely to remain valid and the action consequence of staleness is low. In the preserved comparison on a fixed 30-task study set, the dynamic wrist-risk variant reached 30/30 success, matching the official VLA-Cache reference and improving over two simpler 27/30 variants. The remaining work is to complete a clean matched latency-quality validation under a predeclared acceptance and statistical contract.')

    # Evidence appendix
    add_page_break(doc)
    add_heading(doc, 'Appendix A Evidence files and hashes', 1)
    add_paragraph(doc, 'The following local records were used to prepare this report. Hashes are included so that the report can be traced back to the evidence state used during writing.')
    evidence_rows = [
        ['analysis/stage1_fast_track_status_20261027.md', 'b3d17f4600e7a11c2a661f2e8a04f43fecc48f4075a4362268ee44358636e6d9'],
        ['analysis/stage1_gate_ledger_20261019T0640Z.json', '0026ffccdd4a82fd73d57caf2912300883b2b1b17fc3cd77151f523895c07793'],
        ['analysis/stage1_followup_closeout_20261019T0648Z.md', '498e56318caa027c787e7a9970320c2fe6534ea300e089af648719faa90bcec3'],
        ['analysis/stage1_actual_policy_gpu_initialization_reference_20261026T0001Z.json', '7dbcf9ec17e709c086b77adbc1066a69bd3646e2f0e22228de793184483ebd7e'],
        ['analysis/stage1_runtime_timing_source_reconciliation.py', '2eba6f045a4d14b2e305ac9f79552def9c11edebab71db524906fb2ab12e85ae'],
        ['tests/test_stage1_runtime_timing_source_reconciliation.py', 'e08fdb129f6c0dba1f5c9bd11dc86f3f665e189dc7638f126c7aa6d096f5c9b1'],
        ['analysis/review_upgrade_experiment_protocol_20261130.md', '8348cc9bdf8744ac2e0eb7a81181f76dc2919b9ee82f2e913b269f28f80ff447'],
        ['analysis/review_upgrade_validation_20261130.json', '530d9a5cb6efe7ebeafa8291cad32833e9aa4eceacb7955e6b6cfd3829fe70bc'],
    ]
    add_table(doc, ['File', 'SHA256'], evidence_rows, widths=[3.5, 3.8], font_size=7.8)

    add_heading(doc, 'Appendix B Key implementation contracts', 1)
    add_paragraph(doc, 'Observation contract: RGB, optional metric depth, intrinsics, world-from-camera transform, robot state, instruction, timestamp, and camera names.')
    add_paragraph(doc, 'Model adapter contract: prepare inputs, expose cache boundaries, run to a boundary, export state, inject reused state, continue from the boundary, and decode actions.')
    add_paragraph(doc, 'Geometry contract: backproject token locations, transform to world anchors, project into the current view, and match with visibility and collision checks.')
    add_paragraph(doc, 'Decision contract: every reuse proposal records the boolean decision, candidate score, depth residual, motion residual, swept-volume distance, age, and rejection reasons.')

    add_heading(doc, 'Appendix C Glossary', 1)
    add_table(doc, ['Term', 'Meaning'], [
        ['VLA', 'Vision-language-action model that maps visual and language context to robot actions.'],
        ['KV cache', 'Stored transformer key and value tensors used to avoid repeating prior attention computation.'],
        ['Token', 'A visual or language unit processed by the transformer; visual tokens often correspond to image patches.'],
        ['Cache boundary', 'A selected point in the network where state can be exported, reused, transported, or injected.'],
        ['Wrist-risk', 'A control-relevance signal for situations near the robot hand, object contact, or manipulation boundaries.'],
        ['Useful reuse', 'Reuse that both saves computation and preserves the required action or task outcome.'],
        ['Stage 1 certification', 'Formal project gate requiring an authoritative checkpoint, coverage, quality/timing, tolerance, and statistical acceptance contract.'],
    ], widths=[1.55, 5.75], font_size=8.8)

    doc.save(REPORT)
    print(REPORT)


if __name__ == '__main__':
    build()
