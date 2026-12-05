import fs from 'node:fs/promises';
import { Presentation, PresentationFile } from '@oai/artifact-tool';

const OUT = '/home/satyam/Documents/AI.703/output/final_exam';
const STAGE1 = '/home/satyam/Documents/AI.703/analysis';

async function writeBlob(path, blob) {
  await fs.writeFile(path, new Uint8Array(await blob.arrayBuffer()));
}

function text(slide, value, left, top, width, height, fontSize = '18pt', color = '#0f172a', bold = false, opts = {}) {
  const shape = slide.shapes.add({
    geometry: 'textbox',
    position: { left, top, width, height },
    fill: 'none',
    line: { style: 'solid', fill: 'none', width: 0 },
  });
  shape.text = value;
  shape.text.style = {
    fontSize,
    color,
    bold,
    typeface: opts.typeface || 'Aptos',
    alignment: opts.alignment || 'left',
    verticalAlignment: opts.verticalAlignment || 'top',
    italic: opts.italic || false,
    lineSpacing: opts.lineSpacing,
  };
  return shape;
}

function rect(slide, left, top, width, height, fill, radius = 'rounded-lg', lineFill = fill) {
  return slide.shapes.add({
    geometry: radius === 'none' ? 'rect' : 'roundRect',
    position: { left, top, width, height },
    fill,
    line: { style: 'solid', fill: lineFill, width: 1 },
    ...(radius === 'none' ? {} : { borderRadius: radius }),
  });
}

function line(slide, x1, y1, x2, y2, color = '#94a3b8', width = 2, dash = 'solid') {
  return slide.shapes.add({
    geometry: 'line',
    position: { left: Math.min(x1, x2), top: Math.min(y1, y2), width: Math.abs(x2 - x1), height: Math.abs(y2 - y1) },
    fill: 'none',
    line: { style: dash, fill: color, width },
  });
}

function connect(slide, fromShape, toShape, color = '#64748b', width = 2, kind = 'straight') {
  return slide.shapes.connect(fromShape, toShape, {
    kind,
    fromSide: 'right',
    toSide: 'left',
    line: { style: 'solid', fill: color, width },
    tail: { type: 'arrow', width: 'med', length: 'med' },
  });
}

function bulletList(slide, items, left, top, width, height, color = '#334155', size = '18pt', gap = 42) {
  items.forEach((item, i) => {
    rect(slide, left, top + i * gap + 7, 9, 9, '#0f766e', 'none');
    text(slide, item, left + 24, top + i * gap, width - 24, gap - 4, size, color, false);
  });
}

function footer(slide, number, label = 'GeoReuse VLA • Final exam study') {
  line(slide, 70, 675, 1210, 675, '#cbd5e1', 1);
  text(slide, label, 70, 686, 800, 20, '10pt', '#64748b');
  text(slide, String(number).padStart(2, '0'), 1160, 684, 50, 22, '11pt', '#64748b', true, { alignment: 'right' });
}

function baseSlide(presentation, title, kicker, number) {
  const slide = presentation.slides.add();
  slide.background.fill = '#f8fafc';
  rect(slide, 0, 0, 1280, 12, '#0f766e', 'none');
  text(slide, kicker.toUpperCase(), 70, 44, 850, 26, '12pt', '#0f766e', true);
  text(slide, title, 70, 78, 1080, 90, '28pt', '#0f172a', true, { typeface: 'Aptos Display', lineSpacing: 0.95 });
  footer(slide, number);
  return slide;
}

function notes(slide, content) {
  slide.speakerNotes.text = content;
  slide.speakerNotes.setVisible(true);
}

async function main() {
  await fs.mkdir(OUT, { recursive: true });
  const presentation = Presentation.create({ slideSize: { width: 1280, height: 720 } });

  // 1 — cover
  {
    const slide = presentation.slides.add();
    slide.background.fill = 'linear(135deg, #07111f 0%, #12385a 55%, #0f766e 100%)';
    rect(slide, 0, 0, 18, 720, '#2dd4bf', 'none');
    text(slide, 'FINAL EXAM PRESENTATION • GEOREUSE VLA', 82, 80, 900, 30, '15pt', '#99f6e4', true);
    text(slide, 'Geometry-Aware KV Reuse\nfor Vision-Language-Action Policies', 80, 160, 1080, 160, '42pt', '#f8fafc', true, { typeface: 'Aptos Display', lineSpacing: 0.95 });
    text(slide, 'Reducing repeated computation while preserving task behavior', 84, 360, 950, 48, '21pt', '#dbeafe');
    text(slide, 'Satyam Mishra  •  Final exam study  •  November 2026', 84, 585, 900, 32, '15pt', '#ccfbf1');
    notes(slide, 'Opening: this presentation presents the narrow, defensible study that can be supported by the current evidence. The engineering work is useful, but the formal Stage 1 certification contract is still incomplete.');
  }

  // 2 — problem
  {
    const slide = baseSlide(presentation, 'The problem: VLA inference repeats expensive work', 'Motivation', 2);
    const cards = [
      ['Repeated observations', 'Sequential control sees many nearby frames, but the scene often changes only slightly.'],
      ['Large inference cost', 'Vision encoding, language processing, and attention-state construction are repeated at every step.'],
      ['Safety trade-off', 'Aggressive reuse can lower cost, but stale features can change the action at the wrong moment.'],
    ];
    cards.forEach((c, i) => {
      const x = 70 + i * 382;
      rect(slide, x, 190, 350, 280, i === 2 ? '#ecfeff' : '#ffffff', 'rounded-2xl', '#cbd5e1');
      rect(slide, x, 190, 350, 9, i === 2 ? '#0f766e' : '#2563eb', 'none');
      text(slide, c[0], x + 24, 230, 300, 44, '22pt', '#0f172a', true);
      text(slide, c[1], x + 24, 300, 300, 130, '17pt', '#475569');
    });
    text(slide, 'Goal: remove redundant computation without hiding motion that matters for control.', 92, 545, 1050, 48, '22pt', '#0f766e', true);
    notes(slide, 'Explain the tension. Reuse is attractive because consecutive observations are correlated, but a stale cache can be harmful when the robot hand, object, or scene boundary changes.');
  }

  // 3 — question
  {
    const slide = baseSlide(presentation, 'Research question and hypothesis', 'Study focus', 3);
    rect(slide, 100, 175, 1080, 180, '#e0f2fe', 'rounded-2xl', '#bae6fd');
    text(slide, 'Research question', 140, 215, 280, 30, '15pt', '#0369a1', true);
    text(slide, 'Can geometry-aware KV reuse reduce redundant computation\nwithout reducing task success?', 140, 260, 970, 90, '28pt', '#0f172a', true, { typeface: 'Aptos Display' });
    text(slide, 'Hypothesis', 140, 415, 210, 30, '15pt', '#0f766e', true);
    text(slide, 'A dynamic reuse policy should outperform a static reuse rule at the same quality target because it can recompute when geometry indicates risk.', 140, 455, 930, 80, '21pt', '#334155');
    text(slide, 'Scope decision for the final exam', 140, 575, 300, 28, '14pt', '#64748b', true);
    text(slide, 'One benchmark • one ablation • no new training', 430, 575, 650, 34, '16pt', '#475569');
    notes(slide, 'This narrower question keeps the project publishable as an engineering study even though formal certification is not complete.');
  }

  // 4 — method
  {
    const slide = baseSlide(presentation, 'Method: reuse only when the scene is stable', 'Approach', 4);
    const steps = [
      ['1', 'Observe', 'Current image, robot state, and prior cache state'],
      ['2', 'Score change', 'Spatial / temporal difference plus wrist-risk'],
      ['3', 'Decide', 'Reuse cached KV state or recompute'],
      ['4', 'Act', 'Pass the selected state to the policy head'],
    ];
    const stepShapes = [];
    steps.forEach((s, i) => {
      const x = 75 + i * 292;
      const card = rect(slide, x, 190, 245, 178, i === 2 ? '#ccfbf1' : '#ffffff', 'rounded-2xl', '#cbd5e1');
      stepShapes.push(card);
      rect(slide, x + 18, 212, 44, 44, i === 2 ? '#0f766e' : '#2563eb', 'rounded-lg');
      text(slide, s[0], x + 18, 218, 44, 32, '17pt', '#ffffff', true, { alignment: 'center' });
      text(slide, s[1], x + 78, 216, 140, 32, '18pt', '#0f172a', true);
      text(slide, s[2], x + 20, 285, 205, 62, '15pt', '#475569');
    });
    for (let i = 0; i < stepShapes.length - 1; i++) connect(slide, stepShapes[i], stepShapes[i + 1], '#94a3b8', 2);
    rect(slide, 130, 455, 1010, 120, '#0f172a', 'rounded-2xl', '#0f172a');
    text(slide, 'Reuse score  =  low scene change  +  low wrist-risk  +  no boundary event', 175, 490, 930, 46, '24pt', '#f8fafc', true, { typeface: 'Aptos Display', alignment: 'center' });
    notes(slide, 'Avoid presenting the score as a learned model. It is an engineering policy: reuse when visual/temporal change is small and wrist-risk is low; otherwise recompute.');
  }

  // 5 — architecture
  {
    const slide = baseSlide(presentation, 'System path: where GeoReuse intervenes', 'Architecture', 5);
    const boxes = [
      ['Observation', 80, 260, 190, '#dbeafe'],
      ['Vision / language\nfeatures', 330, 260, 215, '#dbeafe'],
      ['Geometry-aware\ncache gate', 605, 235, 225, '#ccfbf1'],
      ['Reuse cached KV', 890, 190, 180, '#fef3c7'],
      ['Recompute KV', 890, 330, 180, '#fee2e2'],
      ['Action head', 1110, 260, 130, '#e2e8f0'],
    ];
    const boxShapes = boxes.map(([label, x, y, w, fill]) => {
      const shape = rect(slide, x, y, w, 82, fill, 'rounded-xl', '#94a3b8');
      text(slide, label, x + 12, y + 20, w - 24, 44, '17pt', '#0f172a', true, { alignment: 'center', verticalAlignment: 'middle' });
      return shape;
    });
    connect(slide, boxShapes[0], boxShapes[1]);
    connect(slide, boxShapes[1], boxShapes[2]);
    connect(slide, boxShapes[2], boxShapes[3], '#0f766e', 2, 'elbow');
    connect(slide, boxShapes[2], boxShapes[4], '#dc2626', 2, 'elbow');
    connect(slide, boxShapes[3], boxShapes[5], '#64748b', 2, 'elbow');
    connect(slide, boxShapes[4], boxShapes[5], '#64748b', 2, 'elbow');
    text(slide, 'GeoReuse changes the cache decision; it does not retrain the policy.', 170, 515, 940, 42, '21pt', '#0f766e', true, { alignment: 'center' });
    notes(slide, 'Use this slide to explain the intervention boundary. The study does not claim a new policy model; it tests a cache decision around an existing VLA policy.');
  }

  // 6 — course concepts
  {
    const slide = baseSlide(presentation, 'Course concepts used in the method', 'Course connection', 6);
    const concepts = [
      ['Transformers', 'KV state stores prior attention context. Reuse can remove repeated work when the context remains valid.'],
      ['Projective geometry', 'Backproject token locations into 3D, transform them, and reproject them into the current camera view.'],
      ['GPU systems', 'Memory capacity, node selection, synchronization, and profiling determine whether reuse is actually faster.'],
      ['Experimental design', 'Freeze checkpoint, seeds, denominators, timing scope, controls, and acceptance rules before the run.'],
    ];
    concepts.forEach((c, i) => {
      const x = 78 + (i % 2) * 565;
      const y = 175 + Math.floor(i / 2) * 150;
      rect(slide, x, y, 520, 112, i === 0 ? '#dbeafe' : i === 1 ? '#ccfbf1' : i === 2 ? '#fef3c7' : '#f1f5f9', 'rounded-2xl', '#cbd5e1');
      text(slide, c[0], x + 24, y + 16, 470, 46, '18pt', '#0f172a', true);
      text(slide, c[1], x + 24, y + 64, 470, 42, '15pt', '#475569');
    });
    const flow = [
      ['Observe', 90, 500, 150],
      ['Represent', 285, 500, 165],
      ['Check geometry', 495, 500, 180],
      ['Reuse or recompute', 720, 500, 215],
      ['Act and measure', 980, 500, 190],
    ];
    const flowShapes = flow.map(([label, x, y, w]) => {
      const shape = rect(slide, x, y, w, 48, '#ffffff', 'rounded-xl', '#94a3b8');
      text(slide, label, x + 8, y + 11, w - 16, 24, '13pt', '#0f172a', true, { alignment: 'center', verticalAlignment: 'middle' });
      return shape;
    });
    for (let i = 0; i < flowShapes.length - 1; i++) connect(slide, flowShapes[i], flowShapes[i + 1], '#0f766e', 2);
    text(slide, 'References: RT-1 / RT-2 / OpenVLA for VLA framing; LIBERO for evaluation; VLA-Cache for reuse.', 105, 580, 1070, 28, '12pt', '#64748b', false, { alignment: 'center' });
    notes(slide, 'Connect the implementation to course concepts. References: RT-1 https://arxiv.org/abs/2212.06817, RT-2 https://arxiv.org/abs/2307.15818, LIBERO https://arxiv.org/abs/2306.03310, OpenVLA https://arxiv.org/abs/2406.09246, and VLA-Cache https://arxiv.org/abs/2502.02175.');
  }

  // 7 — GPU optimization
  {
    const slide = baseSlide(presentation, 'GPU execution and optimization path', 'Systems view', 7);
    const nodes = [
      ['CPU setup', 'Offline environment\nsource hashes\nunique cache roots'],
      ['GPU node check', 'Free memory\nutilization\nforeign PIDs'],
      ['Policy memory', 'Load VLA\nKV cache\nselected boundary'],
      ['Decision path', 'Gate overhead\nreuse or recompute\nsynchronize'],
      ['Evidence', 'Success\nlatency\nmemory and release'],
    ];
    const nodeShapes = [];
    nodes.forEach((n, i) => {
      const x = 70 + i * 240;
      const fill = i === 3 ? '#ccfbf1' : i === 4 ? '#dbeafe' : '#ffffff';
      nodeShapes.push(rect(slide, x, 205, 198, 210, fill, 'rounded-2xl', '#cbd5e1'));
      text(slide, n[0], x + 14, 230, 170, 30, '17pt', '#0f172a', true, { alignment: 'center' });
      text(slide, n[1], x + 18, 286, 162, 105, '15pt', '#475569', false, { alignment: 'center', lineSpacing: 1.05 });
    });
    for (let i = 0; i < nodeShapes.length - 1; i++) connect(slide, nodeShapes[i], nodeShapes[i + 1], '#64748b', 2);
    text(slide, 'Optimization target', 100, 480, 260, 28, '16pt', '#0f766e', true);
    text(slide, 'T_reuse = T_gate + T_transport + T_validate + (1 − r)T_recompute + T_head', 100, 520, 1080, 38, '21pt', '#0f172a', true, { typeface: 'Aptos Display', alignment: 'center' });
    text(slide, 'A higher reuse ratio is useful only when gate, geometry, transport, and synchronization overhead stay below the saved computation.', 110, 595, 1060, 28, '14pt', '#475569', false, { alignment: 'center' });
    notes(slide, 'Explain the GPU block as an end-to-end systems path. The local RTX 2080 Ti is useful for debugging but is below the declared official witness memory threshold. No speedup claim is accepted until the whole path is measured on fixed hardware.');
  }

  // 8 — experiment
  {
    const slide = baseSlide(presentation, 'Experimental design kept intentionally small', 'Evaluation plan', 8);
    const rows = [
      ['Benchmark', 'Fixed LIBERO-Spatial task set'],
      ['Comparisons', 'Official baseline • VLA-Cache • GeoReuse variants'],
      ['Primary metric', 'Task success rate'],
      ['Efficiency metrics', 'Latency, cache reuse, GPU memory / compute proxy'],
      ['Ablation', 'Static reuse rule vs. geometry-aware dynamic rule'],
      ['Controls', 'Same checkpoint, tasks, seeds, hardware, and measurement scope'],
    ];
    rect(slide, 82, 175, 1115, 360, '#ffffff', 'rounded-2xl', '#cbd5e1');
    rows.forEach((r, i) => {
      const y = 190 + i * 55;
      if (i % 2 === 0) rect(slide, 98, y - 3, 1082, 52, '#f1f5f9', 'none', '#f1f5f9');
      text(slide, r[0], 122, y + 9, 270, 28, '16pt', '#0f172a', true);
      text(slide, r[1], 410, y + 9, 740, 28, '16pt', '#475569');
    });
    text(slide, 'Review update: 39 CPU tests / 64 subtests passed; the GPU matrix remains pending until a clean host passes every gate.', 95, 585, 1060, 40, '15pt', '#b45309', true);
    notes(slide, 'Say that the protocol is predeclared for the final presentation, but only existing recorded comparisons should be reported as results. The new 39-test result validates guards and reproducibility, not model quality or speed.');
  }

  // 9 — results
  {
    const slide = baseSlide(presentation, 'Existing comparison: dynamic geometry recovered the target success', 'Recorded result', 9);
    text(slide, 'Prior recorded comparison on the fixed 30-task study set', 84, 175, 700, 28, '16pt', '#475569');
    const table = slide.tables.add({
      rows: 5,
      columns: 3,
      left: 92,
      top: 225,
      width: 720,
      height: 260,
      values: [
        ['Condition', 'Success', 'Interpretation'],
        ['Official VLA-Cache', '30 / 30', 'Reference result'],
        ['Transport-target', '27 / 30', 'Quality loss'],
        ['Layer-aware KV', '27 / 30', 'Quality loss'],
        ['Dynamic wrist-risk', '30 / 30', 'Recovered target'],
      ],
      columnWidths: [220, 150, 350],
    });
    table.styleOptions = { headerRow: true, bandedRows: true };
    table.borders.assign({ style: 'solid', fill: '#cbd5e1', width: 1 });
    for (let c = 0; c < 3; c++) table.getCell(0, c).fill = '#0f172a';
    for (let r = 0; r < 5; r++) {
      for (let c = 0; c < 3; c++) {
        table.getCell(r, c).text.style = { fontSize: '13pt', color: r === 0 ? '#ffffff' : '#0f172a', bold: r === 0 || c === 1, typeface: 'Aptos' };
      }
    }
    // Editable geometry is used here instead of a chart because the source values are
    // preserved comparison records, not a newly materialized workbook-backed result.
    const bars = [30, 27, 27, 30];
    const labels = ['Official', 'Transport', 'Layer-aware', 'Dynamic'];
    bars.forEach((value, i) => {
      const x = 907 + i * 70;
      const barHeight = value * 6.4;
      line(slide, 895, 472, 1175, 472, '#cbd5e1', 1);
      rect(slide, x, 472 - barHeight, 42, barHeight, '#0f766e', 'none', '#0f766e');
      text(slide, String(value), x - 4, 472 - barHeight - 28, 50, 24, '12pt', '#475569', true, { alignment: 'center' });
      text(slide, labels[i], x - 14, 482, 70, 24, '9pt', '#64748b', false, { alignment: 'center' });
    });
    [0, 5, 10, 15, 20, 25, 30].forEach((v) => text(slide, String(v), 870, 458 - v * 6.4, 26, 18, '8pt', '#64748b', false, { alignment: 'right' }));
    text(slide, 'Caveat: these are preserved prior records, not a fresh certified rerun in the current window.', 95, 570, 1070, 38, '15pt', '#b45309', true);
    notes(slide, `Source: ${STAGE1}/stage1_fast_track_status_20261027.md and earlier preserved comparison records. Present this as prior recorded evidence, not as a new experiment completed today.`);
  }

  // 10 — engineering status
  {
    const slide = baseSlide(presentation, 'What is complete—and what is still blocked', 'Reproducibility status', 10);
    const items = [
      ['PASS', 'Focused review validation', '39 tests; 64 subtests; zero failures'],
      ['PASS', 'Source reconciliation work', 'Timing helper and generated-class path are pinned for review'],
      ['BLOCKED', 'Fresh live GPU witness', 'Permitted servers were reachable, but no GPU passed occupancy and CPU-load gates; local RTX 2080 Ti is below threshold'],
      ['NOT CERTIFIED', 'Formal Stage 1 gate', 'Authoritative checkpoint, coverage, quality/timing, tolerance, and statistical contract is absent'],
    ];
    items.forEach((it, i) => {
      const y = 180 + i * 103;
      const fill = it[0] === 'PASS' ? '#dcfce7' : it[0] === 'BLOCKED' ? '#fee2e2' : '#fef3c7';
      rect(slide, 92, y, 155, 72, fill, 'rounded-xl', '#cbd5e1');
      text(slide, it[0], 92, y + 22, 155, 28, '15pt', it[0] === 'PASS' ? '#166534' : it[0] === 'BLOCKED' ? '#b91c1c' : '#92400e', true, { alignment: 'center' });
      text(slide, it[1], 285, y + 5, 390, 50, '18pt', '#0f172a', true, { lineSpacing: 0.95 });
      text(slide, it[2], 285, y + 57, 790, 30, '15pt', '#475569');
    });
    rect(slide, 90, 600, 1090, 42, '#0f172a', 'rounded-xl', '#0f172a');
    text(slide, 'Honest claim: engineering evidence is promising; formal certification is not complete.', 120, 609, 1030, 24, '16pt', '#f8fafc', true, { alignment: 'center' });
    notes(slide, `Sources: ${STAGE1}/review_upgrade_validation_20261130.json, ${STAGE1}/stage1_fast_track_status_20261027.md, and ${STAGE1}/stage1_gate_ledger_20261019T0640Z.json. This separation protects the credibility of the presentation.`);
  }

  // 11 — limitations
  {
    const slide = baseSlide(presentation, 'Limitations are part of the result', 'Discussion', 11);
    const left = [
      'No fresh full-inference rerun was completed in the current window.',
      'The corrected initialization-only witness remains pending.',
      'Remote servers were reachable for inventory, but no clean GPU passed all launch gates.',
    ];
    const right = [
      'The local RTX 2080 Ti is useful for debugging, not the declared official witness.',
      'The formal acceptance/statistical contract was never supplied, so certification cannot be claimed.',
      'No new training, tuning, optional fixtures, or policy-quality repair is justified by the current evidence.',
    ];
    rect(slide, 90, 170, 510, 330, '#ffffff', 'rounded-2xl', '#cbd5e1');
    rect(slide, 680, 170, 510, 330, '#ffffff', 'rounded-2xl', '#cbd5e1');
    text(slide, 'Evidence limits', 125, 205, 350, 35, '20pt', '#b45309', true);
    text(slide, 'Scope discipline', 715, 205, 350, 35, '20pt', '#0f766e', true);
    bulletList(slide, left, 125, 270, 430, 210, '#475569', '16pt', 70);
    bulletList(slide, right, 715, 270, 430, 210, '#475569', '16pt', 70);
    text(slide, 'This is not a failure of the research question; it is a boundary on what can be claimed today.', 120, 565, 1050, 42, '19pt', '#334155', true, { alignment: 'center' });
    notes(slide, 'This is the slide to use if asked why the project is not called certified. The right answer is that the missing contract and unavailable clean witness make a stronger claim inadmissible, not that the engineering idea is disproved.');
  }

  // 12 — contribution
  {
    const slide = baseSlide(presentation, 'Final contribution and next step', 'Conclusion', 12);
    rect(slide, 86, 165, 1090, 180, '#0f172a', 'rounded-2xl', '#0f172a');
    text(slide, 'Contribution', 125, 200, 220, 30, '15pt', '#99f6e4', true);
    text(slide, 'A geometry-aware KV reuse policy can preserve the target task-success result in the recorded comparison while making the reuse decision sensitive to control-relevant change.', 125, 245, 980, 92, '20pt', '#f8fafc', true, { typeface: 'Aptos Display', lineSpacing: 0.95 });
    text(slide, 'Before publication', 115, 400, 300, 30, '18pt', '#0f766e', true);
    bulletList(slide, [
      'Restore remote access and rerun the one corrected initialization-only witness.',
      'Freeze the authoritative checkpoint, coverage, timing, tolerance, and statistical contract.',
      'Run the small matched validation once, then report the denominator and every adverse outcome.',
    ], 120, 450, 1000, 150, '#334155', '17pt', 48);
    text(slide, 'For the exam: claim the engineering result, show the caveats, and defend the scope.', 115, 625, 1000, 28, '16pt', '#b45309', true);
    notes(slide, 'Close by separating the current defensible contribution from the exact work required before a publishable certification claim.');
  }

  // 13 — backup / Q&A
  {
    const slide = baseSlide(presentation, 'Backup: questions I can answer', 'Q&A', 13);
    const qs = [
      ['Why geometry?', 'Because motion and wrist/object interaction are control-relevant signals for deciding when cached features are stale.'],
      ['Why not certify?', 'The predeclared statistical and acceptance contract is absent, and the corrected live witness is pending.'],
      ['What is the next experiment?', 'One fresh initialization-only witness, then one small matched validation only if all engineering gates pass.'],
    ];
    qs.forEach((q, i) => {
      const y = 160 + i * 135;
      text(slide, q[0], 110, y, 310, 32, '20pt', '#0f172a', true);
      text(slide, q[1], 420, y, 700, 65, '17pt', '#475569');
      line(slide, 110, y + 85, 1120, y + 85, '#e2e8f0', 1);
    });
    text(slide, 'Thank you', 110, 595, 300, 42, '26pt', '#0f766e', true);
    notes(slide, 'Keep this slide as backup. It gives short answers to the likely examiner questions without introducing extra claims.');
  }

  for (const [index, slide] of presentation.slides.items.entries()) {
    const stem = `slide-${String(index + 1).padStart(2, '0')}`;
    await writeBlob(`${OUT}/${stem}.png`, await presentation.export({ slide, format: 'png', scale: 1 }));
  }
  const pptx = await PresentationFile.exportPptx(presentation);
  await pptx.save(`${OUT}/GeoReuse_VLA_Final_Exam_Presentation_draft.pptx`);
}

main().catch((error) => { console.error(error); process.exitCode = 1; });
