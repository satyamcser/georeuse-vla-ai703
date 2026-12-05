# GeoReuse VLA — Final Exam Speaker Notes

## Recommended presentation length

12–15 minutes, followed by questions.

## Core message

This study asks whether a geometry-aware cache policy can remove repeated VLA computation without reducing task success. The recorded comparison is promising: dynamic wrist-risk handling recovered the 30/30 target result after two simpler cache variants reached 27/30. The result should be presented as engineering evidence, not as a formal Stage 1 certification.

## Course concepts to mention

- Transformer attention and KV caching: reuse internal key-value state instead of recomputing all prior context.
- Projective geometry: backproject image tokens into 3D, transform them, and reproject them into the current view.
- GPU systems: account for memory capacity, node selection, synchronization, kernel execution, and measurement overhead.
- Reproducible experimentation: freeze the checkpoint, seeds, source hashes, denominators, timing scope, and acceptance rule before a run. The review-upgraded CPU guard suite now passes 39 tests and 64 subtests.
- Experimental design: compare against full inference and VLA-Cache under the same task and hardware conditions.

The main visual explanation is: observation → token/cache state → geometry and wrist-risk gate → reuse or recompute → action and measurement.

## Slide-by-slide notes

1. **Title** — Introduce the problem as repeated computation in sequential VLA control.
2. **Motivation** — Consecutive observations are often similar, but stale features can matter at contact or boundary events.
3. **Question** — State the single research question and the hypothesis about dynamic versus static reuse.
4. **Method** — Explain the policy in plain language: observe, score change and wrist-risk, reuse or recompute, then act.
5. **Architecture** — Emphasize that GeoReuse changes the cache decision; it does not retrain or replace the policy.
6. **Course concepts** — Connect transformer caching, projective geometry, GPU profiling, and controlled experiments to the implementation.
7. **GPU optimization** — Explain that the measured path includes CPU preparation, node selection, GPU memory, gate overhead, synchronization, action decoding, and release.
8. **Evaluation** — Fix the benchmark, comparisons, metrics, controls, and one small ablation. Keep full inference, official VLA-Cache, and GeoReuse as separate conditions. Do not add optional datasets or tuning.
9. **Recorded result** — Report 30/30, 27/30, 27/30, and 30/30 exactly as preserved prior evidence. Say explicitly that this is not a fresh certified rerun in the current window.
10. **Status** — The new CPU review validation passed 39 tests and 64 subtests. The fresh live witness is blocked because no permitted GPU passed the occupancy and CPU-load gates. Formal Stage 1 is not certified.
11. **Limitations** — Treat limitations as scope boundaries, not as hidden failures. Do not claim a completed full-inference validation that was not run.
12. **Conclusion** — State the narrow contribution and the three steps required before a publication-grade certification claim.
13. **Q&A** — Use short answers: geometry is control-relevant, certification is blocked by the missing contract and witness, and the next experiment is one corrected witness followed by one small matched validation if all gates pass.

## Claims to use

- “The recorded comparison shows that the dynamic geometry-aware policy recovered the target 30/30 success result.”
- “The engineering result is promising, but the formal Stage 1 certification is not complete.”
- “The current evidence supports a narrow cache-policy contribution, not a claim of a fully certified end-to-end system.”
- “The new 39-test result validates the experiment guards, not model quality or speed.”

## Claims to avoid

- Do not say the live corrected witness has completed.
- Do not say the project is formally certified.
- Do not present planned latency, memory, or statistical results as measured results.
- Do not claim that the local RTX 2080 Ti is the official validation hardware.

## Likely examiner questions

**Why use geometry?** Motion and wrist/object interaction are control-relevant signals for deciding when cached features may be stale.

**Why did you not certify Stage 1?** The authoritative checkpoint, coverage, quality/timing, tolerance, and statistical acceptance contract was not supplied, and the corrected live witness remains pending.

**What is the next experiment?** Restore remote access, run one fresh initialization-only witness, then run the small matched validation only if all engineering gates pass.

**What changed after review?** The protocol now separates full inference from the VLA-Cache control, pairs task/seed cases on one physical GPU, measures end-to-end synchronized latency, and fails closed on CPU/GPU occupancy or source drift.

## Evidence sources

- `analysis/stage1_fast_track_status_20261027.md`
- `analysis/stage1_gate_ledger_20261019T0640Z.json`
- `analysis/stage1_followup_closeout_20261019T0648Z.md`
- `analysis/stage1_actual_policy_gpu_initialization_reference_20261026T0001Z.json`
- `analysis/review_upgrade_experiment_protocol_20261130.md`
- `analysis/review_upgrade_validation_20261130.json`

## Literature references

- RT-1: https://arxiv.org/abs/2212.06817
- RT-2: https://arxiv.org/abs/2307.15818
- LIBERO: https://arxiv.org/abs/2306.03310
- OpenVLA: https://arxiv.org/abs/2406.09246
- VLA-Cache: https://arxiv.org/abs/2502.02175
