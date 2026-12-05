# Stage 0 Baseline Reproduction Plan: OpenVLA-OFT + VLA-Cache

Status: Stage 0 baseline lane complete for premise validation; full-scale benchmark expansion moves to Stage 1.

This lane records the Stage 0 baseline reproduction and comparison artifacts used to justify moving to Stage 1.

## Why This Matters For AI.703

For an A+/research-grade project, our GeoReuse evidence cannot stop at our own geometry diagnostics. We need a strong baseline story:

- reproduce upstream full-inference OpenVLA-OFT on LIBERO-Spatial;
- reproduce official VLA-Cache on the same benchmark;
- compare VLA-Cache/token-position behavior against our oracle-geometry correspondence diagnostics;
- report both positive and negative evidence clearly.

This keeps the project aligned with the original GeoReuse-VLA goal: a serious systems/research contribution, not a toy demo.

## Primary Upstream Sources

- VLA-Cache repository: `https://github.com/siyuhsu/vla-cache`
- VLA-Cache OpenVLA-OFT instructions: `https://github.com/siyuhsu/vla-cache/blob/main/src/openvla-oft/README_VLA_Cache.md`
- OpenVLA-OFT repository: `https://github.com/moojink/openvla-oft`
- OpenVLA-OFT LIBERO instructions: `https://github.com/moojink/openvla-oft/blob/main/LIBERO.md`
- Required LIBERO-Spatial checkpoint: `moojink/openvla-7b-oft-finetuned-libero-spatial`

## Candidate Pins

These were verified with `git ls-remote` from the GPU server on 28 September 2026:

- VLA-Cache: `a4909880573868dee2769343d52e793c0341678b`
- OpenVLA-OFT: `e4287e94541f459edc4feabc4e181f537cd569a8`

The pinned VLA-Cache source checkout is:

`/rhome/satyam/projects/georeuse-vla/third_party/vla-cache_a4909880573868dee2769343d52e793c0341678b`

The project-local baseline environment is:

`/rhome/satyam/projects/georeuse-vla/envs/micromamba/envs/openvla-oft-vla-cache`

The downloaded LIBERO-Spatial checkpoint is:

`/rhome/satyam/projects/georeuse-vla/third_party/vla-cache_a4909880573868dee2769343d52e793c0341678b/src/openvla-oft/checkpoints/openvla-7b-oft-finetuned-libero-spatial`

The refreshed baseline environment locks after compatibility pins are:

- `envs/locks/openvla-oft-vla-cache-conda-20260929T040926Z.yaml`
- `envs/locks/openvla-oft-vla-cache-pip-freeze-20260929T040926Z.txt`

## Server Directory Contract

All baseline files stay under:

`/rhome/satyam/projects/georeuse-vla`

Planned remote layout:

```text
/rhome/satyam/projects/georeuse-vla/
  third_party/
    vla-cache_<commit>/
  envs/
    micromamba/envs/openvla-oft-vla-cache/
    locks/openvla-oft-vla-cache-*.yaml
    locks/openvla-oft-vla-cache-pip-freeze-*.txt
  checkpoints/
    openvla-oft/
      openvla-7b-oft-finetuned-libero-spatial/
  runs/
    stage0-openvla-oft-full-inference/
    stage0-vla-cache/
  artifacts/
    stage0-baseline-reproduction/
```

## Reproduction Commands To Preserve

Official VLA-Cache OpenVLA-OFT path uses:

```bash
python vla_cache_scripts/download_model_local.py \
  --model_id moojink/openvla-7b-oft-finetuned-libero-spatial
```

Full inference without VLA-Cache:

```bash
python experiments/robot/libero/run_libero_eval.py \
  --pretrained_checkpoint checkpoints/openvla-7b-oft-finetuned-libero-spatial \
  --task_suite_name libero_spatial \
  --use_vla_cache False
```

Official VLA-Cache:

```bash
python experiments/robot/libero/run_libero_eval.py \
  --pretrained_checkpoint checkpoints/openvla-7b-oft-finetuned-libero-spatial \
  --task_suite_name libero_spatial \
  --use_vla_cache True
```

## Stage 0 Baseline Gates

Stage 0 is not complete until these are done:

1. Verify candidate pins with `git ls-remote`. Done.
2. Clone VLA-Cache under `/rhome/satyam/projects/georeuse-vla/third_party`. Done.
3. Create isolated `openvla-oft-vla-cache` environment. Done.
4. Install pinned robosuite, pinned LIBERO, and VLA-Cache's `src/openvla-oft` editable package. Done.
5. Download only the LIBERO-Spatial checkpoint first. Done.
6. Run a minimal import/config smoke. Done.
7. Run a tiny full-inference smoke. Done.
8. Run a tiny VLA-Cache smoke. Done.
9. Run a predeclared small paired baseline subset. Done.
10. Compare official VLA-Cache against our geometry sweep diagnostics. Done.
11. Write a Stage 0 refinement report. Done.

## Completed Smoke Results

The smoke runs below validate the baseline stack only. They are not the final Stage 0 statistical comparison.

Full inference without VLA-Cache:

- remote run: `/rhome/satyam/projects/georeuse-vla/runs/stage0-openvla-vla-cache-smoke/without-cache-tasks-0-trials-1-20260928T101855Z`
- local mirror: `/home/satyam/Documents/AI.703/artifacts/remote/stage0-openvla-vla-cache-smoke/without-cache-tasks-0-trials-1-20260928T101855Z`
- result: 1 episode, 1 success, success rate `1.0`
- average time per step: `235.2726` ms
- control frequency: `34.00` Hz
- primary/wrist token reuse: `0.00%` / `0.00%`

Official VLA-Cache:

- remote run: `/rhome/satyam/projects/georeuse-vla/runs/stage0-openvla-vla-cache-smoke/with-cache-tasks-0-trials-1-20260928T102002Z`
- local mirror: `/home/satyam/Documents/AI.703/artifacts/remote/stage0-openvla-vla-cache-smoke/with-cache-tasks-0-trials-1-20260928T102002Z`
- result: 1 episode, 1 success, success rate `1.0`
- average time per step: `180.0543` ms
- control frequency: `44.43` Hz
- primary/wrist token reuse: `31.33%` / `33.20%`

## Completed Paired Subset Results

This bounded comparison ran LIBERO-Spatial task ids `0,1,2`, seeds `7,13`, and one trial per task for both no-cache full inference and official VLA-Cache.

- remote comparison root: `/rhome/satyam/projects/georeuse-vla/runs/stage0-openvla-vla-cache-paired-subset/tasks-0+1+2-seeds-7+13-trials-1-20260929T041352Z`
- local comparison mirror: `/home/satyam/Documents/AI.703/artifacts/remote/stage0-openvla-vla-cache-paired-subset/tasks-0+1+2-seeds-7+13-trials-1-20260929T041352Z`

| mode | seed | tasks | episodes | successes | success_rate | mean_step_ms | mean_hz | mean_primary_reuse_% | mean_wrist_reuse_% |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| without-cache | 7 | 0,1,2 | 3 | 3 | 1.000 | 213.0484 | 40.30 | 0.00 | 0.00 |
| with-cache | 7 | 0,1,2 | 3 | 3 | 1.000 | 282.6719 | 28.65 | 31.96 | 33.47 |
| without-cache | 13 | 0,1,2 | 3 | 3 | 1.000 | 220.2914 | 37.11 | 0.00 | 0.00 |
| with-cache | 13 | 0,1,2 | 3 | 3 | 1.000 | 213.5157 | 38.87 | 31.96 | 33.47 |

This establishes reproducible paired baseline execution, but it is not yet the final Stage 0 comparison. Timing is not reported as a speedup claim at this scale.

## Cache-Geometry Gap Bridge

The first bridge analysis compares the observed official VLA-Cache primary reuse from the bounded subset against geometry-derived reuse budgets from the existing LIBERO camera-motion sweep.

- report: `/home/satyam/Documents/AI.703/analysis/stage0_cache_geometry_gap_20260929.md`
- rows: `/home/satyam/Documents/AI.703/analysis/stage0_cache_geometry_gap_20260929.json`
- visual: `/home/satyam/Documents/AI.703/artifacts/visual_proofs/stage0_cache_geometry_gap_20260929.svg`

Key stress-projection result:

| camera_x_shift_m | observed_primary_reuse_% | same_image_token_safe_% | geometry_valid_upper_bound_% | geometry_recoverable_moved_token_% | observed_minus_same_safe_% |
|---:|---:|---:|---:|---:|---:|
| 0.03 | 31.96 | 37.11 | 41.02 | 3.91 | -5.15 |
| 0.05 | 31.96 | 23.83 | 39.06 | 15.23 | 8.13 |

This supports the geometry-reuse premise under viewpoint motion, but it remains a bridge analysis. The next required experiment is direct VLA-Cache instrumentation on the same perturbed camera frames.

## Direct Static-Patch Probe

The first direct VLA-Cache shifted-frame probe ran the official visual static-patch selector, `find_static_patches`, on the same LIBERO camera-shifted frame pairs used by the geometry sweep.

- remote run: `/rhome/satyam/projects/georeuse-vla/runs/libero-vla-cache-static-patch-probe/libero-vla-cache-static-patch-probe/libero-spatial-task0-agentview-vla-cache-static-probe-20260929`
- local mirror: `/home/satyam/Documents/AI.703/artifacts/remote/libero-vla-cache-static-patch-probe/libero-spatial-task0-agentview-vla-cache-static-probe-20260929`
- report: `/home/satyam/Documents/AI.703/analysis/stage0_vla_cache_static_patch_probe_20260929.md`
- visual: `/home/satyam/Documents/AI.703/artifacts/visual_proofs/stage0_vla_cache_static_patch_probe_20260929.svg`

| camera_x_shift_m | official_static_patch_% | geometry_valid_% | same_token_valid_% | selected_same_token_precision_% | selected_moved_or_invalid_% |
|---:|---:|---:|---:|---:|---:|
| 0.00 | 58.59 | 100.00 | 100.00 | 100.00 | 0.00 |
| 0.01 | 58.59 | 92.19 | 92.19 | 100.00 | 0.00 |
| 0.03 | 57.81 | 39.84 | 35.94 | 39.19 | 60.81 |
| 0.05 | 53.12 | 38.67 | 24.22 | 38.97 | 61.03 |

This is direct evidence on perturbed frames for the official visual static-patch stage, before attention filtering. It strengthens the Stage 0 premise but does not replace the full attention-filtered VLA-Cache instrumentation.

## Compatibility Notes

- Important compatibility pins in the setup path: `mujoco==3.2.3`, `diffusers==0.27.2`, `huggingface_hub==0.25.2`, `tensorflow-metadata==1.14.0`, `wandb==0.13.1`, and `setuptools==69.5.1`.
- The checkpoint loader patches timestamped backups under the project-local checkpoint tree so the checkpoint resolves the current VLA-Cache OpenVLA model classes.
- The smoke runner skips rollout videos by default to avoid optional video-writer failures during setup checks. JSON summaries and stdout logs are still captured.
- There is a residual version-warning to document during the full baseline run: the checkpoint code warns about expected `transformers==4.40.1` and `tokenizers==0.19.1`, while the pinned upstream VLA-Cache/OpenVLA path resolves the VLA-Cache transformers fork and newer tokenizer stack.

## Project Scripts Added

Run these from the server source snapshot at:

`/rhome/satyam/projects/georeuse-vla/repo`

Create the isolated baseline environment:

```bash
./scripts/setup_vla_cache_baseline.sh
```

Download the LIBERO-Spatial OpenVLA-OFT checkpoint:

```bash
./scripts/download_openvla_oft_checkpoint.sh
```

Tiny full-inference smoke:

```bash
./scripts/run_vla_cache_smoke.sh without-cache 0 1
```

Tiny official VLA-Cache smoke:

```bash
./scripts/run_vla_cache_smoke.sh with-cache 0 1
```

Bounded paired subset:

```bash
./scripts/run_vla_cache_paired_subset.sh 0,1,2 7,13 1
```

The smoke runner uses `baselines/vla_cache/run_libero_subset_eval.py` because the upstream VLA-Cache script supports `num_trials_per_task` but always loops over all LIBERO tasks. Our subset runner imports the upstream implementation and calls the same model/env/run-task functions while restricting `task_ids` for controlled Stage 0 setup checks.

## Compute And Permission Policy

- This lane is inference/evaluation first, not training.
- Do not start any GPU training expected to take more than one hour without explicit user permission.
- For full 500-trial evaluations, estimate runtime first and ask before launching.
- Keep all downloads, caches, checkpoints, and environments under `/rhome/satyam/projects/georeuse-vla`.

## Immediate Next Action

Begin Stage 1: implement geometry-aware OpenVLA-OFT cache transport/filtering and instrument the attention-filtered VLA-Cache `task_relevant_selection` path. If the next evaluation estimate exceeds one hour or looks like a long GPU run, ask before launching.
