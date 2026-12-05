#!/usr/bin/env bash
set -euo pipefail

root=/rhome/satyam/projects/georeuse-vla
repo="$root/repo"
upstream="$root/third_party/vla-cache_a4909880573868dee2769343d52e793c0341678b/src/openvla-oft"
gpu=${CUDA_VISIBLE_DEVICES:?Select an inventoried idle GPU}
run=${GEOREUSE_DIAGNOSTIC_RUN_ROOT:?Use a new unique project run root}
boundaries=${GEOREUSE_VISION_BOUNDARY_TRACE:-false}
coherence=${GEOREUSE_FRAME_COHERENCE_TRACE:-false}
origins=${GEOREUSE_SENSOR_ORIGIN_TRACE:-false}
decoder=${GEOREUSE_DECODER_BOUNDARY_TRACE:-false}
[[ "$boundaries" == true || "$boundaries" == false ]] || exit 2
[[ "$coherence" == true || "$coherence" == false ]] || exit 2
[[ "$origins" == true || "$origins" == false ]] || exit 2
[[ "$decoder" == true || "$decoder" == false ]] || exit 2
[[ "$decoder" == false || ( "$boundaries" == true && "$coherence" == true && "$origins" == true ) ]] || exit 2
[[ "$origins" == false || "$coherence" == true ]] || exit 2
boundary_args=()
coherence_args=()
origin_args=()
decoder_args=()
run_note=slot-provenance-shadow
if [[ "$boundaries" == true ]]; then
  boundary_args=(--vision-boundary-trace "$run/vision_boundaries.jsonl")
  run_note=vision-projection-boundary-shadow
fi
if [[ "$coherence" == true ]]; then
  coherence_args=(--frame-coherence-trace "$run/frame_coherence.jsonl")
  run_note=frame-coherence-shadow
fi
if [[ "$origins" == true ]]; then
  origin_args=(--sensor-origin-trace "$run/sensor_origins.jsonl")
  run_note=sensor-origin-coherence-shadow
fi
if [[ "$decoder" == true ]]; then
  decoder_args=(--decoder-boundary-trace "$run/decoder_boundaries.jsonl")
fi
[[ "$gpu" =~ ^[0-9]+$ && "$run" == "$root/runs/"* ]] || exit 2
if [[ "${1:-}" == --dry-run ]]; then
  printf 'Official cache-epoch task0 seed7 diagnostic; NOT latency; GPU=%s boundaries=%s coherence=%s origins=%s decoder=%s\n' "$gpu" "$boundaries" "$coherence" "$origins" "$decoder"
  exit 0
fi
[[ "${1:-}" == --approved ]] || exit 2
mkdir "$run"
printf '%s\n' "$$" > "$run/runner.pid"
finish() {
  printf '%s\n' "$?" > "$run/exit_code.txt"
  date -u +%FT%TZ > "$run/ended_at.txt"
}
trap finish EXIT
date -u +%FT%TZ > "$run/started_at.txt"
hostname > "$run/host.txt"
printf '%s\n' "$gpu" > "$run/gpu.txt"
cores=$(env -u OMP_NUM_THREADS -u OMP_THREAD_LIMIT nproc)
cat /proc/loadavg > "$run/cpu_before.txt"
awk -v cores="$cores" '{ exit ($1 > cores * 0.75) }' /proc/loadavg || exit 3
nvidia-smi --query-gpu=index,uuid,name,memory.total,memory.free,utilization.gpu --format=csv,noheader,nounits > "$run/gpu_before.csv"
uuid=$(nvidia-smi -i "$gpu" --query-gpu=uuid --format=csv,noheader)
nvidia-smi --query-compute-apps=gpu_uuid,pid --format=csv,noheader,nounits > "$run/processes_before.csv"
if awk -F ', ' -v uuid="$uuid" '$1 == uuid { found=1 } END { exit !found }' "$run/processes_before.csv"; then
  printf 'GPU occupied; safely deferred without process changes.\n' >&2
  exit 3
fi
name=$(nvidia-smi -i "$gpu" --query-gpu=name --format=csv,noheader)
minimum=23000
if [[ "$name" == *A6000* ]]; then minimum=37000
elif [[ "$name" != *"RTX 3090"* ]]; then exit 3
fi
read -r free util < <(nvidia-smi -i "$gpu" --query-gpu=memory.free,utilization.gpu --format=csv,noheader,nounits | tr -d ',')
(( free >= minimum && util <= 5 )) || exit 3

export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export MAMBA_ROOT_PREFIX="$root/envs/micromamba"
export HF_HOME="$root/cache/huggingface" TRANSFORMERS_CACHE="$root/cache/huggingface/transformers"
export TORCH_HOME="$root/cache/torch" TRITON_CACHE_DIR="$root/cache/triton" CUDA_CACHE_PATH="$root/cache/cuda"
export XDG_CACHE_HOME="$root/cache/xdg" MPLCONFIGDIR="$root/cache/matplotlib"
export TMPDIR="$root/tmp" PYTHONPYCACHEPREFIX="$root/cache/pycache" LIBERO_CONFIG_PATH="$root/.libero"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
if [[ "$boundaries" == true && "$coherence" == true && "$origins" == true ]]; then
  export MUJOCO_EGL_DEVICE_ID="$gpu"
  run_note=joint-frame-feature-lineage-shadow
fi
if [[ "$decoder" == true ]]; then run_note=decoder-boundary-numerical-shadow; fi
export WANDB_MODE=disabled WANDB_DIR="$run"
export PYTHONPATH="$repo:$root/third_party/LIBERO_archive_8f1084e3132a39270c3a13ebe37270a43ece2a01:$upstream"
if [[ -f "$root/envs/glvnd/egl_vendor.d/10_nvidia.json" ]]; then
  export __EGL_VENDOR_LIBRARY_FILENAMES="$root/envs/glvnd/egl_vendor.d/10_nvidia.json"
fi
lib="$root/envs/micromamba/envs/openvla-oft-vla-cache/lib/python3.10/site-packages/transformers"
sha256sum "$repo/georeuse/experiments/cache_slot_provenance.py" \
  "$repo/georeuse/experiments/cache_slot_observer.py" "$repo/georeuse/experiments/cache_slot_trace.py" \
  "$repo/georeuse/experiments/vision_boundary_capture.py" \
  "$repo/georeuse/experiments/frame_coherence_capture.py" \
  "$repo/georeuse/experiments/sensor_origin_observer.py" \
  "$repo/georeuse/experiments/sensor_origin_trace.py" \
  "$repo/georeuse/experiments/metric_depth_lineage.py" \
  "$repo/georeuse/experiments/contained_import_logging.py" \
  "$repo/georeuse/experiments/joint_capture_device.py" \
  "$repo/analysis/stage1_renderer_ray_contract.py" \
  "$repo/georeuse/experiments/model_pixel_registration.py" \
  "$root/third_party/robosuite_archive_fbee5844ff5632f5b5698e204ec5357ca50be0df/robosuite/utils/log_utils.py" \
  "$root/third_party/robosuite_archive_fbee5844ff5632f5b5698e204ec5357ca50be0df/robosuite/utils/observables.py" \
  "$root/third_party/robosuite_archive_fbee5844ff5632f5b5698e204ec5357ca50be0df/robosuite/environments/base.py" \
  "$root/third_party/robosuite_archive_fbee5844ff5632f5b5698e204ec5357ca50be0df/robosuite/utils/binding_utils.py" \
  "$repo/georeuse/transport/geometric_plan.py" "$repo/georeuse/types.py" \
  "$repo/georeuse/cache/kv_transport.py" "$repo/georeuse/geometry/projection.py" \
  "$repo/georeuse/experiments/libero_correspondence.py" \
  "$repo/georeuse/experiments/vla_cache_geometry_join.py" \
  "$repo/georeuse/experiments/vla_cache_rollout_geometry.py" \
  "$repo/georeuse/experiments/vla_cache_attention_probe.py" \
  "$repo/georeuse/experiments/temporal_frame_protocol.py" \
  "$repo/baselines/vla_cache/run_libero_subset_eval.py" \
  "$repo/baselines/vla_cache/run_libero_paired_profile.py" \
  "$repo/scripts/run_stage1_cache_slot_diagnostic.sh" \
  "$upstream/experiments/robot/libero/run_libero_eval.py" \
  "$upstream/experiments/robot/openvla_utils.py" \
  "$upstream/experiments/robot/robot_utils.py" \
  "$upstream/prismatic/extern/hf/modeling_prismatic.py" \
  "$root/cache/huggingface/modules/transformers_modules/openvla-7b-oft-finetuned-libero-spatial/modeling_prismatic.py" \
  "$lib/cache_utils.py" "$lib/models/llama/modeling_llama.py" > "$run/source_sha256.txt"
if [[ "$decoder" == true ]]; then
  sha256sum "$repo/georeuse/experiments/decoder_boundary_capture.py" \
    "$repo/georeuse/experiments/isolated_decoder_reference.py" \
    "$repo/scripts/run_stage1_decoder_boundary_diagnostic.sh" \
    "$repo/analysis/stage1_decoder_numerical_shadow_protocol_20261004.md" >> "$run/source_sha256.txt"
fi
cd "$upstream"
"$root/envs/bin/micromamba" run --root-prefix "$MAMBA_ROOT_PREFIX" \
  -p "$root/envs/micromamba/envs/openvla-oft-vla-cache" \
  python "$repo/baselines/vla_cache/run_libero_paired_profile.py" \
  --profile-label official --query-timing-path "$run/query_timing.jsonl" --require-idle-gpu \
  --openvla-oft-dir "$upstream" \
  --pretrained-checkpoint "$upstream/checkpoints/openvla-7b-oft-finetuned-libero-spatial" \
  --task-suite-name libero_spatial --task-ids 0 --num-trials-per-task 1 --seed 7 \
  --use-vla-cache true --local-log-dir "$run/logs" --run-id-note "$run_note" \
  --georeuse-cache-mode off --temporal-frame-protocol cache-epoch \
  --cache-slot-trace "$run/cache_slots.jsonl" --temporal-frame-trace "$run/temporal_frames.jsonl" \
  "${boundary_args[@]}" \
  "${coherence_args[@]}" \
  "${origin_args[@]}" \
  "${decoder_args[@]}" \
  --vla-cache-selection-trace "$run/selection.jsonl" --vla-cache-selection-trace-detail full \
  --vla-cache-geometry-trace "$run/vla_cache_same_frame_geometry_trace.jsonl" \
  --vla-cache-geometry-trace-detail full --vla-cache-geometry-timing-trace-detail none \
  --kv-transport-trace-detail none 2>&1 | tee "$run/stdout.log"
