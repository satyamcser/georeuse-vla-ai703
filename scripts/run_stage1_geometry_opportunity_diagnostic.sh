#!/usr/bin/env bash
set -euo pipefail

root=/rhome/satyam/projects/georeuse-vla
repo="$root/repo"
upstream="$root/third_party/vla-cache_a4909880573868dee2769343d52e793c0341678b/src/openvla-oft"
gpu=${CUDA_VISIBLE_DEVICES:?Select an inventoried idle GPU}
run=${GEOREUSE_DIAGNOSTIC_RUN_ROOT:?Use a new unique run root}
[[ "$gpu" =~ ^[0-9]+$ && "$run" == "$root/runs/"* ]] || exit 2
if [[ "${1:-}" == --dry-run ]]; then
  printf 'Corrected cache-epoch task0 seed7 diagnostic; full geometry/selection/temporal traces; GPU=%s\n' "$gpu"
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
[[ "$cores" =~ ^[1-9][0-9]*$ ]] || exit 2
cat /proc/loadavg > "$run/cpu_before.txt"
awk -v cores="$cores" '{ exit ($1 > cores * 0.75) }' /proc/loadavg || exit 3
nvidia-smi --query-gpu=index,uuid,memory.free,utilization.gpu --format=csv,noheader,nounits > "$run/gpu_before.csv"
uuid=$(nvidia-smi -i "$gpu" --query-gpu=uuid --format=csv,noheader)
nvidia-smi --query-compute-apps=gpu_uuid,pid --format=csv,noheader,nounits > "$run/processes_before.csv"
if awk -F ', ' -v uuid="$uuid" '$1 == uuid { found=1 } END { exit !found }' "$run/processes_before.csv"; then
  printf 'GPU occupied; diagnostic safely deferred.\n' >&2
  exit 3
fi
read -r free util < <(nvidia-smi -i "$gpu" --query-gpu=memory.free,utilization.gpu --format=csv,noheader,nounits | tr -d ',')
(( free >= 23000 && util <= 5 )) || exit 3

export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export MAMBA_ROOT_PREFIX="$root/envs/micromamba"
export HF_HOME="$root/cache/huggingface" TRANSFORMERS_CACHE="$root/cache/huggingface/transformers"
export TORCH_HOME="$root/cache/torch" TRITON_CACHE_DIR="$root/cache/triton" CUDA_CACHE_PATH="$root/cache/cuda"
export XDG_CACHE_HOME="$root/cache/xdg" MPLCONFIGDIR="$root/cache/matplotlib"
export TMPDIR="$root/tmp" PYTHONPYCACHEPREFIX="$root/cache/pycache" LIBERO_CONFIG_PATH="$root/.libero"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export WANDB_MODE=disabled WANDB_DIR="$run"
export PYTHONPATH="$repo:$root/third_party/LIBERO_archive_8f1084e3132a39270c3a13ebe37270a43ece2a01:$upstream"
if [[ -f "$root/envs/glvnd/egl_vendor.d/10_nvidia.json" ]]; then
  export __EGL_VENDOR_LIBRARY_FILENAMES="$root/envs/glvnd/egl_vendor.d/10_nvidia.json"
fi
sha256sum "$repo/georeuse/transport/geometric_plan.py" "$repo/georeuse/types.py" \
  "$repo/georeuse/cache/kv_transport.py" "$repo/georeuse/geometry/projection.py" \
  "$repo/georeuse/experiments/libero_correspondence.py" \
  "$repo/georeuse/experiments/vla_cache_geometry_join.py" \
  "$repo/georeuse/experiments/vla_cache_rollout_geometry.py" \
  "$repo/georeuse/experiments/vla_cache_attention_probe.py" \
  "$repo/georeuse/experiments/temporal_frame_protocol.py" \
  "$repo/baselines/vla_cache/run_libero_subset_eval.py" \
  "$repo/baselines/vla_cache/run_libero_paired_profile.py" \
  "$repo/scripts/run_stage1_geometry_opportunity_diagnostic.sh" \
  "$upstream/experiments/robot/libero/run_libero_eval.py" \
  "$upstream/experiments/robot/openvla_utils.py" > "$run/source_sha256.txt"
cd "$upstream"
"$root/envs/bin/micromamba" run --root-prefix "$MAMBA_ROOT_PREFIX" \
  -p "$root/envs/micromamba/envs/openvla-oft-vla-cache" \
  python "$repo/baselines/vla_cache/run_libero_paired_profile.py" \
  --profile-label official --query-timing-path "$run/query_timing.jsonl" --require-idle-gpu \
  --openvla-oft-dir "$upstream" \
  --pretrained-checkpoint "$upstream/checkpoints/openvla-7b-oft-finetuned-libero-spatial" \
  --task-suite-name libero_spatial --task-ids 0 --num-trials-per-task 1 --seed 7 \
  --use-vla-cache true --local-log-dir "$run/logs" --run-id-note corrected-geometry-opportunity \
  --georeuse-cache-mode off --temporal-frame-protocol cache-epoch \
  --temporal-frame-trace "$run/temporal_frames.jsonl" \
  --vla-cache-selection-trace "$run/selection.jsonl" --vla-cache-selection-trace-detail full \
  --vla-cache-geometry-trace "$run/vla_cache_same_frame_geometry_trace.jsonl" \
  --vla-cache-geometry-trace-detail full --vla-cache-geometry-timing-trace-detail none \
  --kv-transport-trace-detail none 2>&1 | tee "$run/stdout.log"
