#!/usr/bin/env bash
set -euo pipefail

project_root=/rhome/satyam/projects/georeuse-vla
repo_root="$project_root/repo"
openvla_dir="$project_root/third_party/vla-cache_a4909880573868dee2769343d52e793c0341678b/src/openvla-oft"
env_prefix="$project_root/envs/micromamba/envs/openvla-oft-vla-cache"
mode=kv-transport-inline-filter-dynamic-wrist-risk
run_family="$project_root/runs/stage1-kv-dynamic-wrist-risk-mixed-profile-count-cache-optimized"
gpu_id=${CUDA_VISIBLE_DEVICES:?Select exactly one GPU before launching}
[[ "$gpu_id" =~ ^[0-9]+$ ]] || exit 2

# An existing run family prevents duplicate launches from later heartbeat checks.
mkdir "$run_family"
printf 'running\n' > "$run_family/status.txt"
printf '%s\n' "$$" > "$run_family/runner.pid"
finish() {
  local rc=$?
  printf '%s\n' "$rc" > "$run_family/exit_code.txt"
  printf 'exited\n' > "$run_family/status.txt"
}
trap finish EXIT

export MAMBA_ROOT_PREFIX="$project_root/envs/micromamba"
export PIP_CACHE_DIR="$project_root/cache/pip"
export HF_HOME="$project_root/cache/huggingface"
export TRANSFORMERS_CACHE="$HF_HOME/transformers"
export TORCH_HOME="$project_root/cache/torch"
export TRITON_CACHE_DIR="$project_root/cache/triton"
export CUDA_CACHE_PATH="$project_root/cache/cuda"
export XDG_CACHE_HOME="$project_root/cache/xdg"
export MPLCONFIGDIR="$project_root/cache/matplotlib"
export TMPDIR="$project_root/tmp"
export LIBERO_CONFIG_PATH="$project_root/.libero"
export PYTHONPYCACHEPREFIX="$project_root/cache/pycache"
export PYTHONPATH="$project_root/third_party/LIBERO_archive_8f1084e3132a39270c3a13ebe37270a43ece2a01:$openvla_dir:${PYTHONPATH:-}"
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
export WANDB_MODE=disabled
export WANDB_DIR="$run_family"
export CUDA_VISIBLE_DEVICES="$gpu_id"
if [[ -f "$project_root/envs/glvnd/egl_vendor.d/10_nvidia.json" ]]; then
  export __EGL_VENDOR_LIBRARY_FILENAMES="$project_root/envs/glvnd/egl_vendor.d/10_nvidia.json"
fi
mkdir -p "$CUDA_CACHE_PATH" "$XDG_CACHE_HOME" "$MPLCONFIGDIR" "$PYTHONPYCACHEPREFIX"

date -u +%FT%TZ > "$run_family/started_at.txt"
hostname > "$run_family/host.txt"
printf '%s\n' "$gpu_id" > "$run_family/gpu.txt"
sha256sum "$repo_root/georeuse/transport/geometric_plan.py" > "$run_family/transport_plan_sha256.txt"
for seed in 7 11 13; do
  run_dir="$run_family/$mode/tasks-0+1+2+9-seed-$seed-trials-1-20261002"
  mkdir -p "$run_dir/logs"
  cd "$openvla_dir"
  "$project_root/envs/bin/micromamba" run --root-prefix "$MAMBA_ROOT_PREFIX" -p "$env_prefix" \
    python "$repo_root/baselines/vla_cache/run_libero_subset_eval.py" \
    --openvla-oft-dir "$openvla_dir" \
    --pretrained-checkpoint "$openvla_dir/checkpoints/openvla-7b-oft-finetuned-libero-spatial" \
    --task-suite-name libero_spatial --task-ids 0,1,2,9 \
    --num-trials-per-task 1 --use-vla-cache true --seed "$seed" \
    --local-log-dir "$run_dir/logs" \
    --run-id-note "stage1-count-cache-profile-seed-$seed" \
    --vla-cache-selection-trace-detail none \
    --vla-cache-geometry-trace "$run_dir/vla_cache_same_frame_geometry_trace.jsonl" \
    --vla-cache-geometry-trace-detail none \
    --vla-cache-geometry-timing-trace-detail summary \
    --georeuse-cache-mode "$mode" --kv-transport-start-layer 2 \
    --kv-transport-trace-detail summary \
    2>&1 | tee "$run_dir/stdout.log"
done
