#!/usr/bin/env bash
set -euo pipefail

project_root=${1:-/rhome/satyam/projects/georeuse-vla}
task_ids=${GEOREUSE_TASK_IDS:-0,1,2}
task_label=${task_ids//,/+}
seeds=${GEOREUSE_SEEDS:-7 11 13}
run_date=${GEOREUSE_RUN_DATE:-20260930}

repo_root="$project_root/repo"
vla_cache_commit="a4909880573868dee2769343d52e793c0341678b"
openvla_dir="$project_root/third_party/vla-cache_${vla_cache_commit}/src/openvla-oft"
checkpoint="$openvla_dir/checkpoints/openvla-7b-oft-finetuned-libero-spatial"
env_prefix="$project_root/envs/micromamba/envs/openvla-oft-vla-cache"
micromamba="$project_root/envs/bin/micromamba"
run_family_root="$project_root/runs/stage1-georeuse-multitask-comparison"

export MAMBA_ROOT_PREFIX="$project_root/envs/micromamba"
export PIP_CACHE_DIR="$project_root/cache/pip"
export HF_HOME="$project_root/cache/huggingface"
export TRANSFORMERS_CACHE="$HF_HOME/transformers"
export TORCH_HOME="$project_root/cache/torch"
export TRITON_CACHE_DIR="$project_root/cache/triton"
export TMPDIR="$project_root/tmp"
export LIBERO_CONFIG_PATH="$project_root/.libero"
export PYTHONPATH="$project_root/third_party/LIBERO_archive_8f1084e3132a39270c3a13ebe37270a43ece2a01:$openvla_dir:${PYTHONPATH:-}"
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
if [[ -f "$project_root/envs/glvnd/egl_vendor.d/10_nvidia.json" ]]; then
  export __EGL_VENDOR_LIBRARY_FILENAMES="$project_root/envs/glvnd/egl_vendor.d/10_nvidia.json"
fi

run_eval() {
  local mode=$1
  local seed=$2
  local run_note=$3
  local run_dir="$run_family_root/$mode/tasks-${task_label}-seed-${seed}-trials-1-${run_date}"
  shift 3

  mkdir -p "$run_dir/logs"
  cd "$openvla_dir"
  "$micromamba" run --root-prefix "$MAMBA_ROOT_PREFIX" -p "$env_prefix" \
    python "$repo_root/baselines/vla_cache/run_libero_subset_eval.py" \
      --openvla-oft-dir "$openvla_dir" \
      --pretrained-checkpoint "$checkpoint" \
      --task-suite-name libero_spatial \
      --task-ids "$task_ids" \
      --num-trials-per-task 1 \
      --use-vla-cache true \
      --seed "$seed" \
      --local-log-dir "$run_dir/logs" \
      --run-id-note "$run_note" \
      "$@" \
      2>&1 | tee "$run_dir/stdout.log"
}

for seed in $seeds; do
  run_eval \
    official-vla-cache \
    "$seed" \
    "stage1-multitask-official-vla-cache-seed-${seed}"

  run_eval \
    georeuse-transport-target \
    "$seed" \
    "stage1-multitask-georeuse-transport-target-seed-${seed}" \
    --vla-cache-selection-trace "$run_family_root/georeuse-transport-target/tasks-${task_label}-seed-${seed}-trials-1-${run_date}/vla_cache_selection_trace.jsonl" \
    --vla-cache-geometry-trace "$run_family_root/georeuse-transport-target/tasks-${task_label}-seed-${seed}-trials-1-${run_date}/vla_cache_same_frame_geometry_trace.jsonl" \
    --georeuse-cache-mode transport-target-filter

  run_eval \
    georeuse-kv-pruning-layer \
    "$seed" \
    "stage1-multitask-georeuse-kv-pruning-layer-seed-${seed}" \
    --vla-cache-selection-trace "$run_family_root/georeuse-kv-pruning-layer/tasks-${task_label}-seed-${seed}-trials-1-${run_date}/vla_cache_selection_trace.jsonl" \
    --vla-cache-geometry-trace "$run_family_root/georeuse-kv-pruning-layer/tasks-${task_label}-seed-${seed}-trials-1-${run_date}/vla_cache_same_frame_geometry_trace.jsonl" \
    --georeuse-cache-mode kv-transport-inline-filter \
    --kv-transport-start-layer 2 \
    --kv-transport-trace-detail summary
done

printf 'Stage 1 multi-task comparison complete: %s\n' "$run_family_root"
