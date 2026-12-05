#!/usr/bin/env bash
set -euo pipefail

project_root=${GEOREUSE_ROOT:-/rhome/satyam/projects/georeuse-vla}
env_name=${GEOREUSE_VLA_CACHE_ENV:-openvla-oft-vla-cache}
vla_cache_commit=${GEOREUSE_VLA_CACHE_COMMIT:-a4909880573868dee2769343d52e793c0341678b}
mode=${1:-without-cache}
task_ids=${2:-0}
trials=${3:-1}
seed=${4:-7}
gpu_id=${CUDA_VISIBLE_DEVICES:-0}
run_family=${GEOREUSE_VLA_CACHE_RUN_FAMILY:-stage0-openvla-vla-cache-smoke}

case "$project_root" in
  /rhome/satyam/*) ;;
  *) echo "project_root must stay under /rhome/satyam" >&2; exit 2 ;;
esac

case "$mode" in
  with-cache) use_vla_cache=true ;;
  without-cache) use_vla_cache=false ;;
  *) echo "usage: $0 [with-cache|without-cache] [task_ids_csv] [trials_per_task] [seed]" >&2; exit 2 ;;
esac

micromamba="${GEOREUSE_MICROMAMBA:-$project_root/envs/bin/micromamba}"
repo_root="$project_root/repo"
openvla_dir="$project_root/third_party/vla-cache_${vla_cache_commit}/src/openvla-oft"
checkpoint="$openvla_dir/checkpoints/openvla-7b-oft-finetuned-libero-spatial"
run_root="$project_root/runs/$run_family/${mode}-tasks-${task_ids//,/+}-trials-${trials}-seed-${seed}-$(date -u +%Y%m%dT%H%M%SZ)"
env_prefix="$project_root/envs/micromamba/envs/$env_name"

if [[ ! -d "$checkpoint" ]]; then
  echo "missing checkpoint: $checkpoint" >&2
  echo "run: $repo_root/scripts/download_openvla_oft_checkpoint.sh" >&2
  exit 2
fi

export MAMBA_ROOT_PREFIX="$project_root/envs/micromamba"
export PIP_CACHE_DIR="$project_root/cache/pip"
export HF_HOME="$project_root/cache/huggingface"
export TRANSFORMERS_CACHE="$HF_HOME/transformers"
export TORCH_HOME="$project_root/cache/torch"
export TRITON_CACHE_DIR="$project_root/cache/triton"
export TMPDIR="$project_root/tmp"
export LIBERO_CONFIG_PATH="$project_root/.libero"
export PYTHONPATH="$project_root/third_party/LIBERO_archive_8f1084e3132a39270c3a13ebe37270a43ece2a01:$openvla_dir${PYTHONPATH:+:$PYTHONPATH}"
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
export CUDA_VISIBLE_DEVICES="$gpu_id"

if [[ -f "$project_root/envs/glvnd/egl_vendor.d/10_nvidia.json" ]]; then
  export __EGL_VENDOR_LIBRARY_FILENAMES="$project_root/envs/glvnd/egl_vendor.d/10_nvidia.json"
fi

mkdir -p "$run_root/logs"
cd "$openvla_dir"

"$micromamba" run --root-prefix "$MAMBA_ROOT_PREFIX" -p "$env_prefix" python "$repo_root/baselines/vla_cache/run_libero_subset_eval.py" \
  --openvla-oft-dir "$openvla_dir" \
  --pretrained-checkpoint "$checkpoint" \
  --task-suite-name libero_spatial \
  --task-ids "$task_ids" \
  --num-trials-per-task "$trials" \
  --use-vla-cache "$use_vla_cache" \
  --seed "$seed" \
  --local-log-dir "$run_root/logs" \
  --run-id-note "stage0-${mode}-subset" \
  2>&1 | tee "$run_root/stdout.log"

echo "Smoke run complete: $run_root"
