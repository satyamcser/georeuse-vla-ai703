#!/usr/bin/env bash
set -euo pipefail

project_root=${GEOREUSE_ROOT:-/rhome/satyam/projects/georeuse-vla}
env_name=${GEOREUSE_VLA_CACHE_ENV:-openvla-oft-vla-cache}
vla_cache_commit=${GEOREUSE_VLA_CACHE_COMMIT:-a4909880573868dee2769343d52e793c0341678b}
model_id=${1:-moojink/openvla-7b-oft-finetuned-libero-spatial}

case "$project_root" in
  /rhome/satyam/*) ;;
  *) echo "project_root must stay under /rhome/satyam" >&2; exit 2 ;;
esac

micromamba="${GEOREUSE_MICROMAMBA:-$project_root/envs/bin/micromamba}"
openvla_dir="$project_root/third_party/vla-cache_${vla_cache_commit}/src/openvla-oft"
env_prefix="$project_root/envs/micromamba/envs/$env_name"

export MAMBA_ROOT_PREFIX="$project_root/envs/micromamba"
export PIP_CACHE_DIR="$project_root/cache/pip"
export HF_HOME="$project_root/cache/huggingface"
export TRANSFORMERS_CACHE="$HF_HOME/transformers"
export TORCH_HOME="$project_root/cache/torch"
export TMPDIR="$project_root/tmp"
export LIBERO_CONFIG_PATH="$project_root/.libero"
export PYTHONPATH="$project_root/third_party/LIBERO_archive_8f1084e3132a39270c3a13ebe37270a43ece2a01:$openvla_dir${PYTHONPATH:+:$PYTHONPATH}"

mkdir -p "$HF_HOME" "$TRANSFORMERS_CACHE" "$TORCH_HOME" "$TMPDIR" "$openvla_dir/checkpoints"

cd "$openvla_dir"
"$micromamba" run --root-prefix "$MAMBA_ROOT_PREFIX" -p "$env_prefix" python vla_cache_scripts/download_model_local.py --model_id "$model_id"
