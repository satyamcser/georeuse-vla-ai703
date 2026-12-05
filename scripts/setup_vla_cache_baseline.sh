#!/usr/bin/env bash
set -euo pipefail

project_root=${GEOREUSE_ROOT:-/rhome/satyam/projects/georeuse-vla}
env_name=${GEOREUSE_VLA_CACHE_ENV:-openvla-oft-vla-cache}
vla_cache_commit=${GEOREUSE_VLA_CACHE_COMMIT:-a4909880573868dee2769343d52e793c0341678b}
libero_commit=${GEOREUSE_LIBERO_COMMIT:-8f1084e3132a39270c3a13ebe37270a43ece2a01}
robosuite_commit=${GEOREUSE_ROBOSUITE_COMMIT:-fbee5844ff5632f5b5698e204ec5357ca50be0df}

case "$project_root" in
  /rhome/satyam/*) ;;
  *) echo "project_root must stay under /rhome/satyam" >&2; exit 2 ;;
esac

repo_root="$project_root/repo"
openvla_dir="$project_root/third_party/vla-cache_${vla_cache_commit}/src/openvla-oft"
libero_dir="$project_root/third_party/LIBERO_archive_${libero_commit}"
robosuite_dir="$project_root/third_party/robosuite_archive_${robosuite_commit}"
micromamba="${GEOREUSE_MICROMAMBA:-$project_root/envs/bin/micromamba}"
env_prefix="$project_root/envs/micromamba/envs/$env_name"

for required in "$repo_root" "$openvla_dir" "$libero_dir" "$robosuite_dir" "$micromamba"; do
  if [[ ! -e "$required" ]]; then
    echo "missing required path: $required" >&2
    exit 2
  fi
done

export MAMBA_ROOT_PREFIX="$project_root/envs/micromamba"
export PIP_CACHE_DIR="$project_root/cache/pip"
export HF_HOME="$project_root/cache/huggingface"
export TRANSFORMERS_CACHE="$HF_HOME/transformers"
export TORCH_HOME="$project_root/cache/torch"
export TRITON_CACHE_DIR="$project_root/cache/triton"
export TMPDIR="$project_root/tmp"
export LIBERO_CONFIG_PATH="$project_root/.libero"
export PYTHONPATH="$libero_dir:$openvla_dir${PYTHONPATH:+:$PYTHONPATH}"

mkdir -p \
  "$MAMBA_ROOT_PREFIX" \
  "$PIP_CACHE_DIR" \
  "$HF_HOME" \
  "$TRANSFORMERS_CACHE" \
  "$TORCH_HOME" \
  "$TRITON_CACHE_DIR" \
  "$TMPDIR" \
  "$project_root/envs/locks"

if [[ ! -x "$env_prefix/bin/python" ]]; then
  "$micromamba" --root-prefix "$MAMBA_ROOT_PREFIX" create -y -p "$env_prefix" --override-channels -c conda-forge python=3.10
fi

"$micromamba" run --root-prefix "$MAMBA_ROOT_PREFIX" -p "$env_prefix" python -m pip install --upgrade pip setuptools wheel
"$micromamba" run --root-prefix "$MAMBA_ROOT_PREFIX" -p "$env_prefix" python -m pip install -e "$robosuite_dir"
"$micromamba" run --root-prefix "$MAMBA_ROOT_PREFIX" -p "$env_prefix" python -m pip install -e "$libero_dir"
"$micromamba" run --root-prefix "$MAMBA_ROOT_PREFIX" -p "$env_prefix" python -m pip install \
  "bddl==1.0.1" \
  "cloudpickle==2.1.0" \
  "easydict==1.9" \
  "future==0.18.2" \
  "gym==0.25.2" \
  "thop==0.1.1-2209072238"
"$micromamba" run --root-prefix "$MAMBA_ROOT_PREFIX" -p "$env_prefix" python -m pip install -e "$openvla_dir"
"$micromamba" run --root-prefix "$MAMBA_ROOT_PREFIX" -p "$env_prefix" python -m pip install \
  "diffusers==0.27.2" \
  "huggingface_hub==0.25.2" \
  "mujoco==3.2.3" \
  "opencv-python<4.12" \
  "setuptools==69.5.1" \
  "tensorflow-metadata==1.14.0" \
  "wandb==0.13.1"

timestamp=$(date -u +%Y%m%dT%H%M%SZ)
"$micromamba" --root-prefix "$MAMBA_ROOT_PREFIX" env export -p "$env_prefix" > "$project_root/envs/locks/${env_name}-conda-${timestamp}.yaml"
"$micromamba" run --root-prefix "$MAMBA_ROOT_PREFIX" -p "$env_prefix" python -m pip freeze > "$project_root/envs/locks/${env_name}-pip-freeze-${timestamp}.txt"

"$micromamba" run --root-prefix "$MAMBA_ROOT_PREFIX" -p "$env_prefix" python - <<'PY'
import importlib
for name in ("torch", "transformers", "libero.libero", "robosuite", "draccus", "cv2"):
    module = importlib.import_module(name)
    version = getattr(module, "__version__", "unknown")
    print(f"{name}={version}")
PY

echo "VLA-Cache baseline environment ready: $env_prefix"
