#!/usr/bin/env bash
set -euo pipefail

root=/rhome/satyam/projects/georeuse-vla
repo="$root/repo"
run=${GEOREUSE_RENDERER_RUN_ROOT:?Use a new project run root}
gpu=${CUDA_VISIBLE_DEVICES:?Select an inventoried idle physical GPU}
[[ "$run" == "$root/runs/"* && "$gpu" =~ ^[0-9]+$ ]] || exit 2
if [[ "${1:-}" == --dry-run ]]; then
  printf 'Toy renderer only; 2 cameras x 2 shapes; GPU=%s; no model/policy\n' "$gpu"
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

# Same prelaunch occupancy/capacity checks as the existing diagnostic runner.
cores=$(env -u OMP_NUM_THREADS -u OMP_THREAD_LIMIT nproc)
cat /proc/loadavg > "$run/cpu_before.txt"
awk -v cores="$cores" '{ exit ($1 > cores * 0.75) }' /proc/loadavg || exit 3
nvidia-smi --query-gpu=index,uuid,name,memory.total,memory.free,utilization.gpu --format=csv,noheader,nounits > "$run/gpu_before.csv"
uuid=$(nvidia-smi -i "$gpu" --query-gpu=uuid --format=csv,noheader)
nvidia-smi --query-compute-apps=gpu_uuid,pid --format=csv,noheader,nounits > "$run/processes_before.csv"
if awk -F ', ' -v uuid="$uuid" '$1 == uuid { found=1 } END { exit !found }' "$run/processes_before.csv"; then
  printf 'Selected GPU occupied; defer without interference.\n' >&2
  exit 3
fi
name=$(nvidia-smi -i "$gpu" --query-gpu=name --format=csv,noheader)
minimum=23000
if [[ "$name" == *A6000* ]]; then minimum=37000
elif [[ "$name" != *"RTX 3090"* ]]; then exit 3
fi
read -r free util < <(nvidia-smi -i "$gpu" --query-gpu=memory.free,utilization.gpu --format=csv,noheader,nounits | tr -d ',')
(( free >= minimum && util <= 5 )) || exit 3

export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export TMPDIR="$root/tmp" PYTHONPYCACHEPREFIX="$root/cache/pycache"
export XDG_CACHE_HOME="$root/cache/xdg" CUDA_CACHE_PATH="$root/cache/cuda"
export MPLCONFIGDIR="$root/cache/matplotlib" HF_HOME="$root/cache/huggingface"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 LIBERO_CONFIG_PATH="$root/.libero"
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl MUJOCO_EGL_DEVICE_ID="$gpu"
export PYTHONPATH="$repo"
if [[ -f "$root/envs/glvnd/egl_vendor.d/10_nvidia.json" ]]; then
  export __EGL_VENDOR_LIBRARY_FILENAMES="$root/envs/glvnd/egl_vendor.d/10_nvidia.json"
fi
archive="$root/third_party/robosuite_archive_fbee5844ff5632f5b5698e204ec5357ca50be0df/robosuite"
sha256sum "$repo/analysis/stage1_renderer_ray_contract.py" \
  "$repo/georeuse/experiments/contained_import_logging.py" \
  "$repo/georeuse/experiments/libero_correspondence.py" \
  "$repo/scripts/run_stage1_renderer_ray_probe.sh" \
  "$archive/utils/binding_utils.py" "$archive/utils/camera_utils.py" \
  "$archive/utils/log_utils.py" "$archive/renderers/context/egl_context.py" \
  "$archive/macros.py" > "$run/source_sha256.txt"
cd "$run"
"$root/envs/micromamba/envs/openvla-oft-vla-cache/bin/python" \
  -m analysis.stage1_renderer_ray_contract --run-root "$run" 2>&1 | tee "$run/stdout.log"
