#!/usr/bin/env bash
set -euo pipefail

project=/rhome/satyam/projects/georeuse-vla
job=$(dirname "$(realpath -e "$0")")
uuid=${1:?Pass the approved physical GPU UUID}
[[ $(id -un) == satyam && $job == "$project/runs/kv-batched-copy-gpu-"* ]]
test -w "$job"

cores=$(env -u OMP_NUM_THREADS -u OMP_THREAD_LIMIT nproc)
awk -v cores="$cores" '{ print "cpu_load=" $1 ", cores=" cores; exit !($1 <= cores*0.75) }' /proc/loadavg
nvidia-smi -i "$uuid" --query-gpu=uuid,memory.free,utilization.gpu \
    --format=csv,noheader,nounits | tee "$job/gpu_before.txt"
awk -F, -v uuid="$uuid" '$1 == uuid && $2 >= 2048 && $3 <= 5 {ok=1} END {exit !ok}' "$job/gpu_before.txt"
apps=$(nvidia-smi --query-compute-apps=gpu_uuid,pid --format=csv,noheader,nounits)
if printf '%s\n' "$apps" | grep -Fq "$uuid,"; then exit 3; fi
sha256sum "$job/kv_batched_copy_probe.py" "$0" "$project/repo/georeuse/cache/kv_transport.py" |
    tee "$job/input_sha256.txt"

mkdir -m 700 "$job/tmp" "$job/cache" "$job/config"
export CUDA_VISIBLE_DEVICES="$uuid" CUDA_CACHE_PATH="$job/cache/cuda"
export TRITON_CACHE_DIR="$job/cache/triton" TRITON_HOME="$job/cache/triton-home"
export XDG_CACHE_HOME="$job/cache" XDG_CONFIG_HOME="$job/config" TMPDIR="$job/tmp"
export TORCH_HOME="$job/cache/torch" HF_HOME="$job/cache/hf" MPLCONFIGDIR="$job/config/matplotlib"
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 PYTHONPATH="$project/repo"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
py="$project/envs/micromamba/envs/openvla-oft-vla-cache/bin/python"

set +e
timeout --kill-after=8s 100s "$py" -B -c '
import importlib.util
import os
import sys
from pathlib import Path

print(f"runner_pid={os.getpid()}", flush=True)
root = Path(sys.argv[1])
spec = importlib.util.spec_from_file_location("kv_copy_experiment", root / "kv_batched_copy_probe.py")
module = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = module
spec.loader.exec_module(module)
module.ROOT = root.parent.parent
sys.argv = [sys.argv[0], "gpu", str(root / "gpu-result.json"), "--gpu-uuid", os.environ["CUDA_VISIBLE_DEVICES"]]
module.main()
' "$job" 2>&1 | tee "$job/runner.log"
rc=${PIPESTATUS[0]}
printf '%s\n' "$rc" | tee "$job/exit_code.txt"
nvidia-smi -i "$uuid" --query-gpu=uuid,memory.free,utilization.gpu \
    --format=csv,noheader,nounits | tee "$job/gpu_after.txt"
nvidia-smi --query-compute-apps=gpu_uuid,pid --format=csv,noheader,nounits |
    awk -F, -v uuid="$uuid" '$1==uuid' | tee "$job/compute_after.txt"
exit "$rc"
