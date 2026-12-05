#!/usr/bin/env bash
set -euo pipefail

project_root=/rhome/satyam/projects/georeuse-vla
repo_root="$project_root/repo"
openvla_dir="$project_root/third_party/vla-cache_a4909880573868dee2769343d52e793c0341678b/src/openvla-oft"
env_prefix="$project_root/envs/micromamba/envs/openvla-oft-vla-cache"
gpu_id=${CUDA_VISIBLE_DEVICES:?Select one approved GPU}
cpu_cores=$(env -u OMP_NUM_THREADS -u OMP_THREAD_LIMIT nproc)
[[ "$cpu_cores" =~ ^[1-9][0-9]*$ ]] || exit 2
probe=false
minimum_free_mib=37000
seeds=(7 11 13)
if [[ "${1:-}" == --probe-approved || "${1:-}" == --probe-dry-run ]]; then
  probe=true
  minimum_free_mib=23000
  seeds=(7)
fi
if [[ -n "${GEOREUSE_MINIMUM_FREE_MIB:-}" ]]; then
  [[ "$GEOREUSE_MINIMUM_FREE_MIB" =~ ^[0-9]+$ ]] || exit 2
  minimum_free_mib=$GEOREUSE_MINIMUM_FREE_MIB
fi
default_family=stage1-official-georeuse-paired-20261002
[[ "$probe" == true ]] && default_family=stage1-3090-memory-fit-probe-20261002
run_family=${GEOREUSE_PAIRED_RUN_ROOT:-$project_root/runs/$default_family}
[[ "$gpu_id" =~ ^[0-9]+$ ]] || exit 2
[[ "$run_family" == "$project_root/runs/"* ]] || exit 2
profile_trace_mode=${GEOREUSE_PROFILE_TRACE_MODE:-instrumented}
temporal_protocol=${GEOREUSE_TEMPORAL_PROTOCOL:-faithful-upstream}
case "$temporal_protocol" in
  faithful-upstream|cache-epoch) ;;
  *) printf 'Invalid GEOREUSE_TEMPORAL_PROTOCOL.\n' >&2; exit 2 ;;
esac
temporal_trace=${GEOREUSE_TEMPORAL_TRACE:-false}
case "$temporal_trace" in
  true|false) ;;
  *) printf 'GEOREUSE_TEMPORAL_TRACE must be true or false.\n' >&2; exit 2 ;;
esac
case "$profile_trace_mode" in
  instrumented)
    georeuse_timing_trace_detail=summary
    kv_transport_trace_detail=summary
    ;;
  production)
    georeuse_timing_trace_detail=none
    kv_transport_trace_detail=none
    ;;
  *)
    printf 'GEOREUSE_PROFILE_TRACE_MODE must be instrumented or production.\n' >&2
    exit 2
    ;;
esac

if [[ "${1:-}" == --dry-run || "${1:-}" == --probe-dry-run ]]; then
  case_index=0
  for seed in "${seeds[@]}"; do
    labels=(official georeuse georeuse official)
    [[ "$seed" == 11 ]] && labels=(georeuse official official georeuse)
    [[ "$probe" == true ]] && labels=(official georeuse)
    for label in "${labels[@]}"; do
      printf 'case=%02d seed=%s condition=%s tasks=0,1,2,9 trials=1 GPU=%s temporal=%s trace=%s\n' \
        "$case_index" "$seed" "$label" "$gpu_id" "$temporal_protocol" "$temporal_trace"
      case_index=$((case_index + 1))
    done
  done
  exit 0
fi
[[ "${1:-}" == --approved || "${1:-}" == --probe-approved ]] || {
  printf 'Discuss occupancy, then pass --approved or --probe-approved.\n' >&2
  exit 2
}

mkdir "$run_family"
printf '%s\n' "$$" > "$run_family/runner.pid"
printf 'running\n' > "$run_family/status.txt"
finish() {
  local rc=$?
  printf '%s\n' "$rc" > "$run_family/exit_code.txt"
  date -u +%FT%TZ > "$run_family/ended_at.txt"
  printf 'exited\n' > "$run_family/status.txt"
}
trap finish EXIT
date -u +%FT%TZ > "$run_family/started_at.txt"
hostname > "$run_family/host.txt"
printf '%s\n' "$gpu_id" > "$run_family/gpu.txt"
printf '%s\n' "$cpu_cores" > "$run_family/cpu_cores.txt"
printf '%s\n' "$probe" > "$run_family/memory_fit_probe.txt"
printf '%s\n' "$minimum_free_mib" > "$run_family/minimum_free_mib.txt"
printf '%s\n' "$profile_trace_mode" > "$run_family/profile_trace_mode.txt"
printf '%s\n' "$temporal_protocol" > "$run_family/temporal_protocol.txt"
printf '%s\n' "$temporal_trace" > "$run_family/temporal_trace.txt"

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
export PYTHONPATH="$repo_root:$project_root/third_party/LIBERO_archive_8f1084e3132a39270c3a13ebe37270a43ece2a01:$openvla_dir:${PYTHONPATH:-}"
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl WANDB_MODE=disabled
export WANDB_DIR="$run_family"
if [[ -f "$project_root/envs/glvnd/egl_vendor.d/10_nvidia.json" ]]; then
  export __EGL_VENDOR_LIBRARY_FILENAMES="$project_root/envs/glvnd/egl_vendor.d/10_nvidia.json"
fi
mkdir -p "$CUDA_CACHE_PATH" "$XDG_CACHE_HOME" "$MPLCONFIGDIR" "$PYTHONPYCACHEPREFIX"
sha256sum "$repo_root/georeuse/transport/geometric_plan.py" \
  "$repo_root/georeuse/types.py" \
  "$repo_root/georeuse/cache/kv_transport.py" \
  "$repo_root/georeuse/experiments/libero_correspondence.py" \
  "$repo_root/georeuse/experiments/vla_cache_rollout_geometry.py" \
  "$repo_root/georeuse/experiments/vla_cache_attention_probe.py" \
  "$repo_root/georeuse/experiments/temporal_frame_protocol.py" \
  "$repo_root/baselines/vla_cache/run_libero_subset_eval.py" \
  "$repo_root/baselines/vla_cache/run_libero_paired_profile.py" \
  "$repo_root/scripts/run_stage1_paired_profile.sh" \
  "$openvla_dir/experiments/robot/libero/run_libero_eval.py" \
  "$openvla_dir/experiments/robot/openvla_utils.py" > "$run_family/source_sha256.txt"

# Record resident PIDs before the first case; a new GPU occupant stops further launches.
gpu_uuid=$(nvidia-smi -i "$gpu_id" --query-gpu=uuid --format=csv,noheader)
gpu_pids() {
  nvidia-smi --query-compute-apps=gpu_uuid,pid --format=csv,noheader,nounits |
    awk -F ', ' -v uuid="$gpu_uuid" '$1 == uuid { print $2 }' | LC_ALL=C sort
}
gpu_pids > "$run_family/initial_gpu_pids.txt"
if [[ -s "$run_family/initial_gpu_pids.txt" ]]; then
  printf 'Selected GPU has compute occupants; launch deferred.\n' >&2
  exit 3
fi
case_index=0
for seed in "${seeds[@]}"; do
  labels=(official georeuse georeuse official)
  [[ "$seed" == 11 ]] && labels=(georeuse official official georeuse)
  [[ "$probe" == true ]] && labels=(official georeuse)
  for label in "${labels[@]}"; do
    printf -v case_name 'case-%02d-%s-seed-%s' "$case_index" "$label" "$seed"
    run_dir="$run_family/$case_name"
    mkdir -p "$run_dir/logs"
    nvidia-smi --query-gpu=index,uuid,memory.free,utilization.gpu \
      --format=csv,noheader,nounits > "$run_dir/gpu_before.csv"
    cat /proc/loadavg > "$run_dir/cpu_load_before.txt"
    if ! awk -v cores="$cpu_cores" '{ exit ($1 > cores * 0.75) }' /proc/loadavg; then
      printf 'CPU load is too high for the paired timing protocol; remaining cases deferred.\n' >&2
      exit 3
    fi
    gpu_pids > "$run_dir/gpu_pids_before.txt"
    if [[ -n "$(LC_ALL=C comm -13 "$run_family/initial_gpu_pids.txt" "$run_dir/gpu_pids_before.txt")" ]]; then
      printf 'New GPU occupant detected; remaining cases deferred.\n' >&2
      exit 3
    fi
    # Give the preceding evaluation's utilization sampling window time to settle.
    for attempt in 1 2 3 4 5; do
      read -r free util < <(nvidia-smi -i "$gpu_id" \
        --query-gpu=memory.free,utilization.gpu --format=csv,noheader,nounits | tr -d ',')
      if (( free >= minimum_free_mib && util <= 5 )); then
        break
      fi
      sleep 2
    done
    if (( free < minimum_free_mib || util > 5 )); then
      printf 'GPU window changed; remaining cases deferred.\n' >&2
      exit 3
    fi
    mode=off
    geometry_args=()
    temporal_args=(--temporal-frame-protocol "$temporal_protocol")
    if [[ "$temporal_trace" == true ]]; then
      temporal_args+=(--temporal-frame-trace "$run_dir/temporal_frames.jsonl")
    fi
    if [[ "$label" == georeuse ]]; then
      mode=kv-transport-inline-filter-dynamic-wrist-risk
      geometry_args=(--vla-cache-geometry-trace "$run_dir/geometry.jsonl"
        --vla-cache-geometry-trace-detail none
        --vla-cache-geometry-timing-trace-detail "$georeuse_timing_trace_detail")
    fi
    cd "$openvla_dir"
    "$project_root/envs/bin/micromamba" run --root-prefix "$MAMBA_ROOT_PREFIX" -p "$env_prefix" \
      python "$repo_root/baselines/vla_cache/run_libero_paired_profile.py" \
      --profile-label "$label" --query-timing-path "$run_dir/query_timing.jsonl" \
      --require-idle-gpu \
      --openvla-oft-dir "$openvla_dir" \
      --pretrained-checkpoint "$openvla_dir/checkpoints/openvla-7b-oft-finetuned-libero-spatial" \
      --task-suite-name libero_spatial --task-ids 0,1,2,9 --num-trials-per-task 1 \
      --use-vla-cache true --seed "$seed" --local-log-dir "$run_dir/logs" \
      --run-id-note "$case_name" --vla-cache-selection-trace-detail none \
      --georeuse-cache-mode "$mode" --kv-transport-start-layer 2 \
      --kv-transport-trace-detail "$kv_transport_trace_detail" \
      "${geometry_args[@]}" "${temporal_args[@]}" \
      2>&1 | tee "$run_dir/stdout.log"
    case_index=$((case_index + 1))
  done
done
