#!/usr/bin/env bash
# Kill-test capture (owner approval 2026-12-05 "both"). Engineering run, not certification.
# Usage: run_shift_capture.sh <run_root> <host_kind: lab62|abi> <gpu_index> <gpu_uuid> <min_free_mib>
# Cases (tasks 0,1,2,9; seed 7; agentview shifted along world x after query 1):
#   official shift 0 (control); full / official / georeuse at 0.03 m and 0.05 m.
set -uo pipefail
run_root=${1:?}; host_kind=${2:?}; gpu_index=${3:?}; gpu_uuid=${4:?}; min_free=${5:?}
cd "$run_root" || exit 2
case "$host_kind" in
  lab62)
    P=/rhome/satyam/projects/georeuse-vla
    repo="$P/repo"; openvla="$P/third_party/vla-cache_a4909880573868dee2769343d52e793c0341678b/src/openvla-oft"
    libero="$P/third_party/LIBERO_archive_8f1084e3132a39270c3a13ebe37270a43ece2a01"
    export MAMBA_ROOT_PREFIX="$P/envs/micromamba" LIBERO_CONFIG_PATH="$P/.libero"
    pyrun=("$P/envs/bin/micromamba" run --root-prefix "$MAMBA_ROOT_PREFIX" -p "$P/envs/micromamba/envs/openvla-oft-vla-cache" python3.10)
    ckpt=${CAPTURE_CKPT:?private checkpoint required}
    [[ -f "$P/envs/glvnd/egl_vendor.d/10_nvidia.json" ]] && export __EGL_VENDOR_LIBRARY_FILENAMES="$P/envs/glvnd/egl_vendor.d/10_nvidia.json"
    ;;
  abi)
    P=$HOME/georeuse-vla-abi
    repo="$P/repo"; openvla="$P/third_party/vla-cache_a4909880573868dee2769343d52e793c0341678b/src/openvla-oft"
    libero="$P/third_party/LIBERO_archive_8f1084e3132a39270c3a13ebe37270a43ece2a01"
    export LIBERO_CONFIG_PATH="$P/.libero"
    pyrun=("$P/env/bin/python")
    ckpt="$P/ckpt/openvla-7b-oft-finetuned-libero-spatial"
    ;;
  *) exit 2 ;;
esac
capture="$run_root/overlay/run_libero_shift_capture.py"
printf 'running\n' > status.txt; printf '%s\n' "$$" > capture.pid
date -u +%FT%TZ > started_at.txt; hostname > host.txt; nproc > cpu_cores.txt
finish() { rc=$?; [[ -n "${sampler:-}" ]] && kill "$sampler" 2>/dev/null; printf '%s\n' "$rc" > exit_code.txt
  date -u +%FT%TZ > ended_at.txt; printf 'exited\n' > status.txt
  nvidia-smi -i "$gpu_index" --query-gpu=uuid,memory.free,utilization.gpu --format=csv,noheader > gpu_after.csv 2>&1; }
trap finish EXIT
( while true; do printf '%s\t%s\t%s\n' "$(date -u +%FT%TZ)" "$(cut -d' ' -f1-3 /proc/loadavg)" \
    "$(nvidia-smi -i "$gpu_index" --query-gpu=memory.free,utilization.gpu --format=csv,noheader,nounits)"; sleep 30; done ) > host_samples.tsv 2>&1 &
sampler=$!
export HF_HOME="$run_root/cache/hf" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TORCH_HOME="$run_root/cache/torch"
export TRITON_CACHE_DIR="$run_root/cache/triton" CUDA_CACHE_PATH="$run_root/cache/cuda" XDG_CACHE_HOME="$run_root/cache/xdg"
export MPLCONFIGDIR="$run_root/cache/mpl" TMPDIR="$run_root/tmp" PYTHONPYCACHEPREFIX="$run_root/cache/pycache"
export PYTHONPATH="$repo:$libero:$openvla" MUJOCO_GL=egl PYOPENGL_PLATFORM=egl MUJOCO_EGL_DEVICE_ID=$gpu_index
export CUDA_VISIBLE_DEVICES=$gpu_index WANDB_MODE=disabled OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false
mkdir -p "$HF_HOME" "$TORCH_HOME" "$TRITON_CACHE_DIR" "$CUDA_CACHE_PATH" "$XDG_CACHE_HOME" "$MPLCONFIGDIR" "$TMPDIR" "$PYTHONPYCACHEPREFIX"
sha256sum "$capture" "$0" "$repo/baselines/vla_cache/run_libero_subset_eval.py" \
  "$repo/georeuse/experiments/vla_cache_rollout_geometry.py" "$repo/georeuse/experiments/libero_correspondence.py" > source_sha256.txt
cases=("official 0.0" "full 0.03" "official 0.03" "georeuse 0.03" "full 0.05" "official 0.05" "georeuse 0.05")
i=0
for spec in "${cases[@]}"; do
  read -r label shift <<< "$spec"
  printf -v name 'case-%02d-%s-shift-%s' "$i" "$label" "$shift"
  d="$run_root/$name"; mkdir -p "$d/logs"
  cat /proc/loadavg > "$d/cpu_load_before.txt"
  ok=false
  for attempt in 1 2 3 4 5 6 7 8 9 10; do
    read -r uuid free util < <(nvidia-smi -i "$gpu_index" --query-gpu=uuid,memory.free,utilization.gpu --format=csv,noheader,nounits | tr -d ',')
    printf '%s uuid=%s free=%s util=%s\n' "$(date -u +%FT%TZ)" "$uuid" "$free" "$util" >> "$d/admission.txt"
    if [[ "$uuid" == "$gpu_uuid" ]] && (( free >= min_free )); then ok=true; break; fi
    sleep 3
  done
  [[ $ok == true ]] || { echo "admission failed before $name" | tee -a deferred.txt; exit 3; }
  mode=off; cache=true; temporal=cache-epoch
  [[ $label == full ]] && { cache=false; temporal=faithful-upstream; }
  [[ $label == georeuse ]] && mode=kv-transport-inline-filter-dynamic-wrist-risk
  date -u +%FT%TZ > "$d/started_at.txt"
  (cd "$openvla" && nice -n 10 "${pyrun[@]}" "$capture" --repo-root "$repo" --shift-m "$shift" \
    --shift-log "$d/shift.jsonl" \
    --openvla-oft-dir "$openvla" --pretrained-checkpoint "$ckpt" \
    --task-suite-name libero_spatial --task-ids 0,1,2,9 --num-trials-per-task 1 \
    --use-vla-cache "$cache" --seed 7 --local-log-dir "$d/logs" --run-id-note "$name" \
    --vla-cache-selection-trace-detail none --georeuse-cache-mode "$mode" \
    --kv-transport-start-layer 2 --kv-transport-trace-detail none \
    --temporal-frame-protocol "$temporal" \
    --vla-cache-geometry-trace "$d/geometry.jsonl" --vla-cache-geometry-trace-detail summary \
    --vla-cache-geometry-timing-trace-detail none) > "$d/stdout.log" 2>&1
  rc=$?; printf '%s\n' "$rc" > "$d/exit_code.txt"; date -u +%FT%TZ > "$d/ended_at.txt"
  printf '%s %s rc=%s\n' "$(date -u +%FT%TZ)" "$name" "$rc" >> progress.txt
  [[ $rc == 0 ]] || { echo "case $name failed rc=$rc" | tee -a failed.txt; exit 5; }
  i=$((i + 1))
done
exit 0
