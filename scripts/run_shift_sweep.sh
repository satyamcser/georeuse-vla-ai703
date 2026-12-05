#!/usr/bin/env bash
# Camera-shift size sweep on .62 GPU7 (owner approval 2026-12-05T13:43Z, "automate all").
# Engineering run, not certification. The owner's earlier waiver of the 75% host-load rule
# and Stage 1 gates 4/6/8 applies; load is recorded, not enforced.
# Enforced before every case: GPU7 UUID, no compute occupants, util <= 5%, free >= 37000 MiB.
# If GPU7 is taken, recheck every 20 min; never use another GPU or host.
#
# Usage: run_shift_sweep.sh <run_root> <first_start_deadline_epoch> <last_case_start_epoch>
# Conditions: agentview translated along world x by 0/3/5/10/20 cm, or yawed 10 deg,
# once after query 1 and persisting. Arms full / official VLA-Cache / GeoReuse.
# Tasks 0,1,2,9; seeds 7,11,13; one trial per task.
set -uo pipefail
run_root=${1:?}; start_deadline=${2:?}; last_start=${3:?}
P=/rhome/satyam/projects/georeuse-vla
repo="$P/repo"; openvla="$P/third_party/vla-cache_a4909880573868dee2769343d52e793c0341678b/src/openvla-oft"
libero="$P/third_party/LIBERO_archive_8f1084e3132a39270c3a13ebe37270a43ece2a01"
gpu_index=7; gpu_uuid=GPU-7fac5eff-4b6c-c028-baef-3f961174a564; min_free=37000
taskc="$P/runs/taskc-matched3-62gpu7-20261205T080931Z"
[[ "$run_root" == "$P/runs/"* && -d "$run_root" ]] || exit 2
cd "$run_root" || exit 2
export MAMBA_ROOT_PREFIX="$P/envs/micromamba" LIBERO_CONFIG_PATH="$P/.libero"
pyrun=("$P/envs/bin/micromamba" run --root-prefix "$MAMBA_ROOT_PREFIX" -p "$P/envs/micromamba/envs/openvla-oft-vla-cache" python3.10)
[[ -f "$P/envs/glvnd/egl_vendor.d/10_nvidia.json" ]] && export __EGL_VENDOR_LIBRARY_FILENAMES="$P/envs/glvnd/egl_vendor.d/10_nvidia.json"
capture="$run_root/overlay/run_libero_shift_capture.py"

printf 'waiting\n' > status.txt; printf '%s\n' "$$" > supervisor.pid
date -u +%FT%TZ > created_at.txt; hostname > host.txt; nproc > cpu_cores.txt
cat > waiver.txt <<'EOF'
Owner message 2026-12-05T07:58:27Z waived the 75% host-load rule and Stage 1 gates 4, 6, 8 for .62 GPU7.
Owner message 2026-12-05T13:43:36Z: "automate all one after another etc, so i have all of them by tmr morning".
Still enforced per case: GPU UUID, no compute occupants, util <= 5%, free >= 37000 MiB.
Label: engineering run, not certification.
EOF
sampler=
finish() { rc=$?; [[ -n "$sampler" ]] && kill "$sampler" 2>/dev/null
  nvidia-smi --query-compute-apps=gpu_uuid,pid --format=csv,noheader > gpu_apps_after.txt 2>&1
  nvidia-smi -i "$gpu_index" --query-gpu=uuid,memory.free,utilization.gpu --format=csv,noheader > gpu_after.csv 2>&1
  printf '%s\n' "$rc" > exit_code.txt; date -u +%FT%TZ > ended_at.txt; printf 'exited\n' > status.txt; }
trap finish EXIT

gpu_free() {  # writes one admission line to $1; returns 0 when GPU7 is admissible
  local uuid free util occ
  read -r uuid free util < <(nvidia-smi -i "$gpu_index" --query-gpu=uuid,memory.free,utilization.gpu --format=csv,noheader,nounits | tr -d ',')
  occ=$(nvidia-smi --query-compute-apps=gpu_uuid,pid --format=csv,noheader,nounits | awk -F ', ' -v u="$gpu_uuid" '$1 == u { print $2 }')
  printf '%s uuid=%s free=%s util=%s occupants=[%s] load=%s\n' "$(date -u +%FT%TZ)" "$uuid" "$free" "$util" \
    "$(echo $occ)" "$(cut -d' ' -f1-3 /proc/loadavg)" >> "$1"
  [[ "$uuid" == "$gpu_uuid" && -z "$occ" ]] && (( free >= min_free && util <= 5 ))
}
admit() {  # $1 log, $2 deadline epoch: quick retries, then every 20 min until the deadline
  local a
  while true; do
    for a in 1 2 3 4 5 6 7 8 9 10; do gpu_free "$1" && return 0; sleep 3; done
    (( $(date +%s) + 1200 > $2 )) && return 1
    printf 'waiting\n' > status.txt; sleep 1200
  done
}

admit gate_admission.txt "$start_deadline" || { echo "GPU7 not free by start deadline; gave up" | tee -a deferred.txt; exit 3; }
printf 'running\n' > status.txt; date -u +%FT%TZ > started_at.txt
# 6 h hard cap on the run itself: no case starts later than 6 h - 10 min after admission.
cap=$(( $(date +%s) + 6*3600 - 600 )); (( cap < last_start )) && last_start=$cap
printf 'last_start_epoch=%s\n' "$last_start" > schedule.txt

# Checkpoint: reuse the Task C private copy only if its recorded hashes and sizes still verify.
ck="$taskc/private-checkpoint/openvla-7b-oft-finetuned-libero-spatial"
if (cd "$ck" && sha256sum --quiet -c "$taskc/checkpoint_private_json_sha256.txt") > checkpoint_verify.txt 2>&1 \
   && (cd "$ck" && find . -type f -printf '%s %p\n' | LC_ALL=C sort) | cmp -s - "$taskc/checkpoint_private_sizes.txt"; then
  echo "reused $ck (json sha256 and full size listing verified)" >> checkpoint_verify.txt
else
  echo "Task C copy failed verification; making a fresh copy" >> checkpoint_verify.txt
  src="$openvla/checkpoints/openvla-7b-oft-finetuned-libero-spatial"; ck="$run_root/private-checkpoint/openvla-7b-oft-finetuned-libero-spatial"
  mkdir -p "$ck"; rsync -a --exclude 'config.json.back.*' "$src"/ "$ck"/ || exit 4
  diff <(cd "$src" && find . -type f ! -name 'config.json.back.*' -printf '%s %p\n' | LC_ALL=C sort) \
       <(cd "$ck" && find . -type f -printf '%s %p\n' | LC_ALL=C sort) >> checkpoint_verify.txt || exit 4
  sha256sum "$ck"/*.json > checkpoint_private_json_sha256.txt
fi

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
  "$repo/georeuse/experiments/vla_cache_rollout_geometry.py" "$repo/georeuse/experiments/libero_correspondence.py" \
  "$repo/georeuse/experiments/temporal_frame_protocol.py" > source_sha256.txt

conditions=("shift 0.0" "shift 0.03" "shift 0.05" "shift 0.10" "shift 0.20" "yaw 10")
declare -A order=([7]="full official georeuse" [11]="official georeuse full" [13]="georeuse full official")
i=0
for seed in 7 11 13; do
  for cond in "${conditions[@]}"; do
    read -r kind value <<< "$cond"
    for arm in ${order[$seed]}; do
      printf -v name 'case-%02d-s%s-%s-%s-%s' "$i" "$seed" "$kind" "$value" "$arm"
      d="$run_root/$name"; mkdir -p "$d/logs"
      cat /proc/loadavg > "$d/cpu_load_before.txt"
      if (( $(date +%s) > last_start )); then echo "last-start time reached before $name" | tee -a deferred.txt; exit 6; fi
      admit "$d/admission.txt" "$last_start" || { echo "GPU7 not admissible before $name" | tee -a deferred.txt; exit 3; }
      mode=off; cache=true; temporal=cache-epoch
      [[ $arm == full ]] && { cache=false; temporal=faithful-upstream; }
      [[ $arm == georeuse ]] && mode=kv-transport-inline-filter-dynamic-wrist-risk
      shift_m=0.0; yaw=0.0
      [[ $kind == shift ]] && shift_m=$value
      [[ $kind == yaw ]] && yaw=$value
      date -u +%FT%TZ > "$d/started_at.txt"
      (cd "$openvla" && nice -n 10 "${pyrun[@]}" "$capture" --repo-root "$repo" --shift-m "$shift_m" --yaw-deg "$yaw" \
        --shift-log "$d/shift.jsonl" --query-timing-path "$d/query_timing.jsonl" \
        --openvla-oft-dir "$openvla" --pretrained-checkpoint "$ck" \
        --task-suite-name libero_spatial --task-ids 0,1,2,9 --num-trials-per-task 1 \
        --use-vla-cache "$cache" --seed "$seed" --local-log-dir "$d/logs" --run-id-note "$name" \
        --vla-cache-selection-trace-detail none --georeuse-cache-mode "$mode" \
        --kv-transport-start-layer 2 --kv-transport-trace-detail none \
        --temporal-frame-protocol "$temporal" \
        --vla-cache-geometry-trace "$d/geometry.jsonl" --vla-cache-geometry-trace-detail summary \
        --vla-cache-geometry-timing-trace-detail none) > "$d/stdout.log" 2>&1
      rc=$?; printf '%s\n' "$rc" > "$d/exit_code.txt"; date -u +%FT%TZ > "$d/ended_at.txt"
      printf '%s %s rc=%s\n' "$(date -u +%FT%TZ)" "$name" "$rc" >> progress.txt
      [[ $rc == 0 ]] || echo "case $name failed rc=$rc (continuing)" | tee -a failed.txt
      i=$((i + 1))
    done
  done
done
exit 0
