#!/usr/bin/env bash
# Record rollout videos for the deck (owner request 2026-12-06T13:36Z: "Record the shift videos on gpu7").
# Engineering run, not certification. VLA-Cache arm, LIBERO-Spatial task 0, seed 7, one trial each:
#   no shift, 20 cm agentview translation, 10 deg agentview yaw (applied after query 1, persisting).
# Enforced before every case: GPU7 UUID, no compute occupants, util <= 5%, free >= 37000 MiB.
# If GPU7 is taken, recheck every 10 min until the deadline; never use another GPU or host.
# Usage: run_shift_record.sh <run_root> <deadline_epoch>
set -uo pipefail
run_root=${1:?}; deadline=${2:?}
P=/rhome/satyam/projects/georeuse-vla
repo="$P/repo"; openvla="$P/third_party/vla-cache_a4909880573868dee2769343d52e793c0341678b/src/openvla-oft"
libero="$P/third_party/LIBERO_archive_8f1084e3132a39270c3a13ebe37270a43ece2a01"
gpu_index=7; gpu_uuid=GPU-7fac5eff-4b6c-c028-baef-3f961174a564; min_free=37000
sweep="$P/runs/shift-sweep-62gpu7-20261205T1400Z"
[[ "$run_root" == "$P/runs/"* && -d "$run_root" ]] || exit 2
cd "$run_root" || exit 2
export MAMBA_ROOT_PREFIX="$P/envs/micromamba" LIBERO_CONFIG_PATH="$P/.libero"
pyrun=("$P/envs/bin/micromamba" run --root-prefix "$MAMBA_ROOT_PREFIX" -p "$P/envs/micromamba/envs/openvla-oft-vla-cache" python3.10)
[[ -f "$P/envs/glvnd/egl_vendor.d/10_nvidia.json" ]] && export __EGL_VENDOR_LIBRARY_FILENAMES="$P/envs/glvnd/egl_vendor.d/10_nvidia.json"
capture="$run_root/overlay/run_libero_shift_capture.py"
printf 'waiting\n' > status.txt; printf '%s\n' "$$" > supervisor.pid
date -u +%FT%TZ > created_at.txt; hostname > host.txt
finish() { rc=$?; printf '%s\n' "$rc" > exit_code.txt; date -u +%FT%TZ > ended_at.txt; printf 'exited\n' > status.txt; }
trap finish EXIT

gpu_free() {
  local uuid free util occ
  read -r uuid free util < <(nvidia-smi -i "$gpu_index" --query-gpu=uuid,memory.free,utilization.gpu --format=csv,noheader,nounits | tr -d ',')
  occ=$(nvidia-smi --query-compute-apps=gpu_uuid,pid --format=csv,noheader,nounits | awk -F ', ' -v u="$gpu_uuid" '$1 == u { print $2 }')
  printf '%s uuid=%s free=%s util=%s occupants=[%s] load=%s\n' "$(date -u +%FT%TZ)" "$uuid" "$free" "$util" \
    "$(echo $occ)" "$(cut -d' ' -f1-3 /proc/loadavg)" >> "$1"
  [[ "$uuid" == "$gpu_uuid" && -z "$occ" ]] && (( free >= min_free && util <= 5 ))
}
admit() {
  local a
  while true; do
    for a in 1 2 3 4 5 6 7 8 9 10; do gpu_free "$1" && return 0; sleep 3; done
    (( $(date +%s) + 600 > deadline )) && return 1
    printf 'waiting\n' > status.txt; sleep 600
  done
}

ck="$sweep/private-checkpoint/openvla-7b-oft-finetuned-libero-spatial"
(cd "$ck" && sha256sum --quiet -c "$sweep/checkpoint_private_json_sha256.txt") > checkpoint_verify.txt 2>&1 \
  || { echo "sweep checkpoint copy failed verification" >> checkpoint_verify.txt; exit 4; }
echo "verified $ck" >> checkpoint_verify.txt

export HF_HOME="$run_root/cache/hf" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TORCH_HOME="$run_root/cache/torch"
export TRITON_CACHE_DIR="$run_root/cache/triton" CUDA_CACHE_PATH="$run_root/cache/cuda" XDG_CACHE_HOME="$run_root/cache/xdg"
export MPLCONFIGDIR="$run_root/cache/mpl" TMPDIR="$run_root/tmp" PYTHONPYCACHEPREFIX="$run_root/cache/pycache"
export PYTHONPATH="$repo:$libero:$openvla" MUJOCO_GL=egl PYOPENGL_PLATFORM=egl MUJOCO_EGL_DEVICE_ID=$gpu_index
export CUDA_VISIBLE_DEVICES=$gpu_index WANDB_MODE=disabled OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false
mkdir -p "$HF_HOME" "$TORCH_HOME" "$TRITON_CACHE_DIR" "$CUDA_CACHE_PATH" "$XDG_CACHE_HOME" "$MPLCONFIGDIR" "$TMPDIR" "$PYTHONPYCACHEPREFIX"
sha256sum "$capture" "$0" "$repo/baselines/vla_cache/run_libero_subset_eval.py" > source_sha256.txt

i=0
for spec in "shift 0.0" "shift 0.20" "yaw 10"; do
  read -r kind value <<< "$spec"
  printf -v name 'case-%02d-%s-%s' "$i" "$kind" "$value"
  d="$run_root/$name"; mkdir -p "$d/logs" "$d/videos"
  admit "$d/admission.txt" || { echo "GPU7 not admissible before $name" | tee -a deferred.txt; exit 3; }
  printf 'running\n' > status.txt
  shift_m=0.0; yaw=0.0
  [[ $kind == shift ]] && shift_m=$value
  [[ $kind == yaw ]] && yaw=$value
  date -u +%FT%TZ > "$d/started_at.txt"
  (cd "$openvla" && nice -n 10 "${pyrun[@]}" "$capture" --repo-root "$repo" --shift-m "$shift_m" --yaw-deg "$yaw" \
    --shift-log "$d/shift.jsonl" --query-timing-path "$d/query_timing.jsonl" \
    --openvla-oft-dir "$openvla" --pretrained-checkpoint "$ck" \
    --task-suite-name libero_spatial --task-ids 0 --num-trials-per-task 1 \
    --use-vla-cache true --seed 7 --local-log-dir "$d/logs" --run-id-note "$name" \
    --save-rollout-videos --frames-dir "$d/videos" \
    --vla-cache-selection-trace-detail none --georeuse-cache-mode off \
    --kv-transport-start-layer 2 --kv-transport-trace-detail none \
    --temporal-frame-protocol cache-epoch \
    --vla-cache-geometry-trace "$d/geometry.jsonl" --vla-cache-geometry-trace-detail summary \
    --vla-cache-geometry-timing-trace-detail none) > "$d/stdout.log" 2>&1
  rc=$?; printf '%s\n' "$rc" > "$d/exit_code.txt"; date -u +%FT%TZ > "$d/ended_at.txt"
  # Upstream writes videos under $openvla/rollouts/; move this case's videos into the case.
  grep -o 'Saved rollout MP4 at path .*\.mp4' "$d/stdout.log" | sed 's/^Saved rollout MP4 at path //' | while read -r v; do
    src="$openvla/${v#./}"; [[ -f "$src" ]] && mv "$src" "$d/videos/"; done
  printf '%s %s rc=%s\n' "$(date -u +%FT%TZ)" "$name" "$rc" >> progress.txt
  [[ $rc == 0 ]] || echo "case $name failed rc=$rc (continuing)" | tee -a failed.txt
  i=$((i + 1))
done
exit 0
