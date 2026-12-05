#!/usr/bin/env bash
set -euo pipefail

root=/rhome/satyam/projects/georeuse-vla
run=${GEOREUSE_DIAGNOSTIC_RUN_ROOT:?Use a new decoder diagnostic root}
gpu=${CUDA_VISIBLE_DEVICES:?Select a freshly inventoried idle GPU}
[[ "$run" == "$root/runs/stage1-decoder-boundary-20261004-"* ]] || exit 2
[[ "$run" != *".."* && "$run" != *"//"* ]] || exit 2
[[ "$gpu" =~ ^[0-9]+$ ]] || exit 2
[[ "${1:-}" == --dry-run || "${1:-}" == --approved ]] || exit 2
if [[ "${1:-}" == --approved ]]; then
  # Require time for the original rollout and isolated prefix replay, not training.
  (( $(date -u +%s) < $(date -u -d '2026-10-04 10:00:33 UTC' +%s) )) || exit 3
  [[ ! -e "$run" && -w "$root/repo" ]] || exit 3
fi
export GEOREUSE_VISION_BOUNDARY_TRACE=true GEOREUSE_FRAME_COHERENCE_TRACE=true
export GEOREUSE_SENSOR_ORIGIN_TRACE=true GEOREUSE_DECODER_BOUNDARY_TRACE=true
exec bash "$root/repo/scripts/run_stage1_cache_slot_diagnostic.sh" "$1"
