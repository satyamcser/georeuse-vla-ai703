#!/usr/bin/env bash
set -euo pipefail

remote_host=${REMOTE_HOST:-satyam@143.248.201.80}
ssh_identity_file=${SSH_IDENTITY_FILE:-/home/satyam/.ssh/mlxp_satyam}
remote_repo=/rhome/satyam/projects/georeuse-vla/repo
remote_runs_root=/rhome/satyam/projects/georeuse-vla/runs
run_name=${1:-stage1-3090-memory-fit-probe-20261002}

if [[ "$run_name" == /* || "$run_name" == *".."* || "$run_name" == *"/"* ]]; then
  printf 'usage: %s [run-directory-name-under-%s]\n' "$0" "$remote_runs_root" >&2
  exit 2
fi

ssh_args=()
if [[ -n "$ssh_identity_file" ]]; then
  ssh_args+=(-i "$ssh_identity_file" -o IdentitiesOnly=yes -o IdentityAgent=none)
fi
ssh_args+=(-o BatchMode=yes -o ConnectTimeout=6)

mkdir -p artifacts/server
analysis_path=artifacts/server/latest_stage1_probe_window.txt
ssh() {
  command ssh -i "$ssh_identity_file" -o IdentitiesOnly=yes -o IdentityAgent=none "$@"
}
export -f ssh
export ssh_identity_file

bash scripts/inventory_lab_hosts.sh |
  python scripts/select_lab_gpu_window.py |
  tee "$analysis_path"

if ! grep -q '^PROBE_OK 143[.]248[.]201[.]80 GPU 0 ' "$analysis_path"; then
  printf 'Probe launch deferred; no clean .80 GPU-0 window.\n' >&2
  exit 3
fi

printf 'Launching approved short memory-fit probe on %s GPU 0.\n' "$remote_host"
ssh "$remote_host" \
  "cd '$remote_repo' && CUDA_VISIBLE_DEVICES=0 GEOREUSE_PAIRED_RUN_ROOT='$remote_runs_root/$run_name' bash scripts/run_stage1_paired_profile.sh --probe-approved"

SSH_IDENTITY_FILE="$ssh_identity_file" REMOTE_HOST="$remote_host" \
  scripts/report_stage1_memory_probe.sh "$run_name"
