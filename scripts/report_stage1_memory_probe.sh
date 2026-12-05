#!/usr/bin/env bash
set -euo pipefail

remote_host=${REMOTE_HOST:-satyam@143.248.201.80}
ssh_identity_file=${SSH_IDENTITY_FILE:-/home/satyam/.ssh/mlxp_satyam}
python_bin=${PYTHON:-python}
remote_runs_root=/rhome/satyam/projects/georeuse-vla/runs
run_name=${1:-stage1-3090-memory-fit-probe-20261002}

if [[ "$run_name" == /* || "$run_name" == *".."* || "$run_name" == *"/"* ]]; then
  printf 'usage: %s [run-directory-name-under-%s]\n' "$0" "$remote_runs_root" >&2
  exit 2
fi

local_root=artifacts/remote/$run_name
report_stem=analysis/${run_name}_report
ssh_args=()
if [[ -n "$ssh_identity_file" ]]; then
  ssh_args+=(-i "$ssh_identity_file" -o IdentitiesOnly=yes -o IdentityAgent=none)
fi
ssh_args+=(-o BatchMode=yes -o ConnectTimeout=6)

mkdir -p "$local_root"
rsync -az --itemize-changes -e "ssh ${ssh_args[*]}" \
  "$remote_host:$remote_runs_root/$run_name/" \
  "$local_root/"

"$python_bin" analysis/stage1_memory_probe_report.py \
  --run-root "$local_root" \
  --output-stem "$report_stem"

printf 'Mirrored: %s\n' "$local_root"
printf 'Report:   %s.md\n' "$report_stem"
