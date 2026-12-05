#!/usr/bin/env bash
set -euo pipefail

# Read-only GPU/CPU/project inventory for the lab hosts. Uses BatchMode so it
# never blocks for passwords; run scripts/authorize_lab_hosts.sh first.

REMOTE_USER=${REMOTE_USER:-satyam}
REMOTE_PORT=${REMOTE_PORT:-22}

HOSTS=(
  143.248.201.81
  143.248.201.79
  143.248.201.68
  143.248.201.80
  143.248.201.82
  143.248.201.28
  143.248.201.62
  143.248.201.66
)

for host in "${HOSTS[@]}"; do
  target="${REMOTE_USER}@${host}"
  printf '\n===== %s =====\n' "$target"
  timeout 25 ssh -o BatchMode=yes -o ConnectTimeout=6 \
    -o ServerAliveInterval=5 -o ServerAliveCountMax=2 -o StrictHostKeyChecking=accept-new \
    -p "$REMOTE_PORT" "$target" '
      set -e
      printf "HOST %s\n" "$(hostname)"
      printf "USER %s\n" "$(whoami)"
      printf "CPU_CORES %s\n" "$(nproc 2>/dev/null || echo unknown)"
      printf "LOAD "
      cat /proc/loadavg 2>/dev/null || true
      printf "PROJECT "
      if [[ -d /rhome/satyam/projects/georeuse-vla/repo ]]; then
        if [[ -w /rhome/satyam/projects/georeuse-vla/repo ]]; then
          echo PROJECT_OK_WRITABLE
        else
          echo PROJECT_OK_READONLY
        fi
      else
        echo PROJECT_MISSING
      fi
      printf "RHOME "
      df -h /rhome 2>/dev/null | tail -1 || true
      printf "GPU_TABLE\n"
      nvidia-smi --query-gpu=index,uuid,name,memory.total,memory.used,memory.free,utilization.gpu,temperature.gpu --format=csv,noheader,nounits 2>/dev/null || echo NO_NVIDIA_SMI
      printf "GPU_PROCESSES\n"
      nvidia-smi --query-compute-apps=gpu_uuid,pid,process_name,used_memory --format=csv,noheader,nounits 2>/dev/null || true
    ' || printf 'SSH_FAILED %s\n' "$target"
done
