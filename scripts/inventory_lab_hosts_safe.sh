#!/usr/bin/env bash
set -uo pipefail

# The excluded .66 host is deliberately absent; authentication never prompts.
key=${GEOREUSE_SSH_KEY:-/home/satyam/.ssh/mlxp_satyam}
for host in 81 79 68 80 82 28 62; do
  printf '\n===== satyam@143.248.201.%s =====\n' "$host"
  timeout 20 ssh -i "$key" -o IdentitiesOnly=yes -o IdentityAgent=none \
    -o BatchMode=yes -o ConnectTimeout=6 -o StrictHostKeyChecking=yes \
    -o UpdateHostKeys=no "satyam@143.248.201.$host" '
      printf "HOST "; hostname
      printf "USER "; whoami
      printf "CPU_CORES "; env -u OMP_NUM_THREADS -u OMP_THREAD_LIMIT nproc
      printf "LOAD "; cat /proc/loadavg
      if test -w /rhome/satyam/projects/georeuse-vla/repo; then
        printf "PROJECT_WRITABLE\n"
      else
        printf "PROJECT_NOT_WRITABLE\n"
      fi
      printf "GPU_TABLE\n"
      nvidia-smi --query-gpu=index,uuid,name,memory.total,memory.free,utilization.gpu --format=csv,noheader,nounits
      printf "GPU_PROCESSES\n"
      nvidia-smi --query-compute-apps=gpu_uuid,pid,process_name,used_memory --format=csv,noheader,nounits
    ' || printf 'SSH_FAILED 143.248.201.%s\n' "$host"
done
