#!/usr/bin/env bash
set -u

project_root=${1:-}

echo "hostname=$(hostname)"
echo "user=$(id -un)"
echo "kernel=$(uname -srmo)"
echo "project_root=$project_root"
echo "python=$(command -v python3 || true)"
python3 --version 2>&1 || true
echo "conda=$(command -v conda || true)"
echo "micromamba=$(command -v micromamba || true)"
echo "uv=$(command -v uv || true)"
echo "sbatch=$(command -v sbatch || true)"
echo "qsub=$(command -v qsub || true)"
echo "bsub=$(command -v bsub || true)"
echo "docker=$(command -v docker || true)"
echo "apptainer=$(command -v apptainer || true)"
echo "singularity=$(command -v singularity || true)"

if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv,noheader
else
  echo "nvidia-smi=missing"
fi

if [[ -n "$project_root" && -d "$project_root" ]]; then
  df -h "$project_root"
  du -sh "$project_root" 2>/dev/null || true
fi

repo_doctor="$project_root/repo/scripts/doctor.py"
if [[ -n "$project_root" && -f "$repo_doctor" ]] && command -v python3 >/dev/null 2>&1; then
  python3 "$repo_doctor" \
    --workspace "$project_root/repo" \
    --output "$project_root/artifacts/server-doctor.json"
fi
