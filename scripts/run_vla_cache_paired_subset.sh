#!/usr/bin/env bash
set -euo pipefail

project_root=${GEOREUSE_ROOT:-/rhome/satyam/projects/georeuse-vla}
task_ids=${1:-0,1,2}
seeds=${2:-7,13}
trials=${3:-1}
run_family=${GEOREUSE_VLA_CACHE_RUN_FAMILY:-stage0-openvla-vla-cache-paired-subset}
timestamp=$(date -u +%Y%m%dT%H%M%SZ)

case "$project_root" in
  /rhome/satyam/*) ;;
  *) echo "project_root must stay under /rhome/satyam" >&2; exit 2 ;;
esac

repo_root="$project_root/repo"
comparison_root="$project_root/runs/$run_family/tasks-${task_ids//,/+}-seeds-${seeds//,/+}-trials-${trials}-$timestamp"
mkdir -p "$comparison_root"

manifest="$comparison_root/paired_subset_manifest.jsonl"
echo "Paired subset root: $comparison_root"
echo "task_ids=$task_ids seeds=$seeds trials=$trials" | tee "$comparison_root/run_config.txt"

for seed in ${seeds//,/ }; do
  for mode in without-cache with-cache; do
    echo "=== running mode=$mode task_ids=$task_ids trials=$trials seed=$seed ===" | tee -a "$comparison_root/orchestrator.log"
    before=$(mktemp)
    after=$(mktemp)
    find "$project_root/runs/$run_family" -mindepth 1 -maxdepth 1 -type d | sort > "$before" || true
    GEOREUSE_VLA_CACHE_RUN_FAMILY="$run_family" "$repo_root/scripts/run_vla_cache_smoke.sh" "$mode" "$task_ids" "$trials" "$seed" \
      2>&1 | tee -a "$comparison_root/orchestrator.log"
    find "$project_root/runs/$run_family" -mindepth 1 -maxdepth 1 -type d | sort > "$after" || true
    run_dir=$(comm -13 "$before" "$after" | tail -n 1)
    rm -f "$before" "$after"
    if [[ -z "$run_dir" ]]; then
      echo "could not identify run directory for mode=$mode seed=$seed" >&2
      exit 1
    fi
    printf '{"mode":"%s","seed":%s,"task_ids":"%s","trials":%s,"run_dir":"%s"}\n' \
      "$mode" "$seed" "$task_ids" "$trials" "$run_dir" >> "$manifest"
  done
done

"$repo_root/scripts/summarize_vla_cache_subset.py" "$comparison_root"
echo "Paired subset complete: $comparison_root"
