#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 2 || $# -gt 3 ]]; then
  echo "usage: $0 <ssh-host> /absolute/server/project/root [--dry-run]" >&2
  exit 2
fi

remote_host=$1
remote_root=$2
dry_run=${3:-}

case "$remote_root" in
  /*) ;;
  *) echo "remote project root must be absolute" >&2; exit 2 ;;
esac

rsync_args=(-az --itemize-changes)
if [[ "$dry_run" == "--dry-run" ]]; then
  rsync_args+=(--dry-run)
elif [[ -n "$dry_run" ]]; then
  echo "unknown option: $dry_run" >&2
  exit 2
fi

rsync "${rsync_args[@]}" \
  --exclude '.git/' \
  --exclude '.env*' \
  --exclude 'infra/server.env' \
  --exclude '__pycache__/' \
  --exclude '.pytest_cache/' \
  --exclude '.mypy_cache/' \
  --exclude '.ruff_cache/' \
  --exclude 'artifacts/***' \
  --exclude 'checkpoints/***' \
  --exclude 'data/***' \
  --exclude 'logs/***' \
  --exclude 'runs/***' \
  --exclude 'third_party/repos/***' \
  ./ "$remote_host:$remote_root/repo/"
