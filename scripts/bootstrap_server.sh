#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 1 ]]; then
  echo "usage: $0 /absolute/server/project/root" >&2
  exit 2
fi

project_root=$1
case "$project_root" in
  /*) ;;
  *) echo "server project root must be absolute" >&2; exit 2 ;;
esac

if [[ "$project_root" == "/" || "$project_root" == "$HOME" ]]; then
  echo "refusing unsafe server project root: $project_root" >&2
  exit 2
fi

mkdir -p \
  "$project_root/repo" \
  "$project_root/data" \
  "$project_root/checkpoints" \
  "$project_root/runs" \
  "$project_root/artifacts" \
  "$project_root/logs" \
  "$project_root/envs" \
  "$project_root/third_party" \
  "$project_root/cache/huggingface" \
  "$project_root/cache/torch" \
  "$project_root/cache/triton" \
  "$project_root/tmp"

touch "$project_root/.georeuse-layout-v1"
echo "GeoReuse-VLA server layout ready at $project_root"

