#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 3 ]]; then
  echo "usage: $0 <ssh-host> /absolute/server/project/root <run-or-artifact-subpath>" >&2
  exit 2
fi

remote_host=$1
remote_root=$2
result_path=$3

case "$remote_root" in
  /*) ;;
  *) echo "remote project root must be absolute" >&2; exit 2 ;;
esac

if [[ "$result_path" == /* || "$result_path" == *".."* ]]; then
  echo "result subpath must be relative and may not contain '..'" >&2
  exit 2
fi

mkdir -p "artifacts/remote/$result_path"
rsync -az --itemize-changes \
  "$remote_host:$remote_root/$result_path/" \
  "artifacts/remote/$result_path/"

