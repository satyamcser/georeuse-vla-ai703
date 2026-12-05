#!/usr/bin/env bash
set -euo pipefail

repo_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
server_env="$repo_root/infra/server.env"

if [[ ! -f "$server_env" ]]; then
  echo "missing $server_env; copy infra/server.env.example and set the server values" >&2
  exit 2
fi

# shellcheck disable=SC1090
source "$server_env"

: "${GEOREUSE_REMOTE_HOST:?missing GEOREUSE_REMOTE_HOST}"
: "${GEOREUSE_REMOTE_PORT:?missing GEOREUSE_REMOTE_PORT}"
: "${GEOREUSE_REMOTE_ROOT:?missing GEOREUSE_REMOTE_ROOT}"

case "$GEOREUSE_REMOTE_ROOT" in
  /rhome/satyam/*) ;;
  *) echo "remote root must stay below /rhome/satyam" >&2; exit 2 ;;
esac

control_path="/tmp/georeuse-ssh-${UID}-%C"
ssh_options=(
  -p "$GEOREUSE_REMOTE_PORT"
  -o ControlMaster=auto
  -o ControlPath="$control_path"
  -o ControlPersist=30m
)

close_master() {
  ssh "${ssh_options[@]}" -O exit "$GEOREUSE_REMOTE_HOST" >/dev/null 2>&1 || true
}
trap close_master EXIT

echo "Opening temporary SSH control connection. Enter the password in this terminal prompt."
ssh "${ssh_options[@]}" -MNf "$GEOREUSE_REMOTE_HOST"

ssh "${ssh_options[@]}" "$GEOREUSE_REMOTE_HOST" \
  "bash -s -- '$GEOREUSE_REMOTE_ROOT'" < "$repo_root/scripts/bootstrap_server.sh"

rsync_ssh="ssh -p $GEOREUSE_REMOTE_PORT -o ControlMaster=auto -o ControlPath=$control_path -o ControlPersist=30m"
rsync -az --itemize-changes \
  -e "$rsync_ssh" \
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
  "$repo_root/" "$GEOREUSE_REMOTE_HOST:$GEOREUSE_REMOTE_ROOT/repo/"

ssh "${ssh_options[@]}" "$GEOREUSE_REMOTE_HOST" \
  "'$GEOREUSE_REMOTE_ROOT/repo/scripts/server_doctor.sh' '$GEOREUSE_REMOTE_ROOT'" \
  | tee "$repo_root/artifacts/server-doctor.txt"

mkdir -p "$repo_root/artifacts/server"
rsync -az --itemize-changes \
  -e "$rsync_ssh" \
  "$GEOREUSE_REMOTE_HOST:$GEOREUSE_REMOTE_ROOT/artifacts/server-doctor.json" \
  "$repo_root/artifacts/server/server-doctor.json"

echo "GPU server workspace ready at $GEOREUSE_REMOTE_HOST:$GEOREUSE_REMOTE_ROOT"
