#!/usr/bin/env bash
set -euo pipefail

# Install a local SSH public key on the lab hosts so future read-only
# inventories and approved runs can use key-based SSH. This script never stores
# passwords; ssh-copy-id prompts interactively when a host needs one.

REMOTE_USER=${REMOTE_USER:-satyam}
REMOTE_PORT=${REMOTE_PORT:-22}
KEY_PUB=${KEY_PUB:-"$HOME/.ssh/mlxp_satyam.pub"}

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

if [[ ! -f "$KEY_PUB" ]]; then
  printf 'Missing public key: %s\n' "$KEY_PUB" >&2
  printf 'Set KEY_PUB=/path/to/key.pub or create a key first.\n' >&2
  exit 1
fi

printf 'Remote user: %s\n' "$REMOTE_USER"
printf 'Remote port: %s\n' "$REMOTE_PORT"
printf 'Public key:  %s\n' "$KEY_PUB"
printf '\nThis will call ssh-copy-id for hosts that do not already accept the key.\n'
printf 'Type the host password when SSH prompts. The password is not saved.\n\n'

for host in "${HOSTS[@]}"; do
  target="${REMOTE_USER}@${host}"
  printf '\n===== %s =====\n' "$target"

  if ssh -o BatchMode=yes -o ConnectTimeout=5 -o StrictHostKeyChecking=accept-new \
      -p "$REMOTE_PORT" "$target" 'printf "KEY_OK %s %s\n" "$(hostname)" "$(whoami)"' ; then
    printf 'Already authorized: %s\n' "$target"
    continue
  fi

  printf 'Installing key on %s\n' "$target"
  ssh-copy-id -f -i "$KEY_PUB" -p "$REMOTE_PORT" \
    -o StrictHostKeyChecking=accept-new "$target"

  printf 'Verifying %s\n' "$target"
  ssh -o BatchMode=yes -o ConnectTimeout=5 -o StrictHostKeyChecking=accept-new \
    -p "$REMOTE_PORT" "$target" 'printf "KEY_OK %s %s\n" "$(hostname)" "$(whoami)"'
done

printf '\nAuthorization pass complete.\n'
