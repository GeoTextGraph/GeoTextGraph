#!/usr/bin/env bash
#
# Open an SSH session on the PCSS Eagle login host, or run one command there.
#
#   bash scripts/connect_to_cluster.sh                  # interactive shell
#   bash scripts/connect_to_cluster.sh squeue --me      # run a command
#
# Reads USERNAME and CLUSTER_ADDRESS, and optionally SSH_KEY_FILE, SSH_KEY and
# CLUSTER_IP, from .env.test, or from .env when there is no .env.test.
# See .agents/skills/pcss-cluster/SKILL.md.
set -euo pipefail

# Resolve the repo root (this script lives in <root>/scripts) so the env file is
# found no matter where the script is invoked from.
script_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
root_dir=$(cd "$script_dir/.." && pwd)

env_file="$root_dir/.env.test"
[[ -f "$env_file" ]] || env_file="$root_dir/.env"
if [[ ! -f "$env_file" ]]; then
  echo "error: neither .env.test nor .env found in $root_dir" >&2
  exit 1
fi

# Load the env file, stripping any CR so Windows-edited files work too.
set -a
# The ignored dotenv path is resolved above and intentionally dynamic.
# shellcheck disable=SC1090
. <(tr -d '\r' < "$env_file")
set +a

: "${USERNAME:?USERNAME is not set in $env_file}"
: "${CLUSTER_ADDRESS:?CLUSTER_ADDRESS is not set in $env_file}"

# On Windows, Git Bash's own ssh cannot reach the Windows ssh-agent service, so
# a passphrase-protected key unlocked there fails with "Permission denied" even
# though the server accepts the key. Windows' OpenSSH can reach it.
ssh_bin=ssh
windows=false
case "$(uname -s)" in
  MINGW* | MSYS* | CYGWIN*)
    windows_ssh="${SYSTEMROOT:-C:\\Windows}\\System32\\OpenSSH\\ssh.exe"
    if [[ -x "$(cygpath -u "$windows_ssh")" ]]; then
      ssh_bin=$(cygpath -u "$windows_ssh")
      windows=true
    fi
    ;;
esac

# Paths handed to Windows' ssh must be Windows paths.
ssh_path() {
  if [[ $windows == true ]]; then cygpath -w "$1"; else printf '%s\n' "$1"; fi
}

ssh_options=(-o ServerAliveInterval=60)

# The key: SSH_KEY_FILE (a path), else SSH_KEY (the key's contents), else
# ssh-agent and the default keys. A key still unlocks from ssh-agent when it
# holds the same key, so a passphrase is asked for only when it does not.
if [[ -n ${SSH_KEY_FILE:-} ]]; then
  key_file=${SSH_KEY_FILE/#\~/$HOME}
  if [[ ! -f "$key_file" ]]; then
    echo "error: SSH_KEY_FILE $SSH_KEY_FILE does not exist" >&2
    exit 1
  fi
  ssh_options+=(-i "$(ssh_path "$key_file")" -o IdentitiesOnly=yes)
elif [[ -n ${SSH_KEY:-} ]]; then
  key=$(mktemp)
  trap 'rm -f "$key"' EXIT
  chmod 600 "$key"
  printf '%s\n' "$SSH_KEY" > "$key"
  ssh_options+=(-i "$(ssh_path "$key")" -o IdentitiesOnly=yes)
fi

# Some networks' name servers do not know the login host. CLUSTER_IP is used
# only then; the host key is still checked against CLUSTER_ADDRESS.
if [[ -n ${CLUSTER_IP:-} ]] && ! getent hosts "$CLUSTER_ADDRESS" >/dev/null; then
  echo "$CLUSTER_ADDRESS does not resolve here; connecting to $CLUSTER_IP" >&2
  ssh_options+=(-o "HostName=$CLUSTER_IP" -o "HostKeyAlias=$CLUSTER_ADDRESS")
fi

# Not exec: the EXIT trap must still remove the temporary key file.
"$ssh_bin" "${ssh_options[@]}" "$USERNAME@$CLUSTER_ADDRESS" "$@"
