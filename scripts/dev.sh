#!/usr/bin/env bash
set -euo pipefail

if [[ ${1:-} == --help ]]; then
  echo 'Usage: bash scripts/dev.sh [--headless]'
  echo 'Addresses: RUNE_MASTER_HOST, RUNE_MASTER_PORT, RUNE_WORKER_HOST, RUNE_WORKER_PORT (environment, then .env, then .env.example)'
  echo 'Port overrides for this script: RUNE_DEV_MASTER_PORT, RUNE_DEV_WORKER_PORT'
  exit 0
fi
if (( $# > 1 )) || [[ $# == 1 && $1 != --headless ]]; then
  echo 'Usage: bash scripts/dev.sh [--headless]' >&2
  exit 2
fi

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
setting() {
  local name=$1 file value=${!1:-}
  for file in .env .env.example; do
    if [[ -z $value && -f $file ]]; then
      value=$(sed -n "s/^$name=//p" "$file" | tail -n 1 | tr -d "\"' \r")
    fi
  done
  printf '%s' "$value"
}
master_host=$(setting RUNE_MASTER_HOST)
worker_host=$(setting RUNE_WORKER_HOST)
master_port=${RUNE_DEV_MASTER_PORT:-$(setting RUNE_MASTER_PORT)}
worker_port=${RUNE_DEV_WORKER_PORT:-$(setting RUNE_WORKER_PORT)}
for address in "$master_host $master_port" "$worker_host $worker_port"; do
  read -r host port <<<"$address"
  if [[ ! $port =~ ^[1-9][0-9]{0,4}$ ]] || (( port > 65535 )); then
    echo "Invalid TCP port: $port" >&2
    exit 2
  fi
  if (exec 3<>"/dev/tcp/$host/$port") 2>/dev/null; then
    echo "Port $port is already in use." >&2
    exit 1
  fi
done
if [[ $master_port == "$worker_port" ]]; then
  echo 'The master and worker need different ports.' >&2
  exit 2
fi

cargo build --locked --features master --bins
target=${CARGO_TARGET_DIR:-target}
if [[ -n ${CARGO_BUILD_TARGET:-} ]]; then
  target="$target/$CARGO_BUILD_TARGET"
fi
suffix=
case "$OSTYPE" in msys*|cygwin*) suffix=.exe ;; esac
master="$target/debug/rune-infer-master$suffix"
worker="$target/debug/rune-infer-worker$suffix"
if [[ ! -x $master || ! -x $worker ]]; then
  echo "Could not find the master and worker binaries in $target/debug." >&2
  exit 1
fi

secret() { od -An -N32 -tx1 /dev/urandom | tr -d '[:space:]'; }
export RUNE_REGISTRATION_KEY
RUNE_REGISTRATION_KEY=$(secret)
export RUNE_MASTER_URL="http://$master_host:$master_port"
export RUNE_WORKER_URL="http://$worker_host:$worker_port"
worker_key=$(secret)

"$master" setup
RUNE_API_KEY="$worker_key" "$worker" setup

log=target/dev-worker.log
mkdir -p -- "$(dirname -- "$log")"
worker_pid=
cleanup() {
  if [[ -n $worker_pid ]]; then
    case "$OSTYPE" in
      msys*|cygwin*) /usr/bin/kill -f "$worker_pid" 2>/dev/null || true ;;
      *) kill -TERM "$worker_pid" 2>/dev/null || true ;;
    esac
    wait "$worker_pid" 2>/dev/null || true
  fi
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

RUNE_API_KEY="$worker_key" "$worker" serve --host "$worker_host" --port "$worker_port" >>"$log" 2>&1 &
worker_pid=$!
for ((attempt=0; attempt<120; attempt++)); do
  if curl --noproxy '*' --fail --silent --max-time 1 "$RUNE_WORKER_URL/health" >/dev/null; then
    echo "Rune Infer API: $RUNE_MASTER_URL/v1"
    echo "Worker log: $log"
    if [[ ${TERM_PROGRAM:-} == mintty && -t 0 && -t 1 && $# == 0 ]] && command -v winpty >/dev/null; then
      winpty "$master" serve --host "$master_host" --port "$master_port"
    else
      "$master" serve --host "$master_host" --port "$master_port" "$@"
    fi
    exit
  fi
  if ! kill -0 "$worker_pid" 2>/dev/null; then
    echo "Worker exited during startup. See $log." >&2
    exit 1
  fi
  sleep 0.25
done
echo "Worker did not become ready. See $log." >&2
exit 1

