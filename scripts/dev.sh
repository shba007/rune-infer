#!/usr/bin/env bash
set -euo pipefail

if [[ ${1:-} == --help ]]; then
  echo 'Usage: bash scripts/dev.sh'
  echo 'Addresses: RUNE_MASTER_HOST, RUNE_MASTER_PORT, RUNE_WORKER_HOST, RUNE_WORKER_PORT (environment, then .env, then .env.example, in apps/master and apps/worker)'
  echo 'Port overrides for this script: RUNE_DEV_MASTER_PORT, RUNE_DEV_WORKER_PORT'
  echo 'Cloud models: put config/catalog.json in target/dev-master, or set RUNE_MASTER_HOME'
  exit 0
fi
if (( $# > 0 )); then
  echo 'Usage: bash scripts/dev.sh' >&2
  exit 2
fi

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
setting() {
  local name=$1 file value=${!1:-}
  for file in apps/{master,worker}/.env apps/{master,worker}/.env.example; do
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

cargo build --locked --bin rune-infer-worker
bun install --frozen-lockfile
bun run --cwd apps/master build
target=${CARGO_TARGET_DIR:-target}
if [[ -n ${CARGO_BUILD_TARGET:-} ]]; then
  target="$target/$CARGO_BUILD_TARGET"
fi
suffix=
case "$OSTYPE" in msys*|cygwin*) suffix=.exe ;; esac
worker="$target/debug/rune-infer-worker$suffix"
if [[ ! -x $worker ]]; then
  echo "Could not find the worker binary in $target/debug." >&2
  exit 1
fi

secret() { od -An -N32 -tx1 /dev/urandom | tr -d '[:space:]'; }
export RUNE_WORKER_KEY
RUNE_WORKER_KEY=$(setting RUNE_WORKER_KEY)
RUNE_WORKER_KEY=${RUNE_WORKER_KEY:-$(secret)}
# A listen-on-everything address cannot be called.
export RUNE_MASTER_URL="http://${master_host/#0.0.0.0/127.0.0.1}:$master_port"
export RUNE_WORKER_URL="http://${worker_host/#0.0.0.0/127.0.0.1}:$worker_port"

api_key=$(setting RUNE_API_KEY)
if [[ -z $api_key ]]; then
  api_key=$(secret)
  echo "API key for this run: $api_key"
fi
master_key=$(setting RUNE_MASTER_KEY)
if [[ -z $master_key ]]; then
  master_key=$(secret)
  echo "Master key for this run: $master_key"
fi
export RUNE_MASTER_HOME=${RUNE_MASTER_HOME:-$PWD/target/dev-master}
mkdir -p -- "$RUNE_MASTER_HOME"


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

(
  if [[ -f apps/worker/.env ]]; then
    keep=("$RUNE_MASTER_URL" "$RUNE_WORKER_URL" "$RUNE_WORKER_KEY")
    set -a
    . apps/worker/.env
    set +a
    export RUNE_MASTER_URL=${keep[0]} RUNE_WORKER_URL=${keep[1]} RUNE_WORKER_KEY=${keep[2]}
  fi
  exec "$worker" serve --host "$worker_host" --port "$worker_port"
) >>"$log" 2>&1 &
worker_pid=$!
for ((attempt=0; attempt<120; attempt++)); do
  if curl --noproxy '*' --fail --silent --max-time 1 "$RUNE_WORKER_URL/health" >/dev/null; then
    echo "Rune Infer API: $RUNE_MASTER_URL/v1"
    echo "Worker log: $log"
    node_args=(apps/master/.output/server/index.mjs)
    if [[ -f apps/master/.env ]]; then
      node_args=(--env-file=apps/master/.env "${node_args[@]}")
    fi
    export RUNE_API_KEY=$api_key RUNE_MASTER_KEY=$master_key RUNE_MASTER_HOST=$master_host RUNE_MASTER_PORT=$master_port
    if [[ ${TERM_PROGRAM:-} == mintty && -t 0 && -t 1 ]] && command -v winpty >/dev/null; then
      winpty node "${node_args[@]}"
    else
      node "${node_args[@]}"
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

