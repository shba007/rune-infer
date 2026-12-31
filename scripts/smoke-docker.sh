#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."

project="rune-infer-check-$$-$RANDOM"
export MSYS_NO_PATHCONV=1
# Both roles in one project, so the worker reaches the master by name.
# Compose resolves relative paths from the first file's folder, apps/master.
files=(-f apps/master/docker-compose.yml -f apps/worker/docker-compose.yml)
export RUNE_API_KEY=$(od -An -N24 -tx1 /dev/urandom | tr -d '[:space:]')
export RUNE_MASTER_KEY=$(od -An -N24 -tx1 /dev/urandom | tr -d '[:space:]')
export RUNE_WORKER_KEY=$(od -An -N24 -tx1 /dev/urandom | tr -d '[:space:]')
export RUNE_MASTER_HOST=127.0.0.1
export RUNE_MASTER_PORT=14202
export RUNE_WORKER_HOST=127.0.0.1
export RUNE_WORKER_PORT=18080
master_url=http://127.0.0.1:$RUNE_MASTER_PORT
export RUNE_MASTER_URL=http://master:$RUNE_MASTER_PORT
export RUNE_WORKER_URL=http://worker:$RUNE_WORKER_PORT
export RUNE_MASTER_CONFIG_MOUNT=../../config/docker/master
export RUNE_WORKER_DOCKER_TARGET=worker-runtime
export RUNE_WORKER_CONFIG_MOUNT=worker-config
export RUNE_WORKER_ENGINES_MOUNT=worker-engines
export RUNE_WORKER_MODELS_MOUNT=worker-models

compose() { docker compose --project-name "$project" "${files[@]}" "$@"; }
smoke() {
  RUNE_WORKER_DOCKER_TARGET=worker-smoke compose "$@"
}
cleanup() {
  local status=$?
  if (( status != 0 )); then compose logs --no-color >&2 || true; fi
  compose down --volumes --remove-orphans >&2 || true
  return "$status"
}
trap cleanup EXIT

RUNE_CUDA_LIB_MOUNT=../../tests/fixtures/docker \
  RUNE_FFMPEG_MOUNT=../../tests/fixtures/docker/catalog.json \
  compose -f apps/worker/docker-compose.cuda.yml -f apps/worker/docker-compose.ffmpeg.yml config --quiet
docker compose -f apps/master/docker-compose.prod.yml config --quiet
docker compose -f apps/worker/docker-compose.prod.yml config --quiet
compose build
docker run --rm "$project-worker" --version | grep -F 'rune-infer-worker '
# The release workflow pushes the images it names here.
if [[ -n ${RUNE_MASTER_IMAGE:-} ]]; then docker tag "$project-master" "$RUNE_MASTER_IMAGE"; fi
if [[ -n ${RUNE_WORKER_IMAGE:-} ]]; then docker tag "$project-worker" "$RUNE_WORKER_IMAGE"; fi

wait_for_worker() {
  local expected=$1 attempt response
  for ((attempt=0; attempt<30; attempt++)); do
    if response=$(compose exec -T master curl -fsS --max-time 5 \
      -H "Authorization: Bearer $RUNE_MASTER_KEY" "$master_url"/v1/workers) \
      && [[ $response == *"$expected"* ]]; then
      return
    fi
    sleep 1
  done
  echo "Worker registration did not include $expected" >&2
  return 1
}

compose up --no-build --wait --wait-timeout 90 -d
wait_for_worker "\"$RUNE_WORKER_URL/\""
for path in '' models api; do
  compose exec -T master curl -fsS --max-time 10 "$master_url/$path" >/dev/null
done
catalog=$(compose exec -T master curl -fsS --max-time 15 \
  -H "Authorization: Bearer $RUNE_MASTER_KEY" "$master_url"/v1/dashboard/state)
for id in ben3-fp32 birefnet-matting depth-anything-v2-small; do
  [[ $catalog == *"\"id\":\"$id\""* ]] || { echo "Missing $id in dashboard" >&2; exit 1; }
done
# The worker shows its own interface.
compose exec -T worker curl -fsS --max-time 10 "http://127.0.0.1:$RUNE_WORKER_PORT/models" | grep -F '<div id="app">' >/dev/null
compose down --volumes

smoke build worker
smoke up --no-build --wait --wait-timeout 90 -d
wait_for_worker '"docker-smoke"'
auth_status=$(compose exec -T master curl -sS -o /dev/null -w '%{http_code}' \
  "$master_url"/v1/models)
test "$auth_status" = 401
compose exec -T master curl --fail-with-body --silent --show-error --max-time 20 \
  -H "Authorization: Bearer $RUNE_API_KEY" \
  -H 'Content-Type: application/json' \
  --data '{"model":"docker-smoke","messages":[{"role":"user","content":"ping"}],"max_tokens":8}' \
  "$master_url"/v1/chat/completions | grep -F 'docker-worker-ok' >/dev/null
echo 'Both images built. Worker registered and served a chat completion through the authenticated master.'
