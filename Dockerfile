# syntax=docker/dockerfile:1
FROM oven/bun:1.4.5 AS bun
FROM node:24-bookworm-slim AS master-builder
COPY --from=bun /usr/local/bin/bun /usr/local/bin/bun
WORKDIR /build
# Cargo.toml holds the version the master reports.
COPY package.json bun.lock Cargo.toml ./
COPY config/*.json ./config/
COPY public/logo.svg ./public/
COPY public/icons/models ./public/icons/models
COPY packages/ui ./packages/ui
COPY apps/master ./apps/master
COPY apps/worker/package.json ./apps/worker/
RUN bun install --frozen-lockfile && bun run --cwd apps/master build

FROM node:24-bookworm-slim AS worker-ui-builder
COPY --from=bun /usr/local/bin/bun /usr/local/bin/bun
WORKDIR /build
COPY package.json bun.lock ./
COPY config/*.json ./config/
COPY public/logo.svg ./public/
COPY public/icons/models ./public/icons/models
COPY packages/ui ./packages/ui
COPY apps/worker ./apps/worker
COPY apps/master/package.json ./apps/master/
# The master's own setup step needs all of the master, so no package runs one here.
RUN bun install --frozen-lockfile --ignore-scripts && bun run --cwd apps/worker build

FROM rust:1-slim-bookworm AS toolchain

WORKDIR /build
RUN apt-get update && apt-get install -y --no-install-recommends \
    cmake g++ libssl-dev make pkg-config \
    && rm -rf /var/lib/apt/lists/*

FROM toolchain AS build-base

COPY Cargo.toml Cargo.lock build.rs ./
COPY config ./config
COPY registry ./registry
COPY public/icons/models ./public/icons/models
COPY src ./src
COPY benches ./benches
COPY tests/fixtures/audio/speech-test.wav ./tests/fixtures/audio/speech-test.wav

FROM build-base AS worker-builder
RUN --mount=type=cache,target=/usr/local/cargo/registry,sharing=locked \
    --mount=type=cache,target=/build/target,sharing=locked \
    cargo clean --release -p rune-infer \
    && CARGO_PROFILE_RELEASE_OPT_LEVEL=s \
    cargo build --locked --release --jobs 2 --bin rune-infer-worker \
    && cp target/release/rune-infer-worker /tmp/rune-infer-worker

FROM debian:trixie-slim AS runtime-base
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates curl \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd --gid 10001 rune \
    && useradd --uid 10001 --gid 10001 --create-home rune
WORKDIR /app
ENV RUNE_HEALTHCHECK_HOST=127.0.0.1

FROM node:24-bookworm-slim AS master-runtime
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates curl \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd --gid 10001 rune \
    && useradd --uid 10001 --gid 10001 --create-home rune
WORKDIR /app
COPY --from=master-builder /build/apps/master/.output ./
COPY --chown=rune:rune config/docker/master/ ./config/
USER rune:rune
ENV NODE_ENV=production RUNE_HEALTHCHECK_HOST=127.0.0.1 RUNE_MASTER_HOME=/app RUNE_MASTER_PORT=8080
EXPOSE $RUNE_MASTER_PORT
HEALTHCHECK --interval=5s --timeout=3s --start-period=10s --retries=5 \
    CMD curl -fsS "http://$RUNE_HEALTHCHECK_HOST:$RUNE_MASTER_PORT/health"
ENTRYPOINT ["node", "/app/server/index.mjs"]

FROM runtime-base AS worker-runtime
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 libstdc++6 libvulkan1 \
    && rm -rf /var/lib/apt/lists/* \
    && install -d -o rune -g rune /app/bin /app/models /app/logs /app/config
COPY --from=worker-builder /tmp/rune-infer-worker /usr/local/bin/rune-infer-worker
COPY --from=worker-ui-builder /build/apps/worker/dist /app/ui
COPY --chown=rune:rune config/docker/worker/ ./config/
USER rune:rune
ENV RUNE_HOME=/app RUNE_WORKER_PORT=8080 RUNE_WORKER_UI_DIR=/app/ui
EXPOSE $RUNE_WORKER_PORT
HEALTHCHECK --interval=5s --timeout=3s --start-period=10s --retries=5 \
    CMD curl -fsS "http://$RUNE_HEALTHCHECK_HOST:$RUNE_WORKER_PORT/health"
ENTRYPOINT ["rune-infer-worker"]
CMD ["serve"]

# Opt-in layer observer for the Request trace page. It rebuilds only the server library of
# Unsloth's llama.cpp b13171-mix-ed41b12 prebuilt, from the exact source in that release, so
# it fits that prebuilt and no other. See deploy/netbird/trace.yml.
FROM toolchain AS llama-trace-builder
ADD --checksum=sha256:1a0cd3933661ef58aea346243071a089759544073cfc5fe56373176b3eb506f8 \
    https://github.com/unslothai/llama.cpp/releases/download/b13171-mix-ed41b12/llama.cpp-source-commit-7e35f9827dd02976a6833203aba9bc5212b21f6a.tar.gz \
    /tmp/llama.tar.gz
COPY --from=bun /usr/local/bin/bun /usr/local/bin/bun
COPY scripts/llama-trace /tmp/llama-trace
# The web UI is off: building it would download assets, and Rune does not serve it.
# The library looks for its siblings in the prebuilt's folder, not in this build.
RUN mkdir /tmp/llama && tar -xzf /tmp/llama.tar.gz -C /tmp/llama --strip-components=1 \
    && bun /tmp/llama-trace/instrument.ts /tmp/llama \
    && cmake -S /tmp/llama -B /tmp/llama/build -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON \
        -DGGML_BACKEND_DL=ON -DGGML_NATIVE=OFF -DLLAMA_OPENSSL=ON -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF \
        -DCMAKE_BUILD_WITH_INSTALL_RPATH=ON -DCMAKE_INSTALL_RPATH=/app/bin/llama-unsloth \
    && cmake --build /tmp/llama/build --target llama-server-impl --parallel 4 \
    && cp /tmp/llama/build/bin/libllama-server-impl.so /tmp/libllama-server-impl.so

FROM worker-runtime AS worker-trace
COPY --from=llama-trace-builder /tmp/libllama-server-impl.so /opt/rune-llama-trace/libllama-server-impl.so

FROM build-base AS smoke-engine
COPY tests/fixtures/docker/llama_server.rs /tmp/llama_server.rs
RUN rustc --edition=2024 -C opt-level=s -C strip=symbols /tmp/llama_server.rs -o /tmp/llama-server-fixture

FROM worker-runtime AS worker-smoke
COPY --from=smoke-engine /tmp/llama-server-fixture /usr/local/bin/llama-server-fixture
COPY --chown=rune:rune tests/fixtures/docker/catalog.json /app/config/catalog.json
ENV LLAMA_SERVER_PATH=/usr/local/bin/llama-server-fixture
RUN printf GGUF > /app/models/fixture.gguf

FROM master-runtime AS default
