# syntax=docker/dockerfile:1
FROM oven/bun:1.4.5 AS bun
FROM node:24-bookworm-slim AS dashboard-builder
COPY --from=bun /usr/local/bin/bun /usr/local/bin/bun
WORKDIR /dashboard
COPY dashboard/package.json dashboard/bun.lock ./
RUN bun install --frozen-lockfile
COPY dashboard/index.html dashboard/vite.config.ts dashboard/tsconfig.json ./
COPY dashboard/src ./src
RUN bun run build

FROM rust:1-slim-bookworm AS build-base

WORKDIR /build
RUN apt-get update && apt-get install -y --no-install-recommends \
    cmake g++ libssl-dev make pkg-config \
    && rm -rf /var/lib/apt/lists/*

COPY Cargo.toml Cargo.lock build.rs ./
COPY config ./config
COPY registry ./registry
COPY public/icons/models ./public/icons/models
COPY src ./src
COPY benches ./benches
COPY tests/fixtures/audio/speech-test.wav ./tests/fixtures/audio/speech-test.wav

FROM build-base AS master-builder
COPY --from=dashboard-builder /dashboard/dist /build/dashboard/dist
ENV RUNE_DASHBOARD_DIST=/build/dashboard/dist
RUN --mount=type=cache,target=/usr/local/cargo/registry,sharing=locked \
    --mount=type=cache,target=/build/target,sharing=locked \
    cargo clean --release -p rune-infer \
    && CARGO_PROFILE_RELEASE_OPT_LEVEL=s \
    cargo build --locked --release --jobs 2 --no-default-features --features master --bin rune-infer-master \
    && cp target/release/rune-infer-master /tmp/rune-infer-master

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
EXPOSE 8080
HEALTHCHECK --interval=5s --timeout=3s --start-period=10s --retries=5 \
    CMD ["curl", "-fsS", "http://127.0.0.1:8080/health"]

FROM runtime-base AS master-runtime
COPY --from=master-builder /tmp/rune-infer-master /usr/local/bin/rune-infer-master
COPY --chown=rune:rune config/docker/master/ ./config/
USER rune:rune
ENV RUNE_MASTER_HOME=/app
ENTRYPOINT ["rune-infer-master"]
CMD ["serve", "--headless"]

FROM runtime-base AS worker-runtime
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 libstdc++6 \
    && rm -rf /var/lib/apt/lists/* \
    && install -d -o rune -g rune /app/bin /app/models /app/logs /app/config
COPY --from=worker-builder /tmp/rune-infer-worker /usr/local/bin/rune-infer-worker
COPY --chown=rune:rune config/docker/worker/ ./config/
USER rune:rune
ENV RUNE_HOME=/app
ENTRYPOINT ["rune-infer-worker"]
CMD ["serve"]

FROM build-base AS smoke-engine
COPY tests/fixtures/docker/llama_server.rs /tmp/llama_server.rs
RUN rustc --edition=2024 -C opt-level=s -C strip=symbols /tmp/llama_server.rs -o /tmp/llama-server-fixture

FROM worker-runtime AS worker-smoke
COPY --from=smoke-engine /tmp/llama-server-fixture /usr/local/bin/llama-server-fixture
COPY --chown=rune:rune tests/fixtures/docker/catalog.json /app/config/catalog.json
ENV LLAMA_SERVER_PATH=/usr/local/bin/llama-server-fixture
RUN printf GGUF > /app/models/fixture.gguf

FROM master-runtime AS default
