# syntax=docker/dockerfile:1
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
RUN --mount=type=cache,target=/usr/local/cargo/registry \
    --mount=type=cache,target=/build/target \
    CARGO_PROFILE_RELEASE_OPT_LEVEL=s \
    cargo build --locked --release --jobs 2 --no-default-features --features master --bin rune-infer-master \
    && cp target/release/rune-infer-master /tmp/rune-infer-master

FROM debian:trixie-slim AS master-runtime

RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates curl \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd --gid 10001 rune \
    && useradd --uid 10001 --gid 10001 --create-home rune

WORKDIR /app
COPY --from=master-builder /tmp/rune-infer-master /usr/local/bin/rune-infer-master
COPY --chown=rune:rune config/docker/master/ ./config/
USER rune:rune
ENV RUNE_MASTER_HOME=/app
EXPOSE 8080
HEALTHCHECK --interval=15s --timeout=5s --start-period=10s --retries=3 \
    CMD ["curl", "-fsS", "http://127.0.0.1:8080/health"]
ENTRYPOINT ["rune-infer-master"]
CMD ["serve", "--headless", "--host", "0.0.0.0", "--port", "8080"]
