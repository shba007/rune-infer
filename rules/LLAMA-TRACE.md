# Decoder layer capture

A stock llama.cpp server records no layers. `scripts/llama-trace/instrument.ts` is
written for [Unsloth b13171-mix-ed41b12](https://github.com/unslothai/llama.cpp/releases/tag/b13171-mix-ed41b12)
and tested with Qwen4.

- **Docker:** build with `RUNE_WORKER_DOCKER_TARGET=worker-trace`, put `/opt/rune-llama-trace` first in the worker's `LD_LIBRARY_PATH` and set `RUNE_LLAMA_MODEL_TRACE=1`.
- **Elsewhere:** patch a fresh copy of the release source, build it, then set `LLAMA_SERVER_PATH` to it and `RUNE_LLAMA_MODEL_TRACE=1`.

```sh
bun scripts/llama-trace/instrument.ts /path/to/llama.cpp
cmake -S /path/to/llama.cpp -B /path/to/build -DCMAKE_BUILD_TYPE=Release -DLLAMA_OPENSSL=OFF
cmake --build /path/to/build --target llama-server --config Release
```

Use one slot without speculation (`--parallel 1 --spec-type none`). One forward pass is
recorded per request, at the last prompt token. Parts a model names differently show as
not recorded, and a snapshot over 64 KiB is dropped.
