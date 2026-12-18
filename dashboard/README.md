Open `/dashboard` on Rune Infer master and sign in with the master client key. API activity and Request trace run alongside worker management. No separate dashboard server is required.

Run `bun install --frozen-lockfile` and `bun run dev` here for local development. Open the printed `/dashboard/` URL. The dev server proxies dashboard and trace calls to `http://127.0.0.1:8081`. Set `RUNE_MASTER_URL` before starting it to use another master.

Cargo builds the dashboard automatically for the master feature using Bun and Node.js. Run `bun run check` to type-check or `bun run build` to generate a standalone `dashboard/dist/`. Docker and native release jobs set `RUNE_DASHBOARD_DIST` to reuse a prebuilt bundle. Keep generated assets out of Git.

API activity reads the master's recent authenticated HTTP inference history.
History lives in memory and resets when the master restarts. Token rates and
counts appear when the inference engine or upstream provider reports usage.

Open **Request trace** from any request in API Activity to inspect the selected
call, its timing, and its model metadata. Set the same
`RUNE_DASHBOARD_TRACE_KEY` on the master and enter it when opening a trace to capture request and
response bodies for new calls. Use a key distinct from the client and worker
registration keys. Capture stays in memory for the latest 64 captured calls,
with up to 256 KiB per direction. The dashboard marks incomplete and truncated
bodies. It can play captured HTTP streaming events and show token probabilities
when the engine returns them.

## Qwen4 decoder pilot

Apply [the instrumentation script](../scripts/llama-trace/instrument.ts) to a fresh
local extraction of [Unsloth b13029-mix-3d14997](https://github.com/unslothai/llama.cpp/releases/tag/b13029-mix-3d14997)
and build llama-server with that source.

```sh
bun scripts/llama-trace/instrument.ts /path/to/llama.cpp
cmake -S /path/to/llama.cpp -B /path/to/build -DCMAKE_BUILD_TYPE=Release -DLLAMA_OPENSSL=OFF
cmake --build /path/to/build --target llama-server --config Release
```

For a diagnostic worker, set `LLAMA_SERVER_PATH` to the built executable and
`RUNE_LLAMA_MODEL_TRACE=1`. Use one llama.cpp slot and disable speculation
(`--parallel 1 --spec-type none`). The pilot records one observed forward pass
from each eligible Qwen4 request. In Request Trace, open **Model** to inspect
the decoder, routed experts, and the available router weight samples.
The separate trace key controls access to the captured tensors.
