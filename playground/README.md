# Rune Infer Playground

Start a Rune Infer master with a registered worker. From this directory, install
the demo packages and use the master key from the checkout's `.env` file.

```sh
bun install
bun --env-file=../.env run start
```

Open `http://127.0.0.1:6535`. The demo uses `http://127.0.0.1:8081` for the
master by default. Set `RUNE_MASTER_URL` for another loopback listener or
`RUNE_DEMO_PORT` for another demo port. The API key stays in the Bun server.

The playground has one composer for text and up to two images. Choose a preset
and press **Run** to audit an incident, answer from ranked troubleshooting notes,
or turn visual observations into a short report. The visual preset includes a
sample image. The other presets use their supplied text and notes.

Use the composer's task menu for detection, segmentation, background removal,
document reading, image and video generation, speech, and head meshes. For object
detection, enter comma-separated labels or use the built-in sample. Results appear
inline with their task-specific preview. Each operation requires a registered
worker advertising its reviewed model. Per-step request schemas, outputs, and
timings are available in the run trace.

Agents can call `POST /v1/routes/resolve` directly on the master with a JSON body
such as `{"operation":"image_chat"}`. Review [the available route profiles](../config/routes.json)
for other operation IDs. Execute the returned `call` using the supplied model,
schema, and headers. `max_estimated_latency_ms` is an optional filter on measured pilot
latency estimates. A request with that filter requires a known estimate.
