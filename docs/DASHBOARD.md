Open the master's address and sign in with the master client key. Request history runs alongside worker management. No separate dashboard server is required.

The pages are in `packages/ui` and the server in `apps/master`. For local development run `bun install`, then `bun run --cwd apps/master dev`. `bun run check` type-checks, and `bun run --cwd apps/master build` builds the server with the pages in it.

## A worker's own interface

A worker in a container serves the same pages for itself. Compose publishes them at
`http://127.0.0.1:4204` (`RUNE_WORKER_PUBLISH_PORT`); sign in with the worker's key,
`RUNE_WORKER_API_KEY`. It has Overview, Engines, Models and Logs. Requests, speeds and
the list of workers are only on the master, which is what sees requests.

For a native worker, run `bun run --cwd apps/worker build` and start the worker with
`RUNE_WORKER_UI_DIR=apps/worker/dist` and `RUNE_API_KEY` set.

## Addresses

Every tab, model and request has its own address, such as `/models/<id>` or
`/api/<id>`. Older `/dashboard#…` addresses still lead there. Reload, Back and copied links return to it. Request numbers
start again when the master restarts, so a link to a request lasts only that long.

## Overview

Overview is the first page. It shows generation speed, recent requests, how full the
last request's context window was, and the CPU, memory, GPU, disk and network of the
worker chosen in the sidebar.

The worker measures its own machine every two seconds, starting when somebody opens
Overview and stopping 15 minutes after the last look. Nothing is written to disk. GPU
readings need `nvidia-smi`. A value the machine does not report shows as a dash. On
macOS only memory is read.

A worker in a container reports what the container can see. With Docker Desktop that
is its virtual machine, and models on a mounted Windows drive do not count as disk
reads. GPU readings and the free space of the models drive are the real ones.

## API

This page reads the master's recent authenticated HTTP inference history.
History lives in memory and resets when the master restarts. Token rates and
counts appear when the inference engine or upstream provider reports usage.

Select a request to see its prompt and reply, then its measurements, the
3D inspector and the raw payloads. Only what was reported is listed. The inspector starts
folded when no layers were recorded. Newer requests are offered above the list and never
replace the one being read. Anyone with the master client key can read them. Capture stays in memory for up to 64 calls, with up to 8 MiB per body and 64 MiB
in all; the oldest calls make room. The dashboard marks incomplete and truncated
bodies.

The inspector reads each payload by its shape, so it needs no per-model setup. It
draws text, token probabilities, label scores, embeddings, images with boxes, masks and
segments, audio, timelines, video frames, depth grids and OBJ meshes. Recorded llama.cpp
layers appear as the decoder stack; what was not recorded is dashed. Drag to orbit,
pinch or use the buttons to zoom, and click a part to move the panels to it.

The scene draws the first six inputs and outputs, or three on a narrow screen, and says
how many more there are. The cards show the first 24; the rest are in the raw payload.

## Workers

Each card lists the models in memory, with Unload, and under **Ready to load** those the
worker offers but has not loaded. This works for every worker, not only the one chosen in
the sidebar. A model for live sessions loads when a session starts.

## Downloads

What a worker is installing shows above every page, with its progress, speed, time left and
Cancel. The speed is the average of the last ten seconds. A model counts as one
download, however many files it has; older workers report only the current file.

## Engines

Each row shows the installed version, the latest known one, and what can be done:

- **Install** fetches the reviewed package. **Update** shows only when the installed version is older.
  The new version is unpacked and checked beside the old one, and then takes its place. When
  something fails, the old version stays.
- **Uninstall** deletes an engine that Rune Infer installed, after the models using it are unloaded.
- An engine found through a variable such as `SD_SERVER_PATH`, or added by hand, is not changed here.
  The row says why.

Updates work on 64-bit Windows and Linux (x64).

## Models

The list starts with what can be used now: loaded, installed, cloud, then what can be
installed. Unsupported registry entries are hidden until asked for, and say why in plain
words with the original message below. Every column sorts, and models without a value go last.

Labels follow the `tasks` a model declares; `capabilities` only tell apart models that
share a task, such as music and speech. Sizes are never guessed.

**Benchmarks** ranks models within one benchmark and version. The master sends a result from
`benchmarks.results[]` only when it has a score, a `measured_on` date, and either a
`source_url` or a `measured_by` that starts with `local` (our own test).

Below 1100 px the details are a view of their own, and Back returns to the same place in the list.

**Install**, **Update** and **Uninstall** are in the details of a model. Update shows when the
registry lists other files than the installed ones. It downloads and checks the new files first,
then swaps them and deletes the old ones. Sampling, arguments and other settings are kept. If
anything fails, the old files and the catalog entry stay as they were. An image adapter is
updated by uninstalling and installing it.

These need a model folder the worker can write to. When it is mounted read-only, the buttons are
off and the page says so.

### Files on disk

Choose **Files** at the top of the page. Folders and files are sorted by size. A file with several names on the disk (hard links)
counts once. Each says which models use it:

- **Used**: a model names it, also in its engine arguments, or the registry lists it for an installed model.
- **Next to** a model: nothing names it, but it is in that model's folder, and an engine may open it. It cannot be deleted here.
- **Unfinished download**: a partial file. Installing the model again would continue it.
- **Not used**: no model in this worker's catalog names it.

**Not used** lists the last two. Delete asks first, and there is no undo. The worker then
reads the disk and the catalog again, and refuses when a file changed, a model may need it, or
an install is running. A worker whose model folder is mounted read-only cannot
delete anything, and the page says so.

## Workers that stop answering

A worker is offline when it does not answer, or has not registered for 25 seconds. It
stays listed with its last contact for 24 hours, or until the master restarts. While it
is offline its models and engines cannot be changed. The page resumes when it returns.

## Logs

The page shows the last 2,000 lines of this master, one per finished request with a link to
it, and the placements, worker changes and dashboard actions in between. A request that
fails is a warning, or an error from HTTP 500 up. Requests that still run are not logged
here; the API page follows them. The master also writes every state change to its own output.

**Clear** empties this list and the log files of every connected worker: `rune-infer.log` and all
parts of `rune-infer-requests.log`, with the recorded prompts and replies. There is no undo. If a
worker does not answer or is too old for this, the page names it. The master writes no log file; what
Docker keeps of its output is cleared by recreating the container.

## Readability and access

Keep these when changing a page:

- No text under 12 px. The page counts in 13 px, so `rem` sizes come out smaller than they
  look; the shared style sheet sets its own small sizes for that reason.
- Buttons are at least 24 px high, and 44 px where the pointer is a finger
  (`pointer: coarse` in `packages/ui`).
- Table heads stick to the top of the window. That only works while the table has no
  scrollbar of its own, so a narrow card hides its `extra` columns first and then the
  `minor` ones.
- A row that opens something holds a real link or button for the keyboard.
- There are no single-key shortcuts. Tab, Enter and Escape work as in any page.

## Decoder layer capture

A stock llama.cpp server records no layers. [The observer](../scripts/llama-trace/instrument.ts)
is written for [Unsloth b13171-mix-ed41b12](https://github.com/unslothai/llama.cpp/releases/tag/b13171-mix-ed41b12)
and has been tested with Qwen4.

For Docker, the `worker-trace` target in the [Dockerfile](../Dockerfile) rebuilds that release's
server library with the observer. Build it with `RUNE_WORKER_DOCKER_TARGET=worker-trace`, then
put `/opt/rune-llama-trace` first in the worker's `LD_LIBRARY_PATH` and set
`RUNE_LLAMA_MODEL_TRACE=1`. Elsewhere, apply the
script to a fresh local extraction of the release source and build `llama-server`:

```sh
bun scripts/llama-trace/instrument.ts /path/to/llama.cpp
cmake -S /path/to/llama.cpp -B /path/to/build -DCMAKE_BUILD_TYPE=Release -DLLAMA_OPENSSL=OFF
cmake --build /path/to/build --target llama-server --config Release
```

Then set `LLAMA_SERVER_PATH` to the built executable and `RUNE_LLAMA_MODEL_TRACE=1`.
Use one llama.cpp slot and disable speculation (`--parallel 1 --spec-type none`).

The observer records one forward pass per request, at the last prompt token:

- the embedding that enters the first layer;
- for each layer, the first values of the attention and feed-forward output, the routed
  experts, and a router weight sample at the first, middle and last layers;
- the eight likeliest next tokens, before temperature and other sampling settings;
- for a request with a picture or sound, the signal strength in 16 patches at each layer
  of the vision or audio encoder. Media still in the prompt cache is not encoded again,
  so nothing is recorded for it.

It finds tensors by the names llama.cpp gives them. A model that names a part differently
shows that part as not recorded. A snapshot over 64 KiB is dropped.

On the API page, the 3D inspector then shows the model from the embedding to the output
head. Click a layer twice to open it.
