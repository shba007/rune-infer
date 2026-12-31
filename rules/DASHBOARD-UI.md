# Dashboard rules

The pages are in `packages/ui`, the master's server in `apps/master`. A container
worker serves the same pages on `RUNE_WORKER_PORT` (4204 in Docker), signed in with
`RUNE_WORKER_KEY`; for a native worker build `apps/worker` and set
`RUNE_WORKER_UI_DIR=apps/worker/dist`.

## Readability and access

- No text under 12 px. The page counts in 13 px, so `rem` sizes come out small.
- Buttons are at least 24 px high, and 44 px where `pointer: coarse`.
- Table heads stick to the window top, so tables have no scrollbar of their own. Narrow cards hide `extra` columns, then `minor` ones.
- A row that opens something holds a real link or button.
- No single-key shortcuts. Tab, Enter and Escape work as usual.

## Behaviour to keep

- Every tab, model and request has its own address; old `/dashboard#…` addresses still lead there.
- History and logs are in memory and reset with the master. API capture keeps up to 64 calls, 8 MiB a body, 64 MiB in all.
- Overview measures the worker every 2 seconds, and stops 15 minutes after the last look. Unreported values show a dash.
- Engine and model updates check the new files first and keep the old ones on failure. Engines set by a variable or added by hand are never changed.
- Files on disk marked **Not used** or **Unfinished download** can be deleted, after asking. The worker checks again before deleting.
- A worker is offline after 25 seconds of silence and stays listed for 24 hours.
- **Clear** on Logs empties the log files of every connected worker.
