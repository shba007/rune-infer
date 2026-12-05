# Installation, user data and release preparation

Default layout on Windows, Linux and macOS:

```text
<user-home>/.rune/
  rune-infer-master[.exe]    # master router and dashboard
  rune-infer-worker[.exe]    # headless inference worker
  rune-infer[.cmd]           # master shortcut
  rune-kit[.exe]              # owned by Kit, not modified by Infer
  tools/plugins/             # owned by Kit, not modified by Infer
  infer/
    config/server.json       # schema 3 server settings
    config/catalog.json      # schema 3 model catalog
    .env                     # user secrets; not printed by home migration
    bin/                     # managed inference engines
    logs/                    # logs and fresh process state
    master/config/           # master server.json and cloud catalog.json
```

Installers offer both roles, master only, or worker only. Set `RUNE_INSTALL_ROLE`
to `both`, `master`, or `worker` to choose in advance. The worker installer
provisions FFmpeg and applicable system runtime packages. Set
`RUNE_SKIP_DEPENDENCIES=1` when these prerequisites are already provisioned.

Installers verify archive checksums and validate the candidate executable before
replacing Infer. Explicit `RUNE_INSTALL_DIR`, `RUNE_VERSION`, `RUNE_REPO`,
`RUNE_BASE_URL`, platform and checksum overrides remain supported. The existing
Infer executable must identify itself before an update; an unrecognized
destination is a conflict. Old executables in `~/rune`, `~/.local/bin` or
`%LOCALAPPDATA%/Programs/rune-infer` are retained. Remove old PATH entries only
after checking `rune-infer --version` resolves the intended executable.

The shared install directory is added at most once to user PATH. PowerShell
updates user PATH; the POSIX installer adds a guarded entry to `.profile` or
`.zprofile` for zsh. Start a new login shell, or source the applicable profile.
`RUNE_NO_MODIFY_PATH=1` disables PATH changes on either platform. Other shell
startup conventions may require adding `~/.rune` manually.

## Home selection

Master precedence is explicit --config, RUNE_MASTER_HOME, then ~/.rune/infer/master.
Worker precedence is explicit `--config` > `RUNE_HOME` > a local development
`./config/server.json` or `./config/models.json` > `~/.rune/infer`.
`--config` accepts an existing home/config directory or a configuration file.
`RUNE_HOME` is the Infer home itself, **not** the shared parent. Relative explicit
paths resolve against the initial working directory. Missing user-home resolution
is an error, with instructions to select an explicit path; it never selects `.`.

Development checkout behavior is intentional. To use persistent configuration
while running from this repository, set `RUNE_HOME` explicitly. `.env` is loaded
only from the selected home, so an unrelated parent directory's `.env` is not
silently used. Worker setup writes its `config/` files.

## Legacy home migration

On implicit default startup, configuration can be copied from `~/rune/infer`
or the older `~/.rune-infer` into `~/.rune/infer`. If both old homes contain
configuration, the visible home must have a valid receipt of migration from the
older home, whose configuration/environment must still match. Otherwise startup
reports an ambiguous-source conflict before writing a new destination. Explicit
`RUNE_HOME`/`--config` bypasses automatic migration and lets the owner select a home.

Migration steps:

1. Copy `config/` (including custom files), `.env`, `bin/` and `logs/` into a
   uniquely owned staging directory beside `~/.rune/infer`. Links/junctions are
   rejected, not followed. The old `.active_pids` registry is not copied.
2. Convert schema 1/2 `config/models.json` to schema 3 **in the copy only**.
   Environment templates remain templates, and the copied `.env` stays unchanged.
3. Rebase relative `path` / `*_path` values to the original home. Existing weights
   and external/custom referenced files stay where they are; absolute references
   stay absolute. Opaque engine argument strings are preserved verbatim, so any
   relative filenames embedded in those arguments require manual review.
4. Validate the copied configuration using its environment file and process
   environment. Validation failures do not print config/secret values and do not
   select the staged home. Check schema/environment values in the original.
5. Confirm source config/environment did not change, write a migration receipt,
   then rename the validated staged directory to `~/.rune/infer`.

Original files and directories are never deleted or modified. Unrelated files,
projects and model directories are not copied. A receipt makes a repeat launch
safe and preserves edits made in the destination. If legacy config/environment
changes after migration, startup reports a conflict instead of overwriting either
copy. A pre-existing destination without the matching receipt is also a conflict.

To resolve a conflict, compare the two homes manually and choose one with
`RUNE_HOME` or `--config`; explicit selection bypasses automatic home migration.
Do not delete the old home while configuration still references its weights or
custom files. Standalone `rune-infer-worker migrate` remains the explicit schema-upgrade
command; it is separate from automatic home migration.

## Release preparation

Agents leave changes unstaged and uncommitted. The owner commits/pushes development
work. GitHub Actions prepares synchronized versions/changelog and opens the single
release/update-version PR after successful develop validation. The owner merges
that PR into develop, then promotes develop to main with a merge commit preserving ancestry. No special
merge title is required; every main push validates pending release metadata. Main automation creates the tag and publishes the
exact prepared changelog section. Merging into develop alone does not publish.

Preview without Git mutation or publication:

```text
cargo run --locked --manifest-path xtask/Cargo.toml -- prepare
cargo run --locked --manifest-path xtask/Cargo.toml -- example
cargo run --locked --manifest-path xtask/Cargo.toml -- notes
```

See [RELEASING.md](RELEASING.md) for deterministic rules, merge strategy, validation,
required tokens/settings and remaining optional non-Rust tools. Bootstrap installers
need no Rust installation. Historical releases and changelog sections are preserved.

The proposed 0.8.0 also includes the already committed Omni discovery/projector
changes after 0.7.0. Installation regression tests do not validate live Omni audio,
vision, speech output, quality or co-residency; those remain separate acceptance
work. Do not infer their readiness from a successful text-model migration trial.

## Protocol boundary

This repository has no public MCP server/client, MCP transport, JSON-RPC lifecycle,
or plugin ABI. Its `/v1` inference HTTP routes are OpenAI-compatible/Rune APIs;
tool-call JSON in a completion is not an MCP tools transport. The ecosystem's
[MCP 2026-07-28 target](https://modelcontextprotocol.io/specification/2026-07-28)
therefore does not change Infer's HTTP API version or add protocol capabilities.
Any future real MCP surface must implement that revision's schema and transport
requirements separately.
