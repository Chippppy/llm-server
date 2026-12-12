# llm-server

[![CI](https://github.com/Chippppy/llm-server/actions/workflows/ci.yml/badge.svg)](https://github.com/Chippppy/llm-server/actions/workflows/ci.yml)

## What it does

llm-server runs local AI models on Linux with llama.cpp (`llama-server`) and lets you switch between them. Each model has its own settings file, and each runs as a systemd service.

- `llm-server-ctl` is a command line tool to check, start, stop and swap models
- systemd template units (`llm-server@<name>.service`) run one instance per setup
- an egui window (`llm-server-indicator --gui`) does the same with buttons and shows logs
- a Waybar module shows the current status

## Demo

![Listing the configured models, starting one, checking its status and stopping it with llm-server-ctl](docs/assets/llm-server-demo.gif)

## Quick start

You need:

- Linux with systemd and sudo 1.9.10 or later. The installer does not work with `sudo-rs`, the default on Ubuntu 26.04
- Rust 1.89 or later, installed with [rustup](https://rustup.rs/), and a C compiler
- [llama.cpp](https://github.com/ggml-org/llama.cpp) built so that you have a `llama-server` binary
- a model file in GGUF format

1. Clone and install. The installer uses sudo, so read [Installation](#installation) and [Security notes](#security-notes) first.

   ```bash
   git clone https://github.com/Chippppy/llm-server
   cd llm-server
   ./scripts/install.sh
   ```

2. Copy a template and open it:

   ```bash
   cp setups/qwen.template.toml ~/.config/llm-server-indicator/setups/qwen.toml
   nano ~/.config/llm-server-indicator/setups/qwen.toml
   ```

3. Set `binary` to your `llama-server` and `main` to your model file. If you have no draft model, delete the `draft`, `spec_type`, `spec_draft_n_max` and `ngld` lines. Check that `ctx_size` and the other flags suit your model and graphics card.

4. Start the model, check it, then stop it:

   ```bash
   llm-server-ctl activate --service qwen
   llm-server-ctl status
   llm-server-ctl stop --all
   ```

The default config also lists a `muse` service. It stays inactive until you create `muse.toml` and start it.

## Supported models

llm-server passes your settings to `llama-server`, so which models work depends on your llama.cpp build. The repo includes three templates:

| Template | Model | Port | Notable flags |
|---|---|---|---|
| `setups/muse.template.toml` | Muse-Glimmer 30B (`Q4_K_M` + DFlash draft) | 8080 | `temp`/`top_p`/`top_k` sampling |
| `setups/qwen.template.toml` | Qwen 3.8 27B (`Q6_K` + DFlash2 draft) | 8080 | `q8_0` KV cache, medium reasoning effort |
| `setups/qwen35-3d-coder.template.toml` | [Qwen3.5 4B GLB 3D Coder](https://huggingface.co/ccore/Qwen3.5-4B-GLB-3D-Coder) (`Q8_0`) | 8080 | no draft model |

The templates have placeholder paths, so copy one to `~/.config/llm-server-indicator/setups/<name>.toml` and fill in your own. `llm-server-ctl run` ignores `*.template.toml` files so an unfilled template is never launched.

`config.toml` has entries for `muse` and `qwen`. To use the third template, add a service for it as described in [Adding a new model](#adding-a-new-model--setup).

Services on the same port in the same `group` are exclusive: activating one stops the other first, which helps when two large models can't fit in graphics memory at once. To run setups at the same time, give each its own port and group.

## Architecture

```
llm-server@<name>.service          systemd template unit, one instance per setup
        │  ExecStart=/usr/local/bin/llm-server-ctl run %i
        ▼
llm-server-ctl run <name>          validates setups/<name>.toml (files, binary, port-free pre-flight)
        │  exec()
        ▼
llama-server                       systemd owns the process; SIGTERM on stop goes straight to it
```

- One template unit covers any setup — adding a model = one TOML file + one config entry, no new unit files.
- `Restart=on-failure` so a bad spec trips systemd's rate limit instead of looping every 3 s.
- Per-setup logs: `journalctl -u llm-server@qwen -f`.

## CLI reference

`llm-server-ctl` is installed to `/usr/local/bin/llm-server-ctl`. Global flags:

- `--service NAME` — service name from `config.toml`; required for `start`/`stop`/`toggle`/`activate`; omitted for `status` means *all* services
- `--json` — machine-readable output for Waybar/scripting (conflicts with `--plain`)
- `--plain` — verbose human-readable output (conflicts with `--json`)

| Command | Description |
|---|---|
| `status` | State + health of one service (`--service NAME`) or all services (bare `status` or `--all`, which conflicts with `--service`). Text mode prints a `NAME GROUP STATE HEALTHY PORT` table. |
| `status --service NAME --json` | `{"service","state","healthy","text","tooltip","class"}` |
| `status --all --json` | Aggregate Waybar shape: `{"text","tooltip","class","services":[...]}` — see [Waybar](#waybar) |
| `start --service NAME [--wait] [--timeout N]` | Start via `sudo systemctl`. `--wait` blocks until the health URL answers OK; `--timeout N` seconds (default 300). |
| `stop --service NAME \| stop --all` | Stop one service, or every configured service ("pause it all"). |
| `toggle --service NAME` | Starts the service if stopped/unhealthy (stopping same-group peers first, so an exclusive group never loads two models at once), stops it if running. |
| `activate --service NAME [--no-wait] [--timeout N]` | Exclusive group swap — semantics below. |
| `services` | List configured services (text table `NAME GROUP DISPLAY UNIT`, or `--json` → `{"services":[...]}`). |
| `run <setup>` | **Internal verb**, hidden from `--help` — invoked by the template unit to load the setup TOML and `exec()` the server binary. Not for direct use. |

**`activate` group-swap semantics:** if the target is already active *and* healthy, it is a no-op. Otherwise it stops every other *running* service in the same `group` (stop-first), starts the target, then waits until it reports healthy — unless `--no-wait` — with `--timeout N` seconds (default 300). Services in different groups can run in parallel on different ports.

Action commands (`start`/`stop`/`toggle`/`activate`) print a one-line status, or `{"service","action","status","stopped":[...]}` with `--json` (`stopped` lists side-effect stops and is omitted when empty).

Service states: `active`, `inactive`, `activating`, `deactivating`, `failed`, `unhealthy`, `unknown`, `loading` (systemd-active but the model hasn't finished loading — the port isn't accepting connections yet).

### Examples

```bash
llm-server-ctl status --all                  # table of every setup
llm-server-ctl activate --service qwen       # stops muse if running, starts qwen, waits for healthy
llm-server-ctl stop --all                    # pause everything
llm-server-ctl start --service muse --wait --timeout 300
llm-server-ctl start --service inkling --parallel 1  # single KV pool (persists flags.parallel)
llm-server-ctl status --service qwen --json  # single-service JSON
```

`llm-server-indicator` is the GUI binary but also delegates to the CLI: `llm-server-indicator --gui` opens the egui window, any other arguments behave like `llm-server-ctl`.

## GUI

`llm-server-indicator --gui` opens a single dark-themed window:

- **Service cards** — status dot + state, display name, health badge, unit, and `Start`/`Stop`/`Toggle` (each action asks for confirmation, same exclusive-group semantics as the CLI). The **Parallel** checkbox in the header switches the window to multi-model mode: starting a service no longer auto-stops the other running services of its group. Default (unchecked) keeps the VRAM-safe exclusive swap. Models whose setups share a port still cannot run at the same time — the confirm dialog warns about that before the start.
- **Context slider** (per service, template units only) — edits `flags.ctx_size` in `setups/<name>.toml` as you drag (comments and the rest of the file are preserved). Minimum is `6400`. The maximum is estimated from what fits in the GPU:

  ```
  max_ctx = (free_VRAM − 2 GiB safety − weights_on_GPU) × 0.9
            ÷ (KV_bytes_per_token × kv_slots)
  ```

  `KV_bytes_per_token` comes from the model's GGUF metadata (full-attention layer count × KV heads × head size × `cache_type_k`/`v`), so hybrid models where only some layers keep a KV cache are estimated correctly. `weights_on_GPU` includes the draft model and any `--mmproj` projector. `kv_slots` is the parallel-slot multiplier: this llama.cpp build's server auto-selects `n_parallel = 4` with a unified KV pool when `-np` is not given, so a bare `-c N` allocates 4 × N tokens of KV — the estimate accounts for that (and for `-np`/`--parallel` in `flags.parallel` or `extra_args`). The 2 GiB safety margin and the 10% derate are calibrated on this machine (CUDA context, compute buffers, the draft context, `n_ctx` padding). If `nvidia-smi` or the GGUF can't be read, the slider falls back to a generic `6400…131072` range with a note.
- **Parallel slider** (per service, template units only) — edits `flags.parallel` in the setup file as you drag (1–64, same comment-preserving in-place edit as the context slider). The readout shows the *effective* value: when the field is unset the build's auto default applies (4 unified slots → 4× the `-c` KV cost), which is why the hint `auto = 4 slots, 4× KV` appears until you drag it. Setting `parallel = 1` gives a single pool of the full `-c` — the right choice for a single-user box that wants long context. The slider is locked while the service is running, same as the context slider. The slider is **locked while the service is running** (the value only takes effect on the next start). Service state, the "GPU free" readout, and the slider estimate refresh automatically every 2 s — a stopped model frees its VRAM a few seconds after the state change, so the max keeps tracking it; the **Refresh** button in the header forces an immediate refresh. The VRAM/estimate work runs on a background thread (model GGUF headers are parsed once and cached by file mtime), so polling never blocks the window.
- **Log panel** — resizable bottom panel inside the window (not a popout): pick a service, `Refresh`, and a monospace view of the last 200 `journalctl` lines, auto-scrolled to the newest line.

## Configuration

### Service config — `~/.config/llm-server-indicator/config.toml`

```toml
[services.<name>]
unit = "llm-server@<name>.service"          # systemd unit to control
display_name = "Qwen 3.8 27B"               # shown in status text, GUI, Waybar
health_url = "http://127.0.0.1:8080/health" # polled for health
group = "default"                           # exclusive swap group (default: "default")
```

Services sharing a `group` are swapped exclusively by `activate`. If the user config is absent, the repo's `config/default.toml` is used as a fallback (the installer copies it for you).

### Example config — `~/.config/llm-server-indicator/setups/<name>.toml`

One TOML per setup. Before `exec()`-ing, `run` validates the spec (binary exists and is executable, model files exist, port ≠ 0, `draft` requires `spec_type`, `spec_draft_n_max` requires `draft`) and pre-flights that the port is not already bound. An example based on `setups/qwen.template.toml` (placeholder paths):

```toml
[server]
binary = "/path/to/llama.cpp/build/bin/llama-server"
host = "127.0.0.1"
port = 8080

[model]
main = "/path/to/models/qwen-3.8/Qwen3.8-27B-Q6_K.gguf"
draft = "/path/to/models/qwen-3.8/Qwen3.8-27B-DFlash2-Q8_0.gguf"
spec_type = "draft-dflash"
spec_draft_n_max = 4

[flags]
ngl = 99
ngld = 99
ctx_size = 131072
flash_attention = true
jinja = true
cache_type_k = "q8_0"
cache_type_v = "q8_0"
parallel = 1
extra_args = ["--no-reasoning-preserve", "--chat-template-kwargs", "{\"reasoning_effort\":\"medium\"}"]
```

Supported fields:

| Section | Field | Required | llama-server flag |
|---|---|---|---|
| `[server]` | `binary` | yes | — (the executable) |
| | `host` | no (default `127.0.0.1`) | `--host` |
| | `port` | yes | `--port` |
| `[model]` | `main` | yes | `-m` |
| | `draft` | no | `-md` |
| | `spec_type` | if `draft` set | `--spec-type` |
| | `spec_draft_n_max` | no (needs `draft`) | `--spec-draft-n-max` |
| `[flags]` | `ngl` / `ngld` | no | `-ngl` / `-ngld` |
| | `ctx_size` | no | `-c` |
| | `parallel` | no (≥ 1; unset = server auto, 4 unified slots in this build) | `--parallel` (emitted after `extra_args`, so it wins over any `-np` there) |
| | `flash_attention` | no (`true`/`false`) | `-fa on` / `-fa off` |
| | `jinja` | no (emitted when `true`) | `--jinja` |
| | `temp` / `top_p` / `top_k` | no | `--temp` / `--top-p` / `--top-k` |
| | `cache_type_k` / `cache_type_v` | no | `--cache-type-k` / `--cache-type-v` |
| | `extra_args` | no (array) | appended verbatim — escape hatch for anything the schema doesn't cover |

The setups directory can be overridden with the `LLM_SERVER_INDICATOR_SETUPS_DIR` env var.

### Adding a new model / setup

1. Copy `setups/qwen.template.toml` (or `setups/muse.template.toml`) to `~/.config/llm-server-indicator/setups/<name>.toml` and fill in your paths.
2. Add a `[services.<name>]` entry to `config.toml` with the new `unit` (`llm-server@<name>.service`), `display_name`, `health_url` on a new port, and a `group`.
3. `llm-server-ctl activate --service <name>`.

No new systemd unit file is needed — the template instantiates for any name. Names are validated as short alphanumeric (`^[A-Za-z0-9._@-]+$`; the setup file must be a plain file stem). Give the new setup its **own `group`** if you want it to run concurrently with `muse`/`qwen` (it must also use its own port).

## Installation

```bash
git clone https://github.com/Chippppy/llm-server llm-server
cd llm-server
./scripts/install.sh                  # preview: DRY_RUN=1 ./scripts/install.sh
```

`scripts/install.sh` (requires `cargo`, `sudo`, `systemctl`, `visudo`):

1. `cargo install --path . --locked` (builds `llm-server-ctl` and `llm-server-indicator`)
2. Installs `llm-server-ctl` to `/usr/local/bin/llm-server-ctl` — the stable absolute path the template unit's `ExecStart` calls
3. Writes `/etc/sudoers.d/llm-server-<user>` (filename sanitized to `[a-zA-Z0-9_-]`, the only charset sudo honors in `sudoers.d`) granting NOPASSWD `systemctl start|stop|status|is-active` for `llm-server.service` (exact strings) and `llm-server@<name>.service` (anchored per-verb extended regex — one unit per invocation, extra arguments impossible; requires sudo ≥ 1.9.10, which the script checks) — validated with `visudo -c`, written atomically. Review it, and delete it if you don't need passwordless control. `restart` is deliberately excluded: `stop` + `start` covers the need without giving passwordless control of the restart path
4. Installs `systemd/llm-server@.service` to `/etc/systemd/system/` with `User=` substituted to the installing user (existing unit backed up with a timestamp), then `daemon-reload`
5. Copies `setups/*.template.toml` → `~/.config/llm-server-indicator/setups/` only if the destination file does not already exist (never clobbers user specs)
6. Copies `config/default.toml` → `~/.config/llm-server-indicator/config.toml` **only if it doesn't already exist** (never overwrites user edits)
7. Optionally runs the Waybar installer (TTY prompt, or set `INSTALL_WAYBAR=1`)

**Nothing is enabled or started.** v2 deliberately has no boot autostart — start what you need with `llm-server-ctl activate`, and opt in per setup with `sudo systemctl enable llm-server@<name>.service` if you want one running at boot.

### Waybar

```bash
./scripts/install-waybar.sh           # preview: DRY_RUN=1 ./scripts/install-waybar.sh
```

Writes `waybar/llm-server-module.json` to `~/.config/waybar/modules/` and `waybar/group-llm.json` to `~/.config/waybar/groups/` (existing files backed up to `.bak`), appends `waybar/style.css` to `~/.config/waybar/style.css`, and **patches** `~/.config/waybar/config.jsonc` idempotently (backed up to `.bak` before the first edit): it adds the group include next to the module include and replaces `custom/llm-server` with `group/llm` in a modules array — see the [Waybar](#waybar) section below. If the config doesn't import the module file or list either entry, it prints the manual steps instead of guessing.

### Uninstall

```bash
./scripts/uninstall.sh
```

Stops running `llm-server@*.service` instances, removes the template unit, `/usr/local/bin/llm-server-ctl` and `/usr/local/bin/llm-server-indicator`, the sudoers file, and `~/.config/llm-server-indicator` (plus the v1 autostart desktop entry if present). The Waybar integration (module, group, and config edits) and any legacy v1 unit are left in place — uninstall does not revert the config edits; remove them manually (the installer's `~/.config/waybar/config.jsonc.bak` backup is there for that).

## Security notes

Read these before installing on a shared or networked machine:

- **Your config directory is code.** `setups/<name>.toml`'s `binary` field is `exec()`-ed by systemd. Anyone who can write `~/.config/llm-server-indicator/` can get code execution as your user. Keep the directory private (the installer writes the directory with mode `700` and `config.toml` and the setup templates with mode `600`), and don't pull that directory from untrusted dotfiles repos.
- **Never put secrets in `extra_args`.** Setup flags are passed on the `llama-server` command line, so anything in `flags.extra_args` (API keys included) is visible in `/proc/<pid>/cmdline` to your own sessions and to root. Keep credentials out of setup files entirely.
- **The sudoers grant is anchored per verb, on purpose.** The NOPASSWD entry covers every `llm-server@<name>.service` instance — that's what lets a new setup start without a new unit file or sudoers edit. sudoers(5) matches command arguments as ONE concatenated string in which `*` also matches whitespace, so an unanchored `llm-server@*.service` would match `llm-server@x.service /tmp/evil.service` and let a local user run an arbitrary unit path as root. The grant therefore uses anchored extended-regex arguments, one per verb (`^start llm-server@[A-Za-z0-9._-]+\.service$` and friends; regex command arguments require sudo ≥ 1.9.10, which the installer enforces) so exactly one unit and nothing else may follow the verb — the legacy `llm-server.service` entries are exact strings with no wildcards. It is scoped to four `systemctl` verbs (`start`/`stop`/`status`/`is-active`) and the installing user only, and instances run as that user (`NoNewPrivileges=true`). `restart` is excluded on purpose — combined with the unit exec'ing a binary path taken from your (user-writable) setup TOML, passwordless restart would let a same-user compromise keep a malicious setup alive silently; `stop` then `start` gives you the same control. If you don't need passwordless control, delete `/etc/sudoers.d/llm-server-<user>`.
- **`llama-server` has no authentication.** The default bind is `127.0.0.1`, which is still reachable by *every local user* on a multi-user box. `llm-server-ctl run` refuses to start with a non-loopback `server.host` (only `127.0.0.1`, `::1`, `localhost`) and rejects `--host`/`--port` in `flags.extra_args` (which would override the validated bind), so the server can't be exposed to the network through a setup file.
- **`install.sh` runs with full sudo.** Treat any fork of this repository as root-equivalent: clone only from the trusted source, and review the script before running it.
- Health checks (`health_url`) make plain outbound HTTP requests with no auth; point them at your own servers. A `health_url` that is neither a loopback host nor `https://` triggers a warning at startup — it is polled repeatedly, so a config from an untrusted dotfiles repo could use it as a data-exfiltration beacon.

## Migrating from v1

Existing users of the legacy single-server unit: after running `scripts/install.sh`, run `./scripts/migrate_from_v1.sh` (preview with `--dry-run`). It backs up `/etc/systemd/system/llm-server.service`, stops and disables it, removes the unit file, and reloads systemd. It is idempotent and never enables or starts any v2 unit.

## Waybar

The Waybar integration is a **drawer group** (`group/llm`) in the style of Waybar's sliding group modules: the aggregate status is always visible, and hovering over it slides out one button per model.

- `waybar/llm-server-module.json` — the group **leader**. Runs `llm-server-ctl status --all --json` every 5 s and renders the aggregate JSON directly (`return-type: "json"`):
  - **text** — the active setup with an icon (e.g. `󰍲 Qwen 3.8 27B`), or `󰐇 LLM off` when nothing is running
  - **tooltip** — one line per service: `<display name>: <state>`
  - **class** — `active` / `loading` / `unhealthy` / `inactive` (any failed/unhealthy service wins, then any activating/deactivating, then any active)
  - left click opens the indicator GUI (`llm-server-indicator --gui`)
- `waybar/group-llm.json` — the `group/llm` drawer (slides out on hover) plus two per-model buttons. Each button runs `llm-server-ctl status --service <name> --json` so it shows that model's live state, color-coded by state class.

The bundled `group-llm.json` ships with two per-model buttons (`muse` and `qwen`) matching the sample templates above; rename them (and the `--service NAME` values) to match your own setups. Button gestures (services in the same exclusive group are stopped first when toggling a peer on):

| Button | Left click | Right click |
|---|---|---|
| `muse` | Toggle `muse`: start (stopping same-group peers) or stop (`toggle --service muse`) | Stop `muse` (`stop --service muse`) |
| `qwen` | Toggle `qwen`: start (stopping same-group peers) or stop (`toggle --service qwen`) | Stop `qwen` (`stop --service qwen`) |

Styling lives in `waybar/style.css`, keyed on the state classes. If you rename services, update the `--service NAME` values in both `waybar/llm-server-module.json` and `waybar/group-llm.json`.

`scripts/install-waybar.sh` copies the module and group files, patches `~/.config/waybar/config.jsonc` idempotently (with backups): it adds the group include next to the module include and lists `group/llm` in the modules array in place of `custom/llm-server`. The project `style.css` is appended to your `~/.config/waybar/style.css` behind a marker; re-running the installer replaces the previous llm block instead of duplicating it.

## Development

```bash
cargo build
cargo test                          # unit tests + hermetic integration tests (tests/integration_test.rs)
scripts/test_install_dry_run.sh     # asserts install.sh dry-run output
```

Integration tests are hermetic: they point `XDG_CONFIG_HOME` at a temporary fixture so a machine's real config can't leak into the tests.

## Licence

[MIT](LICENSE)
