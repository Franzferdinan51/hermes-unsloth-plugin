# Unsloth Studio for Hermes

A Hermes plugin (v1.1.1, requires Hermes ≥ 0.22.2, Python ≥ 3.10) that
puts the whole Unsloth Studio tuning and training workflow in your
agent's hands: status, models, datasets, training runs, jobs, checkpoint
loading, and exports — plus a tuning skill with the start-training
playbook, the export & ship procedure, and LoRA recipe field notes.

It talks to the Studio backend's MCP endpoint (`POST <studio_url>/mcp/`,
JSON-RPC `tools/call`) using only the Python standard library. No Python
dependencies, nothing to pip install — but it does need a running Studio
with MCP enabled and a full-access API key (see Configure).

## Install

Clone this repo into your Hermes plugins directory:

```bash
git clone https://github.com/Franzferdinan51/hermes-unsloth-plugin \
  ~/.hermes/plugins/unsloth-studio
```

For a specific Hermes profile, clone into that profile instead — each
profile loads its own copy, with its own `local_config.json` / settings:

```bash
git clone https://github.com/Franzferdinan51/hermes-unsloth-plugin \
  ~/.hermes/profiles/<profile>/plugins/unsloth-studio
```

Restart Hermes (or its gateway) so the plugin loads. The plugin
registers the `unsloth` toolset and the `unsloth-tuning` skill.
**Verify it worked:** after the restart, ask the agent for
`unsloth_status` — a Studio-shaped reply (or a clean "no API key" /
"unreachable" error) means the plugin registered. Update later with
`git pull` in the plugin directory + a restart; uninstall by deleting
the directory + a restart.

## Configure

You need two things: your Studio backend's URL and a **full-access**
Studio API key (create one in Studio under Settings → API; workflow and
inference-only keys are rejected by the MCP gate). MCP must be enabled
in Studio.

Nothing is stored in this repo. At call time the plugin resolves
(first hit wins):

| Setting | Resolution order |
| --- | --- |
| Studio URL | Hermes plugin settings (`studio_url`) → `$UNSLOTH_STUDIO_URL` → `studio_url` in `local_config.json` → `http://127.0.0.1:8888` |
| Key file | Hermes plugin settings (`api_key_file`) → `$UNSLOTH_STUDIO_API_KEY_FILE` → `api_key_file` in `local_config.json` → `~/.unsloth/studio-api-key` |
| API key | `$UNSLOTH_STUDIO_API_KEY` → the key file above |

To use a `local_config.json`, copy `local_config.example.json`, edit it,
and leave it next to the plugin code — it is git-ignored and never
leaves your machine. There is deliberately **no `api_key` field**: keys
come from the environment or a key file only. Set `studio_url` to the
**base** URL (the plugin appends `/mcp/` itself). Keep the key file
readable only by you (`chmod 600`). The key is read at call time, is
scrubbed out of every tool output, and is never logged or returned.

Two configuration traps worth knowing:

- **Loopback port collisions.** The default is `http://127.0.0.1:8888`.
  If another service on the same machine also listens on that port,
  loopback may reach the neighbor, not Studio. Point `studio_url` at
  the address Studio actually binds (often a LAN or VPN address).
- **Plain HTTP on a network address** sends the API key unencrypted
  unless the network itself is encrypted (e.g. a VPN tunnel). Prefer
  `https://` where Studio offers it, and know which networks your key
  crosses. The plugin refuses non-HTTP(S) URLs, URLs with embedded
  credentials, and link-local/metadata addresses before any key is sent,
  and it never follows redirects with the key attached.

## Tools

| Tool | What it does |
| --- | --- |
| `unsloth_status` | Training phase, step, total steps, loss, active job, hardware. |
| `unsloth_list_models` | Models Studio knows about; optional kind / loaded-only / single-model (with training defaults) / catalog lookups. |
| `unsloth_list_datasets` | Registered datasets (id, label, ref). |
| `unsloth_check_dataset` | A dataset's detected format, columns, and suggested column mapping — check before training on it. |
| `unsloth_upload_dataset` | Upload a small dataset file (<= ~2.25 MiB raw) into Studio. Gated: `confirm="UPLOAD"`. Returns the local sha256 for verification. |
| `unsloth_start_training` | Validate (default) or start a run. Real starts are gated: `confirm="START"`, and refused while a run is already in progress. |
| `unsloth_stop_training` | Stop a training run by job id. Gated: `confirm="STOP"`. |
| `unsloth_cancel_job` | Cancel any Studio job by kind (export, recipe, downloads, generation…). Gated: `confirm="STOP"`. |
| `unsloth_list_runs` | Run history: status, final step/loss, errors — plus, per run, its settings/loss curve (`run_id`) and every checkpoint name (`include_checkpoints`). |
| `unsloth_get_job` | Look up one job — `kind` is required; follow long jobs with `wait_s` instead of polling. |
| `unsloth_load_model` | Load a model, checkpoint, or export in Studio (exactly one target). Gated: `confirm="LOAD"`. |
| `unsloth_unload_model` | Unload the loaded model (or every kind with `kind="all"`). Gated: `confirm="UNLOAD"`. |
| `unsloth_export_model` | Export a checkpoint (`gguf` / `merged` / `lora` / `base`) into a named folder under Studio's exports. Gated: `confirm="EXPORT"`. Follow with `unsloth_get_job` kind `export`. |
| `unsloth_list_tools` | The tools this Studio build's MCP endpoint actually offers, with their required arguments — for diagnosing surface drift. |

The gates mirror the cost of a mistake: validation and all reads are
always free, but starting training, stopping/cancelling work,
uploading a file, loading/unloading a model, and exporting each need an
explicit confirmation word from the caller, so an agent can't do any of
them on a guess. They are accident guards, not authorization — the
caller is the agent itself, so treat them as seatbelts, not locks.

Argument shapes are verified against a live Studio `tools/list`
(2026-12-08): `get_job` requires `kind`; `export_model` requires
`checkpoint` + `format` + `save_directory` and takes
`quantization_method`; checkpoint names come from `unsloth_list_runs`
with `include_checkpoints=true`.

## The tuning skill

`skills/unsloth-tuning/SKILL.md` ships with the plugin and covers:

- the start-training playbook (register + hash-check the dataset,
  format-check it, an eval file on every run, validate → read the echo
  → start, one job at a time, judge checkpoints on held-out benches —
  eval-min *and* final), with a complete worked example config
- a pre-flight checklist (disk budgeting, save/eval step alignment,
  row-length audit) and the monitoring / completion-verification loop
- the export & ship procedure: export → load-test the artifact where
  it will actually run → bench it there against the incumbent → only
  then promote it
- when stopping a run is right, and the stop procedure
- the config keys that matter, and why unknown keys make the
  validation echo worth reading
- LoRA recipe notes: rank/alpha, paraphrase as the biggest data lever,
  worked steps for calculations, why train loss isn't a quality signal
- troubleshooting: 401/404/405/406/409, dataset-root rejections, disk
  space, the stale UI label glitch

## Tests

```bash
python3 tests/test_plugin.py
```

Plain Python, no pytest and no Hermes install needed. Covers the
registration shape and manifest/README consistency, config precedence,
URL validation, all seven safety gates (refusals make zero transport
calls), exact MCP request shapes for every tool via a stubbed
transport, SSE parsing, the export contract, upload hardening, and
that the API key never appears in tool output on any failure path.
CI runs the same command on every push.

## Changelog

See [CHANGELOG.md](CHANGELOG.md). The version in `plugin.yaml` is the
release version; bump it (and the changelog) with every release.

## License

MIT
