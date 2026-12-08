# Unsloth Studio for Hermes

A Hermes plugin that puts the whole Unsloth Studio tuning and training
workflow in your agent's hands: status, models, datasets, training runs,
checkpoint loading, and exports — plus a tuning skill with the
start-training playbook and LoRA recipe field notes.

It talks to the Studio backend's MCP endpoint (`POST <studio_url>/mcp/`,
JSON-RPC `tools/call`) using only the Python standard library. No
dependencies, nothing to pip install.

## Install

Clone this repo into your Hermes plugins directory:

```bash
git clone https://github.com/Franzferdinan51/hermes-unsloth-plugin \
  ~/.hermes/plugins/unsloth-studio
```

Restart Hermes (or its gateway) so the plugin loads. The plugin
registers the `unsloth` toolset and the `unsloth-tuning` skill.

## Configure

You need two things: your Studio backend's URL and a **full-access**
Studio API key (create one in Studio under Settings → API; workflow and
inference-only keys are rejected by the MCP gate). MCP must be enabled
in Studio.

Nothing is stored in this repo. At call time the plugin resolves:

| Setting | First hit wins |
| --- | --- |
| Studio URL | `$UNSLOTH_STUDIO_URL` → `studio_url` in `local_config.json` → `http://127.0.0.1:8888` |
| API key | `$UNSLOTH_STUDIO_API_KEY` → key file below |
| Key file | `$UNSLOTH_STUDIO_API_KEY_FILE` → `api_key_file` in `local_config.json` → `~/.unsloth/studio-api-key` |

To use a `local_config.json`, copy `local_config.example.json`, edit it,
and leave it next to the plugin code — it is git-ignored and never
leaves your machine. Keep the key file readable only by you
(`chmod 600`). The key is read at call time and is never logged,
returned by a tool, or embedded in an error message.

> Note: point `studio_url` at the address your Studio backend actually
> listens on. If Studio shares a machine with other services on the
> same port, make sure the URL resolves to Studio, not a neighbor.

## Tools

| Tool | What it does |
| --- | --- |
| `unsloth_status` | Training phase, step, total steps, loss, active job, hardware. |
| `unsloth_list_models` | Models Studio knows about. |
| `unsloth_list_datasets` | Registered datasets (id, label, ref). |
| `unsloth_upload_dataset` | Upload a small dataset file (<= ~3 MiB) into Studio. |
| `unsloth_start_training` | Validate (default) or start a run. Real starts are gated: `confirm="START"`. |
| `unsloth_stop_training` | Stop a run by job id. Gated: `confirm="STOP"`. |
| `unsloth_list_runs` | Run history: status, final step/loss, errors. |
| `unsloth_get_job` | Look up one job by id. |
| `unsloth_load_model` | Load a model or a run's `checkpoint-N` in Studio. |
| `unsloth_unload_model` | Unload the loaded model. |
| `unsloth_export_model` | Export a trained checkpoint (e.g. to GGUF). |

The gates mirror the cost of a mistake: validation is always free, but
starting training and stopping a run both need an explicit confirmation
word from the caller, so an agent can't do either on a guess.

## The tuning skill

`skills/unsloth-tuning/SKILL.md` ships with the plugin and covers:

- the start-training playbook (register + hash-check the dataset, an
  eval file on every run, validate → read the echo → start, one job at
  a time, judge checkpoints on held-out benches — eval-min *and* final)
- the config keys that matter, and why unknown keys make the
  validation echo worth reading
- LoRA recipe notes: rank/alpha, paraphrase as the biggest data lever,
  worked steps for calculations, why train loss isn't a quality signal
- troubleshooting: 401/404/405/409, dataset-root rejections, disk
  space, the stale UI label glitch

## Tests

```bash
python3 tests/test_plugin.py
```

Plain Python, no pytest and no Hermes install needed. Covers the
registration shape, both safety gates, config defaults carrying nothing
site-specific, the MCP request shape (via a stubbed transport), and
that the API key never appears in tool output.

## License

MIT
