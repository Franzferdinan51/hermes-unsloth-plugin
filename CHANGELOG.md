# Changelog

## 1.1.2 — 2026-12-08

Fixes from the Codex review of 1.1.1 (every finding re-checked against
the code before fixing; one — redaction corrupting JSON — was already
guarded by the >= 8-char key rule in `_redact` and needed no change):

- **Upload denylist is now case-insensitive.** On a case-insensitive
  filesystem (macOS default), `~/.SSH/id_rsa` slipped past the
  lowercase denylist; the API-key-file comparison is case-folded too.
- **Upload reads through one `O_NOFOLLOW` descriptor** — stat and read
  on the same fd, so the validated path cannot be swapped (symlink or
  replacement) between check and read, and symlinks are refused.
- **Start and load guards fail closed.** If the status call errors or
  times out, a confirmed start (and now a confirmed load) is refused
  rather than proceeding unverified. Phase detection also falls back
  to the top-level status fields when the nested training object has
  none. Loads during an active training run are refused outright.
- **Check-then-act race narrowed** with a cross-process file lock
  around the status check + start/load calls.
- **Cancel with an explicit null `id`** is an error instead of
  silently cancelling the current job of that kind.
- **`load_model` export targets** must be relative names — absolute
  paths and `..` are refused, matching the schema.
- **`repo_id`** must be a non-empty string whenever present, not only
  when pushing to the hub.
- **Non-finite numbers** (NaN/Infinity) in Studio results are
  stringified so output stays strict JSON; in outbound configs they
  are refused before sending instead of producing an invalid request.
- **Quantization precedence:** an explicit top-level `quantization`
  now beats a nested `args.quantization_method`.
- Regression tests for the whole batch (suite is now 20 tests).

## 1.1.1 — 2026-12-08

Fixes from the Grok-Local (Qwen4-35B-A3B, LM Studio) probe review of
1.1.0 — both reproduced with probes there and re-verified here:

- **Key fragment leak at the truncation cut.** `_out`'s preview could
  slice the API key mid-string, leaving a prefix fragment (a probe
  recovered 22 of 23 characters) that whole-key redaction can't match.
  The preview now strips any key prefix (>= 6 chars) at the cut point.
- **Encoded-IP bypass of the metadata-address check.** `studio_url`
  hosts in decimal (`2852039166`), hex (`0xa9fea9fe`), or IPv4-mapped
  IPv6 (`::ffff:169.254.169.254`) form denoted 169.254.169.254 while
  passing the plain `ip_address()` check. Host literals are now
  resolved through `inet_aton` semantics — exactly the forms the
  resolver would accept — and IPv4-mapped addresses are checked as
  their mapped IPv4. Encoded loopback forms still work.
- Regression tests for both. (The review session itself hit its time
  box before delivering a full report; its remaining probe leads were
  the two above, both confirmed independently before fixing.)

## 1.1.0 — 2026-12-08

Full audit release (multi-reviewer pass: code, security, coverage,
docs/tests, plus a live `tools/list` capture from a real Studio build).
Argument shapes below are verified against that live surface.

### Fixed — tools that could not have worked against current Studio
- `unsloth_get_job` now sends the **required** `kind` (Studio has no
  default; v1.0.0's id-only call was rejected server-side) and supports
  `wait_s` (0–240) with a matching client timeout.
- `unsloth_export_model` now speaks Studio's real contract:
  `checkpoint` + `format` (`gguf|merged|lora|base`) + `save_directory`
  are required, `quantization_method` replaces the ignored
  `quantization` (the old name still works as an alias), the phantom
  `path` field is gone, extra options are allowlisted, and `hf_token`
  is refused — hub credentials belong in Studio, not in a tool call.

### Fixed — transport correctness
- SSE replies are parsed by event: progress/notification events before
  the real reply are no longer mistaken for it, and a payload split
  across several `data:` lines parses. Previously the first decodable
  `data:` line won and a notification produced a silent empty success.
- MCP `result.isError` is surfaced as an error (was returned as
  success); `structuredContent` is honoured; multiple text blocks are
  joined instead of dropping all but the first.
- Malformed envelopes (non-object body/result/content) return an error
  JSON instead of raising into the agent loop.
- Oversized results truncate into a valid JSON envelope
  (`{"truncated": true, "preview": …}`) instead of invalid JSON cut
  mid-string.
- HTTP error bodies are read: Studio's actual message (e.g. the
  dataset-root rejection) is returned as `detail` instead of a bare
  status code. Timeouts are reported as timeouts, with a
  check-before-retrying note, not as "unreachable".
- Responses are capped at 5 MiB and redirects are refused, so an
  authenticated POST is never re-targeted with the key attached.

### Fixed — safety and validation
- Every handler validates its arguments and never raises: `args=None`
  or a non-object returns an error JSON. Booleans are coerced strictly
  (`validate_only="false"` no longer silently means true).
- New confirmation gates, matching the existing START/STOP pattern:
  upload `UPLOAD`, load `LOAD`, unload `UNLOAD`, export `EXPORT`.
- `unsloth_upload_dataset` checks the file's size from `stat` *before*
  reading it (a huge file or FIFO could previously OOM/hang the agent),
  requires a regular file with a dataset extension
  (`.jsonl/.json/.csv/.parquet`), applies the cap in the unit Studio
  enforces (~3 MiB of *base64*, so ~2.25 MiB raw), refuses uploads from
  credential/config directories and of the API key file itself,
  refuses traversal filenames, and returns the local sha256 + size so
  the playbook's hash-check can actually happen.
- A real training start is refused while Studio already reports a
  training job in progress (duplicate-start guard).
- `studio_url` is validated before the key is attached: http(s) only,
  no embedded credentials/query/fragment, no link-local/metadata or
  unspecified hosts, a trailing `/mcp` is stripped instead of doubled.
- The API key is scrubbed from *every* tool output, including
  server-echoed text, MCP error details, and unparseable bodies (the
  v1.0.0 guarantee only covered locally generated errors). Key files
  must be single-line and ≤ 4 KiB to be accepted.
- `local_config.json` must be a JSON object (a list/string previously
  crashed the resolver); non-string config values are ignored.

### Fixed — Hermes integration
- `plugin.yaml`: the v1.0.0 `config:` section was not a known manifest
  field and was silently discarded by Hermes. It is now
  `config_schema:`, and `register()` actually reads it via
  `ctx.get_config()` — Hermes settings now take precedence over env
  vars and `local_config.json`, as documented.
- Registration preflights the whole registry (names, schema/handler
  agreement) before registering anything, registers the skill
  independently of the tool loop, and passes the schema description as
  the tool description (single source — no more drift).

### Added
- `unsloth_check_dataset` — Studio's `datasets check_format`: detected
  format, columns, suggested mapping, before you train on a dataset.
- `unsloth_cancel_job` — the generic gated cancel for every job kind
  (export, recipe, downloads, generation), not just training.
- `unsloth_list_tools` — a `tools/list` probe summarizing what the
  connected Studio build actually offers, for diagnosing drift.
- `unsloth_list_models` accepts `kind` / `loaded_only` / `model` /
  `source`; `unsloth_list_runs` accepts `run_id` (saved settings +
  loss curve) / `include_checkpoints` (the checkpoint names load and
  export take) / `limit` / `offset`; `unsloth_load_model` accepts
  exactly one of `model` / `checkpoint` / `export` plus `wait_s`;
  `unsloth_stop_training` accepts `save`.
- Skill: pre-flight checklist (disk budgeting, save/eval alignment,
  row-length audit), a complete worked example config + dataset row,
  monitoring and stop procedures, completion verification, and an
  Export & ship section (export → load-test where it will run → bench
  against the incumbent → promote). README: profile installs,
  verify/update/uninstall, the loopback port-collision and
  plain-HTTP-key warnings, and an honest gates explanation.
- Tests: 17 named tests (was 5 sections) covering every tool's exact
  MCP shape, all gates, SSE/result shapes, config precedence, URL
  validation, upload hardening, the export contract, truncation, and
  key redaction on every failure path; a runner that reports all
  failures instead of stopping at the first. GitHub Actions CI runs
  the suite on push. `.gitignore` now also covers `.env`, key/token
  files, and stray training data.

### Notes
- The toolset name stays `unsloth` (renaming it would break existing
  enablements); the plugin/skill namespace remains `unsloth-studio`.
- Deliberately not added: Studio's chat/image/audio/video/recipe
  tools. The plugin's job is the tuning/training control plane;
  inference belongs to the inference server, and loading media models
  through an agent toolset endangers live training runs.

## 1.0.0 — 2026-12-08
- Initial release: 11 tools wrapping the Studio MCP surface (status,
  models, datasets list/upload, gated training start/stop, run history,
  job lookup, checkpoint load/unload, export), the `unsloth-tuning`
  skill, and plain-python smoke tests.
- Transport fix (same day): send `Accept: text/event-stream` (406
  without it) and parse SSE `data:` lines, matching the proven helper.
