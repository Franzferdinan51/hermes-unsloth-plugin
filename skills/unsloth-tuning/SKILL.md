---
name: unsloth-tuning
description: Field guide for tuning and training models in Unsloth Studio via the unsloth-studio Hermes plugin — the start-training playbook, the config keys that matter, LoRA recipe notes, and troubleshooting. Use whenever starting, configuring, judging, or debugging a Studio training run.
---

# Unsloth Studio tuning & training — field guide

Everything here is written for the `unsloth-studio` plugin tools
(`unsloth_status`, `unsloth_start_training`, …), which drive the Studio
backend's MCP endpoint. The same rules apply if you drive Studio's UI by
hand.

## The start-training playbook (proven end-to-end)

1. **Register the dataset first.** Small files (<= ~2.25 MiB raw —
   Studio caps the *base64* payload at ~3 MiB) go through
   `unsloth_upload_dataset` (gated: `confirm="UPLOAD"`; it returns the
   local file's sha256 — the hash you compare is of your source, and
   Studio's reply gives you the registered id/ref). Larger files must
   be placed *under a Studio dataset root* (e.g. the datasets uploads
   folder) and referenced by that path in `local_datasets`. A config
   pointing at an arbitrary absolute path outside the dataset roots is
   rejected at start time with a 400, even though validation accepts
   it. Verify the registered copy is byte-identical to your source
   (sha256) before training on it, then run `unsloth_check_dataset`
   on it: the detected columns and suggested mapping must match what
   your config assumes, or the run trains on the wrong fields.
2. **Every run carries an eval file.** Set `local_eval_datasets` and
   `eval_steps`. A run without an eval file cannot be judged and should
   be treated as invalid. The eval set must have zero overlap with the
   training set and with any benchmark you use as a ship gate — check
   for exact *and* near duplicates, and fail loudly if any leak in.
3. **Validate, then start.** Call `unsloth_start_training` with
   `validate_only=true` and read the normalized echo (defaults like
   `save_steps` and the optimizer appear there — surprises live in the
   echo, not in your config). Only then start for real
   (`validate_only=false`, `confirm="START"`).
4. **One job at a time.** Studio has a single training slot; a second
   start while a job runs returns 409. Chain work, never race it.
5. **Follow with `unsloth_status`.** A healthy run reaches
   `phase: "training"` and steps advance; watch the *eval* loss curve
   (first / middle / final / where it plateaus), not just train loss.
6. **Judge checkpoints on held-out work, not on loss.** Bench the
   eval-min checkpoint *and* the final checkpoint — the final one
   regularly benches better than the eval-min one, because eval loss
   measures fit to the eval answers' phrasing while later training
   consolidates the underlying knowledge. Half-scaled adapters
   (merging at 0.5 strength) have repeatedly scored *worse*, not
   safer — don't reach for them as a default.
7. **Verify completion, then find the checkpoints.**
   `unsloth_list_runs` with your run's `run_id` returns its saved
   settings and loss curve — confirm the run actually finished (status,
   final step) before judging anything. The checkpoint names that
   `unsloth_load_model` and `unsloth_export_model` take come from
   `unsloth_list_runs` with `include_checkpoints=true`:
   `"<run folder>"` for the final weights, `"<run folder>/checkpoint-N"`
   for a step checkpoint. Never guess a checkpoint path.

## Before you start — pre-flight

- **Disk budget.** Studio reconstructs the model on its *home volume*
  before training, and every saved checkpoint is a full copy of the
  adapter/weights. Estimate: (checkpoint size × number of checkpoints
  retained) + model reconstruction space + the eventual export, and
  confirm the home volume's free space covers it with margin *before*
  starting. Space on other drives does not help the reconstruction
  step. Never delete old checkpoints, runs, or exports to make room
  without the owner's explicit per-item confirmation.
- **Align saves and evals.** Set `save_steps` equal to `eval_steps` so
  every checkpoint carries a score, and know your total steps
  (rows ÷ effective batch × epochs) before you start — checkpoint
  selection later depends on it.
- **Audit row lengths.** `max_seq_length` must cover your longest
  rows; silent truncation teaches truncated behavior.
- **One complete example config** (messages-format JSONL, BF16 LoRA,
  eval wired — adapt the names, keep the shape):

```json
{
  "model_name": "/path/to/base-model",
  "project_name": "my-model-v1",
  "training_type": "LoRA/QLoRA",
  "load_in_4bit": false,
  "max_seq_length": 2048,
  "local_datasets": ["<uploads path or dataset ref from registration>"],
  "format_type": "auto",
  "num_epochs": 1,
  "max_steps": 0,
  "learning_rate": "2e-4",
  "lr_scheduler_type": "linear",
  "warmup_steps": 10,
  "weight_decay": 0.0,
  "random_seed": 42,
  "batch_size": 2,
  "gradient_accumulation_steps": 4,
  "lora_r": 32,
  "lora_alpha": 64,
  "lora_dropout": 0.0,
  "train_on_completions": true,
  "packing": false,
  "finetune_vision_layers": false,
  "finetune_language_layers": true,
  "finetune_attention_modules": true,
  "finetune_mlp_modules": true,
  "local_eval_datasets": ["<uploads path or ref for the eval file>"],
  "eval_steps": 25,
  "save_steps": 25
}
```

  A dataset row is one JSON object per line, e.g.
  `{"messages": [{"role": "user", "content": "…"}, {"role": "assistant", "content": "…"}]}`.
  Hash what you registered: `shasum -a 256 <file>` and compare with the
  sha256 `unsloth_upload_dataset` returns for the local file.

## While it runs — and when to stop

- Poll `unsloth_status` every few minutes (not seconds): phase, step
  advance, and the *eval* loss at first / middle / latest readings are
  what you log. A run is **healthy** while steps advance and losses are
  finite. For a long job, `unsloth_get_job` with `kind="training"` and
  `wait_s=50` is cheaper than polling.
- **Stop a run only when it is wedged or wrong**, never on a guess:
  no step advance across several polls, NaN/inf loss, an OOM/crash in
  the run record, or you discover the dataset/config was wrong — or
  the owner orders it. Procedure: note the `job_id` from
  `unsloth_status`, call `unsloth_stop_training` with
  `confirm="STOP"` (it saves a checkpoint unless `save=false`), then
  verify the phase cleared. A crash gets a root cause and a fix
  *before* any restart. Other job kinds (a stuck export, a download)
  are cancelled with `unsloth_cancel_job`, same gate.
- If a start or export call times out, **do not retry blindly** — the
  call may have taken effect. Read `unsloth_status` /
  `unsloth_list_runs` / `unsloth_get_job` first. (The plugin also
  refuses a real start while Studio already reports a training job in
  progress.)

## Export & ship — the post-training half

1. **Export the winning checkpoint** with `unsloth_export_model`
   (`confirm="EXPORT"`): `checkpoint` from step 7 above, `format` one
   of `gguf` / `merged` / `lora` / `base`, and `save_directory` — a
   single folder *name* under Studio's exports folder. For GGUF,
   `quantization_method` is one name or a list (Studio defaults to
   Q4_K_M; IQ quants need `imatrix=true`). Follow the job with
   `unsloth_get_job` kind `"export"`.
2. **Load-test the artifact where it will actually run.** An export is
   not a model until it loads, under its own name, in the target
   runtime (e.g. a GGUF in your inference server): check the chat
   template, tokenizer, and architecture survive conversion, and run a
   real prompt through it. To smoke-test a checkpoint inside Studio
   itself, `unsloth_load_model` (`confirm="LOAD"`) — never while a
   training run is active (they share memory), and
   `unsloth_unload_model` (`confirm="UNLOAD"`) when you're done.
3. **Bench it there, against the incumbent.** Same held-out bench, in
   the target harness, trained artifact vs. the model it would
   replace. A score for the base model is never a score for the
   trained one.
4. **Only then promote it** — and never swap files over a working
   model's name before the replacement has passed steps 2–3 under a
   name of its own.

## Config keys that matter

The config is Studio's worker format; unknown keys are silently
ignored, which is why step 3 (read the echo) matters.

| Key | Notes |
| --- | --- |
| `model_name` | A Hugging Face repo id, or a **local path** to the base model. A local path loads directly from disk; a repo id resolves through the HF cache. |
| `project_name` | Output/run name. |
| `training_type` | `"LoRA/QLoRA"` for adapter runs. |
| `load_in_4bit` | `false` for BF16 LoRA on capable hardware. |
| `max_seq_length` | Must cover your longest rows — audit row lengths first; silent truncation teaches truncated behavior. |
| `local_datasets` | Paths under a dataset root (see playbook step 1). |
| `format_type` | `"auto"` for messages-format JSONL. |
| `num_epochs` + `max_steps: 0` | `max_steps: 0` lets epochs govern. |
| `learning_rate` | A string, e.g. `"2e-4"`. |
| `lr_scheduler_type` | `linear` decayed across the *full* run length is a reliable default for small-domain SFT. |
| `warmup_steps`, `weight_decay`, `random_seed` | Set them explicitly; don't inherit surprises. |
| `batch_size` x `gradient_accumulation_steps` | Their product is the effective batch. |
| `lora_r` / `lora_alpha` / `lora_dropout` | See recipe notes below. |
| `train_on_completions` | `true` keeps the loss on answers, not prompts. Verify your Studio build actually applies the completion mask (this has silently broken in some builds) by sampling masked cases before trusting it. |
| `packing` | `false` keeps completion-only loss honest. |
| `finetune_vision_layers` | `false` freezes vision on VLMs — photo failures are usually knowledge failures; teach them with text and leave the vision tower alone. |
| `finetune_language_layers` / `finetune_attention_modules` / `finetune_mlp_modules` | Target switches. For knowledge work, include the MLP modules, not just attention. |
| `local_eval_datasets` + `eval_steps` | The eval wiring from playbook step 2. Keep `eval_steps` equal to `save_steps` so every checkpoint has a score. |
| `save_steps` (+ `save_total_limit`) | Checkpoint cadence and retention. Retention is a disk decision: every kept checkpoint is a full copy — budget for (size × count) in the pre-flight, and never delete old checkpoints without the owner's word. |

## LoRA recipe notes (small-domain SFT, learned the hard way)

- **Rank:** r32 / alpha 64 across all linear layers (attention *and*
  MLP) is a strong default for teaching new facts to a small model.
  Much higher ranks can collapse retention of the base model's skills.
- **Paraphrase is the biggest data lever:** the same fact in 3–5
  different phrasings generalizes far better than one phrasing repeated.
  QA form beats summaries, which beat raw text dumps.
- **Don't force unknown facts.** Rows that teach a model to assert
  things it has no basis for measurably increase confabulation
  elsewhere. Teach "check the source / say you don't know" behavior
  alongside the facts.
- **Calculations need worked steps,** not just final answers, and every
  computed row should be recomputed independently before it ships —
  a wrong number in training data is a wrong answer forever.
- **Train loss is not a quality signal.** Very low train loss on narrow
  data mostly means memorization. Eval loss on genuinely held-out,
  independently authored rows is the signal — and even it is noisy on
  small eval sets, so bench before believing.
- **Rising eval late in a run is data, not a fault.** Don't early-stop
  on the first rise; bench the checkpoints and let the bench decide.
- **Fact tables need one source of truth.** When train and eval data
  are generated separately, shared reference tables (thresholds,
  ladders, conversion charts) must come from a single canonical
  function, or the two will quietly contradict each other.

## Troubleshooting

| Symptom | Cause / fix |
| --- | --- |
| HTTP 405 from the MCP endpoint | Missing trailing slash — the endpoint is `/mcp/`, not `/mcp`. (The plugin handles this.) |
| HTTP 404 from the MCP gate | MCP is not enabled in Studio. Enable it in Studio's settings; no restart needed. |
| HTTP 401 | Missing or wrong API key. A **full-access** key is required; workflow/inference-only keys are rejected. |
| HTTP 406 | The client didn't accept `text/event-stream`. (The plugin handles this; seeing it means something else is calling the endpoint.) |
| The endpoint answers but doesn't look like Studio | Another service may share the port on loopback (a common :8888 collision). Point `studio_url` at the address Studio actually binds. `unsloth_list_tools` shows what the endpoint really offers. |
| A tool's arguments are rejected by a newer/older Studio | Studio's surface drifts between builds. Call `unsloth_list_tools` and compare the live required/properties with what you sent before retrying. |
| HTTP 409 | A job is already running. Wait for it; chain, don't race. |
| Start fails: dataset path must be under a dataset root | The config points outside the dataset roots. Register the dataset properly (playbook step 1). |
| Job dies: no space left on device | Studio reconstructs the model on its home volume before training. Free space on that volume; space on other drives doesn't help this step. |
| Studio UI card shows a stale project/model label | Known visual glitch for API-started runs. Trust `unsloth_list_runs` and the run record, not the card's label. |
| A start request seems to vanish | Read `unsloth_list_runs` and `unsloth_status` before retrying — the first request may have queued a job. |

## Hard rules

- Never stop a healthy run (`unsloth_stop_training` is gated for a
  reason). A crash gets a root cause and a fix *before* any restart —
  a restart without a fix is not a fix.
- Never train from a config you haven't validated, on a dataset you
  haven't hash-checked, or without an eval file.
- Test a trained checkpoint where it will actually be used before
  declaring it the winner; a score for the base model is never a
  score for the trained one.
