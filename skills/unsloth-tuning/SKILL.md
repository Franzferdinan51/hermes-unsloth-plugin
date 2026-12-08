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

1. **Register the dataset first.** Small files (<= ~3 MiB) go through
   `unsloth_upload_dataset`. Larger files must be placed *under a Studio
   dataset root* (e.g. the datasets uploads folder) and referenced by
   that path in `local_datasets`. A config pointing at an arbitrary
   absolute path outside the dataset roots is rejected at start time
   with a 400, even though validation accepts it. Verify the registered
   copy is byte-identical to your source (sha256) before training on it.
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
