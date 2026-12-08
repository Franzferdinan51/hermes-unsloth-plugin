---
name: system-resource-awareness
description: Check live capacity before local model work.
version: 1.0.0
author: Hermes
license: MIT
metadata:
  hermes:
    tags: [Unsloth, LM-Studio, Memory, Storage, Resource-Planning]
---

# System resource awareness for local model work

Use before model loading, training, dataset staging, checkpointing, export, or other work that competes for local compute or storage. Hardware and capacity vary by host; obtain a fresh census before every expensive operation. Keep personal host identifiers and machine-specific thresholds in local configuration, not this portable profile skill.

## Read-only preflight

1. **LM Studio serving state:** run `lms ps --json` and record every loaded identifier, type, model size, context length, parallelism, TTL, and status. `generating` / `processingPrompt` means the model is in use; do not unload it. Check `lms server status --json`. `~/.hermes/scripts/env-probe.sh` may provide a fast inventory when present; use it without `--brain`.
2. **Studio state:** call the plugin's read-only status/runs/models tools if available. For direct Studio MCP, discover current names with `tools/list` (recent versions include `studio_status`, `list_training_runs`, and `list_models`). Confirm no training/gate job is active and identify Studio's current model and reported hardware/memory. Read-only checks do not grant permission to start, stop, load, or unload.
   Resolve the backend port from `~/.unsloth/studio/run/desktop_backend.json` and verify its listener/PID before calling it; never assume port 8888 is Studio or trust a health response from an unverified service. Keep the API key in `UNSLOTH_STUDIO_API_KEY` or the protected key-file mechanism; check presence/permissions only, never print or copy its value. Recommend revoking/rotating any key pasted into chat.
3. **Memory and CPU:** use `top -l 1 -o mem -n 25` for `PhysMem` used/wired/unused and the largest process footprints; take a second CPU sample if current CPU load matters. Compare these raw values with `env-probe.sh` reclaimable estimates and Studio telemetry. If they materially disagree, report both and treat capacity as uncertain; don't count memory as available if reclaiming it requires disrupting a process or unloading an in-use model. Do not use RSS or VSZ as the memory-footprint measure. Identify large or busy processes by PID, command, and working directory; include active benchmarks/evaluations as competing workloads, and never kill them to free resources.
4. **Disk:** run `df -h` against the actual model cache, dataset source and staging directory, Studio outputs/checkpoints, and export destination. Estimate peak temporary and final space, including model reconstruction, duplicated datasets, checkpoints, optimizer state, and exported artifacts. Require a safety margin above that peak.
5. **Estimate before load:** when available, run `lms load <model> --estimate-only -y` with the intended context length and parallelism. Weight-file size is only a lower bound; context KV cache and concurrent requests add memory.
6. **Apple Silicon/backend:** unified memory is shared by CPU and accelerators. Current official Unsloth requirements document Studio training on Mac through MLX, but verify the installed Studio version and exact model/method support. Do not apply NVIDIA VRAM tables or CUDA estimates directly to Mac training.

## Local guardrails

- Apply explicit host-local memory floors; do not copy another machine's thresholds as universal limits. If policy is absent, the memory probe is ambiguous, or live counters materially disagree, report the raw measurements and defer new high-memory work rather than guess. Never treat estimated reclaimable memory as automatic clearance when it requires unloading a model or disrupting a process.
- Never infer usable memory from total RAM, model file size, or `memory_pressure` free percentage alone. Recheck after any crash, OOM, new model load, context/parallelism change, or long-running training job.
- If memory is tight, propose alternatives such as shorter sequences, lower microbatch, gradient accumulation, adapter tuning rather than full fine-tuning, or a smaller smoke-test subset. Verify the installed Studio version supports each setting; do not change the run config silently.
- If storage is insufficient or the peak is unknown, do not download, copy, launch, checkpoint, or export. Ask which data/model/artifact may be moved or cleaned; do not delete files to make room on your own.
- Never kill LM Studio, the Unsloth backend, its workers, an active training/gate job, or a user-facing session to reclaim resources. Never unload a model used by a live/generating session. If protected workloads cause pressure, report the census and ask the user which workload to defer.
- Do not start a second Studio training job while one is active. The training tool's confirmation gate is not a substitute for explicit user authorization, a written plan, validated configuration, data/eval gates, or local run-program rules.

## Reporting

State the timestamp, hardware baseline, live RAM/CPU and disk evidence, loaded models and active Studio jobs, estimate assumptions, and whether the operation is safe, blocked, or needs a user decision. Separate observed readings from forecasts. Never present a past capacity snapshot as current.
