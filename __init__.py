"""Unsloth Studio for Hermes: tuning + training control plane.

Wraps the Unsloth Studio backend's MCP endpoint as one Hermes toolset —
status, models, datasets, training runs (start gated, stop gated),
checkpoint loading, and exports — plus a tuning skill with the
start-training playbook and LoRA recipe field notes.
"""

from __future__ import annotations

from pathlib import Path

from . import tools

TOOLSET = "unsloth"

_TOOLS = [
    ("unsloth_status", "STATUS", "studio_status",
     "Studio status: training phase/step/loss + hardware"),
    ("unsloth_list_models", "LIST_MODELS", "list_models",
     "List models Studio knows about"),
    ("unsloth_list_datasets", "LIST_DATASETS", "list_datasets",
     "List registered datasets"),
    ("unsloth_upload_dataset", "UPLOAD_DATASET", "upload_dataset",
     "Upload a small dataset file (<= ~3 MiB) into Studio"),
    ("unsloth_start_training", "START_TRAINING", "start_training",
     "Validate or start a training run (real start gated: confirm='START')"),
    ("unsloth_stop_training", "STOP_TRAINING", "stop_training",
     "Stop a training run (gated: confirm='STOP')"),
    ("unsloth_list_runs", "LIST_RUNS", "list_runs",
     "Training run history: status, final step/loss, errors"),
    ("unsloth_get_job", "GET_JOB", "get_job",
     "Look up one job by id"),
    ("unsloth_load_model", "LOAD_MODEL", "load_model",
     "Load a model or checkpoint in Studio"),
    ("unsloth_unload_model", "UNLOAD_MODEL", "unload_model",
     "Unload the currently loaded model"),
    ("unsloth_export_model", "EXPORT_MODEL", "export_model",
     "Export a trained checkpoint (e.g. to GGUF)"),
]


def register(ctx) -> None:
    handlers = tools.make_handlers()
    by_fn = {fn.__name__: fn for fn in handlers}
    for name, schema_name, fn_name, desc in _TOOLS:
        ctx.register_tool(name=name, toolset=TOOLSET,
                          schema=getattr(tools, schema_name),
                          handler=by_fn[fn_name], description=desc,
                          emoji="🦥")
    skill = Path(__file__).parent / "skills" / "unsloth-tuning" / "SKILL.md"
    if skill.exists():
        ctx.register_skill("unsloth-tuning", skill)
