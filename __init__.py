"""Unsloth Studio for Hermes: tuning + training control plane.

Wraps the Unsloth Studio backend's MCP endpoint as one Hermes toolset —
status, models, datasets (list / check / gated upload), training runs
(start gated, stop gated, generic job cancel), run/job inspection,
checkpoint loading (gated), exports (gated), and a tools/list probe —
plus a tuning skill with the start-training playbook, the export &
ship procedure, and LoRA recipe field notes.
"""

from __future__ import annotations

from pathlib import Path

from . import tools

TOOLSET = "unsloth"

# (tool name, schema constant in tools.py, handler function name)
_TOOLS = [
    ("unsloth_status", "STATUS", "studio_status"),
    ("unsloth_list_models", "LIST_MODELS", "list_models"),
    ("unsloth_list_datasets", "LIST_DATASETS", "list_datasets"),
    ("unsloth_check_dataset", "CHECK_DATASET", "check_dataset"),
    ("unsloth_upload_dataset", "UPLOAD_DATASET", "upload_dataset"),
    ("unsloth_start_training", "START_TRAINING", "start_training"),
    ("unsloth_stop_training", "STOP_TRAINING", "stop_training"),
    ("unsloth_cancel_job", "CANCEL_JOB", "cancel_job"),
    ("unsloth_list_runs", "LIST_RUNS", "list_runs"),
    ("unsloth_get_job", "GET_JOB", "get_job"),
    ("unsloth_load_model", "LOAD_MODEL", "load_model"),
    ("unsloth_unload_model", "UNLOAD_MODEL", "unload_model"),
    ("unsloth_export_model", "EXPORT_MODEL", "export_model"),
    ("unsloth_list_tools", "LIST_TOOLS", "list_tools"),
]


def _preflight() -> list:
    """Validate the whole registry before registering anything, so one
    bad entry can never leave a silent partial install behind."""
    handlers = {fn.__name__: fn for fn in tools.make_handlers()}
    names = [name for name, _, _ in _TOOLS]
    assert len(names) == len(set(names)), "duplicate tool names"
    resolved = []
    for name, schema_name, fn_name in _TOOLS:
        schema = getattr(tools, schema_name)
        assert schema["name"] == name, f"schema name mismatch for {name}"
        assert fn_name in handlers, f"missing handler {fn_name}"
        resolved.append((name, schema, handlers[fn_name]))
    return resolved


def register(ctx) -> None:
    # Hermes plugin settings, where the host provides them, take
    # precedence over env vars and local_config.json (see tools.py).
    get_config = getattr(ctx, "get_config", None)
    if callable(get_config):
        try:
            settings = {}
            for key in ("studio_url", "api_key_file"):
                value = get_config(key, None)
                if isinstance(value, str) and value.strip():
                    settings[key] = value
            tools.configure(settings)
        except Exception:
            pass  # settings are an override, never a hard dependency
    # The skill registers independently of the tool loop.
    skill = Path(__file__).parent / "skills" / "unsloth-tuning" / "SKILL.md"
    if skill.exists():
        ctx.register_skill("unsloth-tuning", skill)
    for name, schema, handler in _preflight():
        ctx.register_tool(name=name, toolset=TOOLSET, schema=schema,
                          handler=handler, description=schema["description"],
                          emoji="🦥")
