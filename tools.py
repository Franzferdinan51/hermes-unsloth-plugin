"""Unsloth Studio tool schemas and handlers.

Drives the Unsloth Studio backend through its MCP endpoint
(POST <studio_url>/mcp/, JSON-RPC tools/call) using only the Python
standard library. Handlers take (args, **kwargs) and always return a
JSON string; they never raise into the agent loop.

Configuration (first hit wins; nothing personal ships in this repo):
- Studio URL: $UNSLOTH_STUDIO_URL, else `studio_url` in
  local_config.json next to this file, else http://127.0.0.1:8888
- API key: $UNSLOTH_STUDIO_API_KEY, else the key file at
  $UNSLOTH_STUDIO_API_KEY_FILE / `api_key_file` in local_config.json /
  ~/.unsloth/studio-api-key. The key is read at call time and is never
  logged, returned, or embedded in an error message.

Safety gates, mirroring the cost of a mistake:
- unsloth_start_training with validate_only=false needs confirm="START"
  (validation with validate_only=true is always free).
- unsloth_stop_training needs confirm="STOP" — a healthy run should
  never be stopped on a guess.
"""

from __future__ import annotations

import base64
import json
import os
import urllib.error
import urllib.request
from pathlib import Path

MAX_TEXT = 20000
UPLOAD_CAP_BYTES = 3 * 1024 * 1024  # Studio's per-call base64 cap (~3 MiB)


# ---------------------------------------------------------------- config

def _local_config() -> dict:
    try:
        p = Path(__file__).parent / "local_config.json"
        if p.exists():
            return json.loads(p.read_text())
    except Exception:
        pass
    return {}


def _studio_url() -> str:
    url = os.environ.get("UNSLOTH_STUDIO_URL") or _local_config().get("studio_url")
    return (url or "http://127.0.0.1:8888").rstrip("/")


def _api_key() -> str | None:
    key = os.environ.get("UNSLOTH_STUDIO_API_KEY")
    if key:
        return key.strip()
    path = (os.environ.get("UNSLOTH_STUDIO_API_KEY_FILE")
            or _local_config().get("api_key_file")
            or "~/.unsloth/studio-api-key")
    try:
        p = Path(path).expanduser()
        if p.exists():
            return p.read_text().strip()
    except Exception:
        pass
    return None


# ---------------------------------------------------------------- transport

def _mcp_call(tool: str, arguments: dict) -> dict:
    """One JSON-RPC tools/call against the Studio MCP endpoint."""
    key = _api_key()
    if not key:
        return {"error": "no Studio API key found: set UNSLOTH_STUDIO_API_KEY "
                         "or place a full-access key in ~/.unsloth/studio-api-key"}
    url = _studio_url() + "/mcp/"  # trailing slash required (405 without)
    payload = json.dumps({
        "jsonrpc": "2.0", "id": 1, "method": "tools/call",
        "params": {"name": tool, "arguments": arguments},
    }).encode()
    req = urllib.request.Request(url, data=payload, method="POST")
    req.add_header("Content-Type", "application/json")
    # The MCP gate answers 406 without the event-stream accept type.
    req.add_header("Accept", "application/json, text/event-stream")
    req.add_header("Authorization", f"Bearer {key}")
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            raw = resp.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as e:
        hints = {
            401: "API key missing/invalid — a full-access key is required",
            404: "MCP endpoint not found — is MCP enabled in Studio?",
            405: "method not allowed — the endpoint needs the trailing slash",
            406: "not acceptable — the client must accept text/event-stream",
            409: "a job is already in progress — Studio runs one job at a time",
        }
        return {"error": f"Studio HTTP {e.code}", "hint": hints.get(e.code, "")}
    except Exception as e:  # connection errors etc. — key never appears here
        return {"error": f"Studio unreachable at {_studio_url()}: {type(e).__name__}"}
    body = _parse_rpc_body(raw)
    if body is None:
        return {"error": "unparseable Studio response", "raw": raw[:500]}
    if "error" in body:
        return {"error": "Studio MCP error", "detail": body["error"]}
    result = body.get("result", {})
    # MCP results carry text content blocks; prefer parsed JSON.
    for block in result.get("content", []) or []:
        if block.get("type") == "text":
            try:
                return json.loads(block["text"])
            except Exception:
                return {"text": block["text"][:MAX_TEXT]}
    return result if isinstance(result, dict) else {"result": result}


def _parse_rpc_body(raw: str):
    """Studio may answer with plain JSON or an SSE stream of data: lines."""
    for line in raw.splitlines():
        line = line.strip()
        if line.startswith("data:"):
            try:
                return json.loads(line[5:])
            except Exception:
                pass
    try:
        return json.loads(raw)
    except Exception:
        return None


def _out(obj) -> str:
    return json.dumps(obj, indent=2)[:MAX_TEXT]


# ---------------------------------------------------------------- handlers

def studio_status(args, **kwargs):
    return _out(_mcp_call("studio_status", {}))


def list_models(args, **kwargs):
    return _out(_mcp_call("list_models", {}))


def list_datasets(args, **kwargs):
    return _out(_mcp_call("datasets", {"action": "list"}))


def upload_dataset(args, **kwargs):
    path = Path(str(args.get("path", ""))).expanduser()
    if not path.exists():
        return _out({"error": f"file not found: {path}"})
    data = path.read_bytes()
    if len(data) > UPLOAD_CAP_BYTES:
        return _out({"error": f"{path.name} is {len(data)} bytes; Studio's upload "
                              f"cap is ~{UPLOAD_CAP_BYTES}. Place the file under a "
                              "Studio dataset root instead and reference its path "
                              "in the training config."})
    return _out(_mcp_call("datasets", {
        "action": "upload",
        "filename": args.get("filename") or path.name,
        "data_base64": base64.b64encode(data).decode(),
    }))


def start_training(args, **kwargs):
    config = args.get("config")
    if isinstance(config, str):
        try:
            config = json.loads(config)
        except Exception:
            return _out({"error": "config string is not valid JSON"})
    if not isinstance(config, dict) or not config:
        return _out({"error": "a non-empty training config object is required"})
    validate_only = bool(args.get("validate_only", True))
    if not validate_only and args.get("confirm") != "START":
        return _out({"error": "refusing to start training without confirmation: "
                              "pass confirm='START' (or validate_only=true to "
                              "check the config first — validation is free)"})
    return _out(_mcp_call("start_training", {
        "config": config,
        "kind": args.get("kind", "llm"),
        "validate_only": validate_only,
    }))


def stop_training(args, **kwargs):
    job_id = str(args.get("job_id", "")).strip()
    if not job_id:
        return _out({"error": "job_id is required"})
    if args.get("confirm") != "STOP":
        return _out({"error": "refusing to stop a run without confirmation: "
                              "pass confirm='STOP'. Never stop a healthy run "
                              "on a guess."})
    return _out(_mcp_call("cancel", {"kind": "training", "id": job_id}))


def list_runs(args, **kwargs):
    return _out(_mcp_call("list_training_runs", {}))


def get_job(args, **kwargs):
    job_id = str(args.get("job_id", "")).strip()
    if not job_id:
        return _out({"error": "job_id is required"})
    return _out(_mcp_call("get_job", {"id": job_id}))


def load_model(args, **kwargs):
    checkpoint = str(args.get("checkpoint", "")).strip()
    if not checkpoint:
        return _out({"error": "checkpoint is required (a run folder's "
                              "checkpoint-N path, relative to Studio's outputs)"})
    return _out(_mcp_call("load_model", {"checkpoint": checkpoint}))


def unload_model(args, **kwargs):
    return _out(_mcp_call("unload_model", {}))


def export_model(args, **kwargs):
    payload = dict(args.get("args") or {})
    for key in ("checkpoint", "path", "format", "quantization"):
        if args.get(key) is not None:
            payload[key] = args[key]
    if not payload:
        return _out({"error": "export needs at least a checkpoint/path and a "
                              "format — pass them directly or under 'args'"})
    return _out(_mcp_call("export_model", payload))


def make_handlers():
    return [studio_status, list_models, list_datasets, upload_dataset,
            start_training, stop_training, list_runs, get_job,
            load_model, unload_model, export_model]


# ---------------------------------------------------------------- schemas

def _schema(name, description, properties, required=None):
    return {
        "name": name,
        "description": description,
        "parameters": {
            "type": "object",
            "properties": properties,
            "required": required or [],
        },
    }


STATUS = _schema("unsloth_status",
                 "Unsloth Studio status: training phase, step, total steps, "
                 "loss, active job id, and hardware (GPU/memory). Read-only.",
                 {})

LIST_MODELS = _schema("unsloth_list_models",
                      "List the models Unsloth Studio knows about. Read-only.",
                      {})

LIST_DATASETS = _schema("unsloth_list_datasets",
                        "List datasets registered in Unsloth Studio "
                        "(id, label, ref). Read-only.", {})

UPLOAD_DATASET = _schema(
    "unsloth_upload_dataset",
    "Upload a small dataset file (JSONL, <= ~3 MiB) into Studio's dataset "
    "uploads. Larger files must be placed under a Studio dataset root "
    "directly and referenced by path in the training config.",
    {"path": {"type": "string", "description": "Local path of the dataset file"},
     "filename": {"type": "string", "description": "Name to register it under (default: the file's name)"}},
    required=["path"])

START_TRAINING = _schema(
    "unsloth_start_training",
    "Validate or start an Unsloth Studio training run. ALWAYS validate "
    "first (validate_only=true, the default). A real start requires "
    "confirm='START'. The config uses Studio's worker keys (model_name, "
    "project_name, training_type, local_datasets, local_eval_datasets, "
    "eval_steps, learning_rate, num_epochs, lora_r, lora_alpha, ...). "
    "Every run should carry an eval file (local_eval_datasets + eval_steps) "
    "or it cannot be judged. One training job runs at a time.",
    {"config": {"type": "object", "description": "Full Studio training config object"},
     "kind": {"type": "string", "description": "Run kind (default 'llm')"},
     "validate_only": {"type": "boolean", "description": "True (default): validate only. False: really start."},
     "confirm": {"type": "string", "description": "Must be 'START' when validate_only is false"}},
    required=["config"])

STOP_TRAINING = _schema(
    "unsloth_stop_training",
    "Stop a training run by job id. Gated: requires confirm='STOP'. Never "
    "stop a healthy run on a guess.",
    {"job_id": {"type": "string", "description": "The training job id"},
     "confirm": {"type": "string", "description": "Must be 'STOP'"}},
    required=["job_id", "confirm"])

LIST_RUNS = _schema("unsloth_list_runs",
                    "Training run history: each run's status, final step, "
                    "final loss, and error message. Read-only.", {})

GET_JOB = _schema("unsloth_get_job",
                  "Look up one Studio job by id. Read-only.",
                  {"job_id": {"type": "string", "description": "The job id"}},
                  required=["job_id"])

LOAD_MODEL = _schema(
    "unsloth_load_model",
    "Load a model or a training checkpoint in Studio (e.g. to test a "
    "just-trained checkpoint). The checkpoint is the run folder's "
    "checkpoint-N path, relative to Studio's outputs directory.",
    {"checkpoint": {"type": "string", "description": "Checkpoint path, e.g. '<run folder>/checkpoint-200'"}},
    required=["checkpoint"])

UNLOAD_MODEL = _schema("unsloth_unload_model",
                       "Unload the model currently loaded in Studio.", {})

EXPORT_MODEL = _schema(
    "unsloth_export_model",
    "Export a trained checkpoint (for example to GGUF). Pass the checkpoint "
    "and format directly, or any extra Studio export options under 'args'.",
    {"checkpoint": {"type": "string", "description": "Checkpoint to export"},
     "format": {"type": "string", "description": "Export format, e.g. 'gguf'"},
     "quantization": {"type": "string", "description": "Quantization for GGUF exports, e.g. 'q4_k_m'"},
     "args": {"type": "object", "description": "Any additional export options, passed through to Studio"}})
