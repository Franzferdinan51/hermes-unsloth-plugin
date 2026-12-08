"""Unsloth Studio tool schemas and handlers.

Drives the Unsloth Studio backend through its MCP endpoint
(POST <studio_url>/mcp/, JSON-RPC tools/call) using only the Python
standard library. Handlers take (args, **kwargs) and always return a
JSON string; they never raise into the agent loop.

Configuration (first hit wins; nothing personal ships in this repo):
- Studio URL: Hermes plugin settings (plugins.entries settings set via
  ctx.get_config) -> $UNSLOTH_STUDIO_URL -> `studio_url` in
  local_config.json next to this file -> http://127.0.0.1:8888
- API key file: Hermes settings -> $UNSLOTH_STUDIO_API_KEY_FILE ->
  `api_key_file` in local_config.json -> ~/.unsloth/studio-api-key
- API key: $UNSLOTH_STUDIO_API_KEY, else the key file above. The key is
  read at call time and is never logged, returned, or embedded in an
  error message; every tool output is scrubbed for it before return.

Safety gates, mirroring the cost of a mistake. These are accident
guards, not authorization: the caller is the agent itself, so the
words stop slips, not adversaries.
- unsloth_start_training with validate_only=false needs confirm="START"
  (validation with validate_only=true is always free), and a real start
  is refused while Studio already reports a training job in progress.
- unsloth_stop_training / unsloth_cancel_job need confirm="STOP".
- unsloth_upload_dataset needs confirm="UPLOAD" (it reads a local file
  and sends it to Studio), unsloth_load_model needs confirm="LOAD",
  unsloth_unload_model needs confirm="UNLOAD", and unsloth_export_model
  needs confirm="EXPORT" (exports can be tens of GB on disk).

Argument shapes were verified against a live Studio `tools/list` on
2026-12-08 (23 tools): get_job requires `kind`; export_model requires
checkpoint + format + save_directory and takes `quantization_method`
(not `quantization`); list_training_runs takes run_id /
include_checkpoints / limit / offset; load_model takes exactly one of
model / checkpoint / export plus a bounded wait_s.
"""

from __future__ import annotations

import base64
import contextlib
import functools
import hashlib
import ipaddress
import json
import math
import tempfile
import os
import re
import socket
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

try:
    import fcntl
except ImportError:  # non-Unix: the start lock is a no-op there
    fcntl = None

MAX_TEXT = 20000
MAX_RESPONSE_BYTES = 5 * 1024 * 1024
# Studio caps the base64 payload at ~3 MiB per datasets call; base64
# inflates raw bytes by 4/3, so the largest raw file that can fit is:
UPLOAD_ENCODED_CAP = 3 * 1024 * 1024
UPLOAD_RAW_CAP = (UPLOAD_ENCODED_CAP // 4) * 3
UPLOAD_EXTENSIONS = {".jsonl", ".json", ".csv", ".parquet"}
# Path components an upload may never pass through: credential and
# agent-config stores. Uploading from these is exfiltration, not data.
UPLOAD_DENIED_PARTS = {".ssh", ".aws", ".gnupg", ".hermes", ".unsloth",
                       ".config"}
DEFAULT_TIMEOUT = 120

JOB_KINDS = ["training", "diffusion_training", "export", "load",
             "download", "recipe", "video"]
CANCEL_KINDS = ["training", "training_start", "diffusion_training",
                "export", "recipe", "image", "video", "audio", "chat",
                "dataset_download", "model_download"]
MODEL_KINDS = ["llm", "image", "video", "stt", "tts", "audio"]
EXPORT_FORMATS = ["gguf", "merged", "lora", "base"]
EXPORT_ARG_KEYS = {"push_to_hub", "repo_id", "private", "max_seq_length",
                   "load_in_4bit", "imatrix", "quantization_method"}

_HERMES_CONFIG: dict = {}


def configure(hermes_config: dict | None) -> None:
    """Store Hermes plugin settings (from ctx.get_config), if any."""
    global _HERMES_CONFIG
    if isinstance(hermes_config, dict):
        _HERMES_CONFIG = {k: v for k, v in hermes_config.items()
                          if isinstance(v, str) and v.strip()}


# ---------------------------------------------------------------- config

def _local_config() -> dict:
    try:
        p = Path(__file__).parent / "local_config.json"
        if p.exists():
            if p.stat().st_size > 65536:
                return {}
            cfg = json.loads(p.read_text(encoding="utf-8"))
            return cfg if isinstance(cfg, dict) else {}
    except Exception:
        pass
    return {}


def _cfg(key: str, env_name: str) -> str | None:
    for source in (_HERMES_CONFIG.get(key),
                   os.environ.get(env_name),
                   _local_config().get(key)):
        if isinstance(source, str) and source.strip():
            return source.strip()
    return None


def _studio_url():
    """Return (cleaned_url, error). The URL is validated before the API
    key is ever attached to a request to it."""
    raw = _cfg("studio_url", "UNSLOTH_STUDIO_URL") or "http://127.0.0.1:8888"
    url = raw.strip().rstrip("/")
    for suffix in ("/mcp/", "/mcp"):
        if url.endswith(suffix):
            url = url[: -len(suffix)].rstrip("/")
            break
    try:
        parts = urllib.parse.urlparse(url)
        host = parts.hostname or ""
        if parts.scheme not in ("http", "https") or not host:
            return None, "studio_url must be an http(s) base URL"
        if parts.username or parts.password or parts.query or parts.fragment:
            return None, "studio_url must not carry credentials, a query, or a fragment"
        if parts.path not in ("", "/"):
            return None, "studio_url must be a base URL (the plugin appends /mcp/)"
        ip = _host_ip(host)
        if ip is not None and (ip.is_link_local or ip.is_unspecified
                               or ip.is_multicast):
            return None, f"studio_url host {host} is not a usable Studio address"
    except Exception:
        return None, "studio_url is not a parseable URL"
    return url, None


def _host_ip(host: str):
    """The IP a host literal denotes, in ANY encoding — dotted quad,
    decimal/hex/octal inet_aton forms, or an IPv4-mapped IPv6 — or None
    if the host is a DNS name. A plain ip_address() check is bypassed
    by '2852039166' or '0xa9fea9fe' for 169.254.169.254; inet_aton
    parses exactly the forms the resolver would."""
    try:
        ip = ipaddress.ip_address(host)
        mapped = getattr(ip, "ipv4_mapped", None)
        return mapped if mapped is not None else ip
    except ValueError:
        pass
    if re.fullmatch(r"[0-9a-fA-FxX.]+", host) and any(c.isdigit() for c in host):
        try:
            return ipaddress.ip_address(socket.inet_aton(host))
        except Exception:
            return None
    return None


def _api_key_file() -> Path:
    path = _cfg("api_key_file", "UNSLOTH_STUDIO_API_KEY_FILE") \
        or "~/.unsloth/studio-api-key"
    return Path(path).expanduser()


def _api_key() -> str | None:
    key = os.environ.get("UNSLOTH_STUDIO_API_KEY")
    if key and key.strip():
        return key.strip()
    try:
        p = _api_key_file()
        if p.is_file() and p.stat().st_size <= 4096:
            text = p.read_text(encoding="utf-8").strip()
            if text and "\n" not in text and "\r" not in text:
                return text
    except Exception:
        pass
    return None


# ---------------------------------------------------------------- helpers

def _redact(text: str) -> str:
    key = _api_key()
    if key and len(key) >= 8 and key in text:
        return text.replace(key, "[REDACTED]")
    return text


def _json_safe(obj):
    """Replace non-finite floats (NaN/Infinity — legal in Python, not in
    strict JSON) with strings, recursively, so output always parses."""
    if isinstance(obj, float) and not math.isfinite(obj):
        return str(obj)
    if isinstance(obj, dict):
        return {k: _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    return obj


def _out(obj) -> str:
    """Serialize to a JSON string that stays valid JSON at any size."""
    try:
        s = json.dumps(_json_safe(obj), indent=2)
    except Exception:
        s = json.dumps({"error": "unserializable Studio result"})
    if len(s) > MAX_TEXT:
        preview = s[: MAX_TEXT - 600]
        # The cut can slice the API key mid-string, leaving a fragment
        # that full-string redaction cannot match. Strip any key prefix
        # (>= 6 chars) sitting at the cut before wrapping the preview.
        key = _api_key()
        if key:
            for n in range(min(len(key) - 1, 128), 5, -1):
                if preview.endswith(key[:n]):
                    preview = preview[:-n] + "…[cut]"
                    break
        s = json.dumps({
            "truncated": True,
            "note": "Result exceeded the output limit; the preview is a "
                    "string excerpt, not the full JSON document. Narrow "
                    "the request (e.g. limit/offset, run_id, model).",
            "preview": preview,
        }, indent=2)
    return _redact(s)


def _guarded(fn):
    """Handlers never raise into the agent loop, whatever they are fed."""
    @functools.wraps(fn)
    def handler(args=None, **kwargs):
        if args is None:
            args = {}
        if not isinstance(args, dict):
            return _out({"error": "tool arguments must be a JSON object"})
        try:
            return fn(args, **kwargs)
        except Exception as e:  # last-resort guard; key never included
            return _out({"error": f"internal plugin error: {type(e).__name__}"})
    return handler


def _as_bool(value, default=None):
    """Strict bool coercion: 'false'/'0'/'no' are False, never truthy."""
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        v = value.strip().lower()
        if v in ("true", "1", "yes"):
            return True
        if v in ("false", "0", "no"):
            return False
        return default
    if isinstance(value, int) and value in (0, 1):
        return bool(value)
    return default


def _as_int(value, lo, hi):
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        n = value
    elif isinstance(value, str) and re.fullmatch(r"-?\d+", value.strip()):
        n = int(value.strip())
    else:
        return None
    return n if lo <= n <= hi else None


def _as_str(value):
    if isinstance(value, str) and value.strip():
        return value.strip()
    return None


def _folder_name(value):
    """A single folder name (exports save_directory): no path travel."""
    v = _as_str(value)
    if not v or "/" in v or "\\" in v or ".." in v:
        return None
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._\- ]*", v):
        return None
    return v


def _relative_ref(value):
    """A Studio-relative reference (checkpoint): no absolute paths, no .."""
    v = _as_str(value)
    if not v or v.startswith(("/", "~")) or "\\" in v:
        return None
    if any(part == ".." for part in v.split("/")):
        return None
    return v


# ---------------------------------------------------------------- transport

class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None  # an authenticated POST must never be re-targeted


_OPENER = urllib.request.build_opener(_NoRedirect)


def _parse_rpc_body(raw: str):
    """Pick the JSON-RPC result/error object out of a plain-JSON or SSE
    reply. SSE events are separated by blank lines and one event may
    span several data: lines; notifications/progress events that arrive
    before the real reply are skipped, not mistaken for it."""
    candidates = []
    saw_data = False
    for event in re.split(r"\r?\n\r?\n", raw):
        data_lines = []
        for line in event.splitlines():
            line = line.strip()
            if line.startswith("data:"):
                saw_data = True
                data_lines.append(line[5:].strip())
        if data_lines:
            try:
                obj = json.loads("\n".join(data_lines))
                if isinstance(obj, dict):
                    candidates.append(obj)
            except Exception:
                pass
    for obj in reversed(candidates):
        if "result" in obj or "error" in obj:
            return obj
    if candidates:
        return candidates[-1]
    if not saw_data:
        try:
            obj = json.loads(raw)
            return obj if isinstance(obj, dict) else None
        except Exception:
            return None
    return None


def _rpc(method: str, params: dict, timeout: int = DEFAULT_TIMEOUT) -> dict:
    """One JSON-RPC call. Returns the result object, or an error dict."""
    key = _api_key()
    if not key:
        return {"_transport_error": True, "error": "no Studio API key found: set "
                         "UNSLOTH_STUDIO_API_KEY or place a full-access "
                         "key in the configured key file "
                         "(default ~/.unsloth/studio-api-key)"}
    url, err = _studio_url()
    if err:
        return {"_transport_error": True, "error": f"invalid Studio URL: {err}"}
    endpoint = url + "/mcp/"  # trailing slash required (405 without)
    try:
        try:
            payload = json.dumps({
                "jsonrpc": "2.0", "id": 1, "method": method, "params": params,
            }, allow_nan=False).encode()
        except (ValueError, TypeError):
            return {"_transport_error": True, "error": "the request contains "
                    "a non-finite number (NaN/Infinity), which JSON cannot "
                    "represent — fix the offending value and retry"}
        req = urllib.request.Request(endpoint, data=payload, method="POST")
        req.add_header("Content-Type", "application/json")
        # The MCP gate answers 406 without the event-stream accept type.
        req.add_header("Accept", "application/json, text/event-stream")
        req.add_header("Authorization", f"Bearer {key}")
        with _OPENER.open(req, timeout=timeout) as resp:
            raw_bytes = resp.read(MAX_RESPONSE_BYTES + 1)
        if len(raw_bytes) > MAX_RESPONSE_BYTES:
            return {"_transport_error": True, "error": "Studio response exceeded 5 MiB; refusing to "
                             "pass it on unbounded"}
        raw = raw_bytes.decode("utf-8", "replace")
    except urllib.error.HTTPError as e:
        hints = {
            401: "API key missing/invalid — a full-access key is required",
            404: "MCP endpoint not found — is MCP enabled in Studio?",
            405: "method not allowed — the endpoint needs the trailing slash",
            406: "not acceptable — the client must accept text/event-stream",
            409: "a job is already in progress — Studio runs one job at a time",
        }
        detail = ""
        try:
            detail = e.read().decode("utf-8", "replace")[:500]
        except Exception:
            pass
        out = {"_transport_error": True, "error": f"Studio HTTP {e.code}", "hint": hints.get(e.code, "")}
        if detail:
            out["detail"] = detail
        return out
    except (TimeoutError, socket.timeout):
        return {"_transport_error": True, "error": f"Studio timed out after {timeout}s — the call "
                         "may still have taken effect; check "
                         "unsloth_status / unsloth_list_runs / "
                         "unsloth_get_job before retrying"}
    except urllib.error.URLError as e:
        if isinstance(e.reason, (TimeoutError, socket.timeout)):
            return {"_transport_error": True, "error": f"Studio timed out after {timeout}s — check "
                             "status before retrying"}
        return {"_transport_error": True, "error": f"Studio unreachable at {url}: {type(e).__name__}"}
    except Exception as e:  # key never appears in any of these paths
        return {"_transport_error": True, "error": f"Studio request failed: {type(e).__name__}"}
    body = _parse_rpc_body(raw)
    if body is None:
        return {"_transport_error": True, "error": "unparseable Studio response", "raw": raw[:500]}
    if "error" in body:
        return {"_transport_error": True, "error": "Studio MCP error", "detail": body["error"]}
    result = body.get("result")
    if not isinstance(result, dict):
        return {"_transport_error": True, "error": "unexpected Studio response shape"}
    return result


def _mcp_call(tool: str, arguments: dict, timeout: int = DEFAULT_TIMEOUT) -> dict:
    result = _rpc("tools/call", {"name": tool, "arguments": arguments}, timeout)
    if result.pop("_transport_error", False):
        return result  # transport/RPC error, already shaped
    if result.get("isError"):
        texts = _texts(result)
        return {"error": "Studio tool error",
                "detail": ("\n".join(texts)[:2000] if texts else result)}
    structured = result.get("structuredContent")
    if isinstance(structured, dict) and structured:
        return structured
    texts = _texts(result)
    if texts:
        combined = texts[0] if len(texts) == 1 else "\n".join(texts)
        try:
            parsed = json.loads(combined)
            if isinstance(parsed, dict):
                return parsed
            return {"result": parsed}
        except Exception:
            return {"text": combined[:MAX_TEXT]}
    return result


def _texts(result: dict) -> list:
    out = []
    for block in result.get("content", []) or []:
        if isinstance(block, dict) and block.get("type") == "text":
            text = block.get("text")
            if isinstance(text, str):
                out.append(text)
    return out


# ---------------------------------------------------------------- handlers

@_guarded
def studio_status(args, **kwargs):
    return _out(_mcp_call("studio_status", {}, timeout=60))


@_guarded
def list_models(args, **kwargs):
    payload = {}
    kind = args.get("kind")
    if kind is not None:
        if kind not in MODEL_KINDS:
            return _out({"error": f"kind must be one of {MODEL_KINDS}"})
        payload["kind"] = kind
    if args.get("loaded_only") is not None:
        loaded = _as_bool(args.get("loaded_only"))
        if loaded is None:
            return _out({"error": "loaded_only must be a boolean"})
        payload["loaded_only"] = loaded
    model = args.get("model")
    if model is not None:
        model = _as_str(model)
        if not model:
            return _out({"error": "model must be a non-empty string"})
        payload["model"] = model
    source = args.get("source")
    if source is not None:
        if source not in ("local", "catalog"):
            return _out({"error": "source must be 'local' or 'catalog'"})
        payload["source"] = source
    return _out(_mcp_call("list_models", payload, timeout=60))


@_guarded
def list_datasets(args, **kwargs):
    return _out(_mcp_call("datasets", {"action": "list"}, timeout=60))


@_guarded
def check_dataset(args, **kwargs):
    name = _as_str(args.get("name"))
    if not name:
        return _out({"error": "name is required (a listed dataset's id or "
                              "a Hugging Face repo id)"})
    return _out(_mcp_call("datasets", {"action": "check_format", "name": name},
                          timeout=60))


@_guarded
def upload_dataset(args, **kwargs):
    if args.get("confirm") != "UPLOAD":
        return _out({"error": "refusing to upload without confirmation: "
                              "pass confirm='UPLOAD'. An upload reads a "
                              "local file and sends its contents to Studio."})
    raw_path = _as_str(args.get("path"))
    if not raw_path:
        return _out({"error": "path is required"})
    filename = args.get("filename")
    if filename is not None:
        filename = _as_str(filename)
        if (not filename or Path(filename).name != filename
                or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._\-]*", filename)):
            return _out({"error": "filename must be a plain file name "
                                  "(no directories, no leading dot)"})
    try:
        path = Path(raw_path).expanduser().resolve()
    except Exception:
        return _out({"error": "path could not be resolved"})
    if any(part.lower() in UPLOAD_DENIED_PARTS for part in path.parts):
        return _out({"error": "refusing to upload from a credential or "
                              "config directory — copy the dataset "
                              "somewhere ordinary first"})
    try:
        if os.path.normcase(str(path)) == os.path.normcase(
                str(_api_key_file().resolve())):
            return _out({"error": "refusing to upload the Studio API key file"})
    except Exception:
        pass
    if path.suffix.lower() not in UPLOAD_EXTENSIONS:
        return _out({"error": f"dataset files must be one of "
                              f"{sorted(UPLOAD_EXTENSIONS)}"})
    # Open once, with O_NOFOLLOW, and stat + read through that single
    # descriptor: no window where the validated path can be swapped for
    # a different file (symlink or replacement) before the read.
    import stat as _stat
    try:
        fd = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    except OSError:
        return _out({"error": f"file not found (or a symlink): {raw_path}"})
    try:
        st = os.fstat(fd)
        if not _stat.S_ISREG(st.st_mode):
            return _out({"error": "path is not a regular file"})
        if st.st_size == 0:
            return _out({"error": "file is empty"})
        if st.st_size > UPLOAD_RAW_CAP:
            return _out({"error": f"file is {st.st_size} bytes; Studio's "
                                  f"upload cap is ~{UPLOAD_ENCODED_CAP} bytes "
                                  f"of base64, so the largest raw file that "
                                  f"fits is {UPLOAD_RAW_CAP} bytes. Place "
                                  f"larger files under a Studio dataset root "
                                  f"instead and reference their path in the "
                                  f"training config."})
        chunks, remaining = [], UPLOAD_RAW_CAP + 1
        while remaining > 0:
            chunk = os.read(fd, min(1 << 20, remaining))
            if not chunk:
                break
            chunks.append(chunk)
            remaining -= len(chunk)
        data = b"".join(chunks)
    except OSError as e:
        return _out({"error": f"could not read file: {type(e).__name__}"})
    finally:
        os.close(fd)
    if len(data) > UPLOAD_RAW_CAP:
        return _out({"error": "file grew past the upload cap while reading"})
    encoded = base64.b64encode(data).decode()
    if len(encoded) > UPLOAD_ENCODED_CAP:
        return _out({"error": "encoded dataset exceeds Studio's upload cap"})
    result = _mcp_call("datasets", {
        "action": "upload",
        "filename": filename or path.name,
        "data_base64": encoded,
    })
    if "error" in result:
        return _out(result)
    return _out({"studio": result,
                 "local": {"filename": filename or path.name,
                           "bytes": len(data),
                           "sha256": hashlib.sha256(data).hexdigest()}})


@contextlib.contextmanager
def _start_lock():
    """Cross-process lock around the check-then-start / check-then-load
    sequences, so two Hermes sessions cannot both observe an idle
    Studio and both fire. Yields False if another check is in flight."""
    if fcntl is None:
        yield True
        return
    try:
        fd = os.open(Path(tempfile.gettempdir()) / "unsloth-studio-start.lock",
                     os.O_CREAT | os.O_RDWR, 0o644)
    except OSError:
        yield True
        return
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            yield False
            return
        yield True
    finally:
        os.close(fd)


def _active_training(status):
    """(phase, job_id) from a studio_status result — nested training
    object first, top-level fields as fallback — or None when the
    status could not be verified at all (error or wrong shape)."""
    if not isinstance(status, dict) or status.get("_transport_error") \
            or "error" in status:
        return None
    training = status.get("training")
    phase = job = None
    if isinstance(training, dict):
        phase = training.get("phase") or training.get("status")
        job = training.get("job_id")
    return (phase or status.get("phase") or status.get("status"),
            job or status.get("job_id"))


@_guarded
def start_training(args, **kwargs):
    config = args.get("config")
    if isinstance(config, str):
        try:
            config = json.loads(config)
        except Exception:
            return _out({"error": "config string is not valid JSON"})
    if not isinstance(config, dict) or not config:
        return _out({"error": "a non-empty training config object is required"})
    kind = args.get("kind") or "llm"
    if kind not in ("llm", "diffusion"):
        return _out({"error": "kind must be 'llm' or 'diffusion'"})
    validate_only = _as_bool(args.get("validate_only", True))
    if validate_only is None:
        return _out({"error": "validate_only must be a boolean "
                              "(true/false, not a string like 'maybe')"})
    project = config.get("project_name")
    if project is not None and (not isinstance(project, str)
                                or "/" in project or "\\" in project
                                or ".." in project):
        return _out({"error": "config.project_name must be a plain name, "
                              "not a path"})
    for key in ("local_datasets", "local_eval_datasets"):
        value = config.get(key)
        if value is not None and (not isinstance(value, list)
                                  or not all(isinstance(v, str) for v in value)):
            return _out({"error": f"config.{key} must be a list of path strings"})
    if not validate_only:
        if args.get("confirm") != "START":
            return _out({"error": "refusing to start training without "
                                  "confirmation: pass confirm='START' (or "
                                  "validate_only=true to check the config "
                                  "first — validation is free)"})
        with _start_lock() as locked:
            if not locked:
                return _out({"error": "another start/load check is in "
                                      "progress in a different session; "
                                      "retry in a few seconds"})
            active = _active_training(_mcp_call("studio_status", {},
                                                timeout=60))
            if active is None:
                return _out({"error": "could not verify whether a training "
                                      "job is already running (the status "
                                      "call failed), so the start is refused "
                                      "rather than risk a duplicate. Check "
                                      "unsloth_status, then retry."})
            phase, job = active
            if phase == "training":
                return _out({"error": "a training job is already in "
                                      f"progress (job {job}); refusing to "
                                      "start a second one. Follow it with "
                                      "unsloth_status / unsloth_get_job "
                                      "instead."})
            return _out(_mcp_call("start_training", {
                "config": config, "kind": kind,
                "validate_only": validate_only,
            }))
    return _out(_mcp_call("start_training", {
        "config": config, "kind": kind, "validate_only": validate_only,
    }))


@_guarded
def stop_training(args, **kwargs):
    job_id = _as_str(args.get("job_id"))
    if not job_id:
        return _out({"error": "job_id is required (a non-empty string)"})
    if args.get("confirm") != "STOP":
        return _out({"error": "refusing to stop a run without confirmation: "
                              "pass confirm='STOP'. Never stop a healthy "
                              "run on a guess."})
    payload = {"kind": "training", "id": job_id}
    if args.get("save") is not None:
        save = _as_bool(args.get("save"))
        if save is None:
            return _out({"error": "save must be a boolean"})
        payload["save"] = save
    return _out(_mcp_call("cancel", payload))


@_guarded
def cancel_job(args, **kwargs):
    kind = args.get("kind")
    if kind not in CANCEL_KINDS:
        return _out({"error": f"kind must be one of {CANCEL_KINDS}"})
    if args.get("confirm") != "STOP":
        return _out({"error": "refusing to cancel a job without "
                              "confirmation: pass confirm='STOP'"})
    payload = {"kind": kind}
    if "id" in args or "job_id" in args:
        job_id = _as_str(args.get("id", args.get("job_id")))
        if not job_id:
            return _out({"error": "id must be a non-empty string — an "
                                  "explicit null id is refused rather than "
                                  "cancelling whatever job is current"})
        payload["id"] = job_id
    if args.get("save") is not None:
        save = _as_bool(args.get("save"))
        if save is None:
            return _out({"error": "save must be a boolean"})
        payload["save"] = save
    return _out(_mcp_call("cancel", payload))


@_guarded
def list_runs(args, **kwargs):
    payload = {}
    if args.get("run_id") is not None:
        run_id = _as_str(args.get("run_id"))
        if not run_id:
            return _out({"error": "run_id must be a non-empty string"})
        payload["run_id"] = run_id
    if args.get("include_checkpoints") is not None:
        inc = _as_bool(args.get("include_checkpoints"))
        if inc is None:
            return _out({"error": "include_checkpoints must be a boolean"})
        payload["include_checkpoints"] = inc
    if args.get("limit") is not None:
        limit = _as_int(args.get("limit"), 1, 200)
        if limit is None:
            return _out({"error": "limit must be an integer 1-200"})
        payload["limit"] = limit
    if args.get("offset") is not None:
        offset = _as_int(args.get("offset"), 0, 100000)
        if offset is None:
            return _out({"error": "offset must be a non-negative integer"})
        payload["offset"] = offset
    return _out(_mcp_call("list_training_runs", payload, timeout=60))


@_guarded
def get_job(args, **kwargs):
    kind = args.get("kind")
    if kind not in JOB_KINDS:
        return _out({"error": f"kind is required and must be one of "
                              f"{JOB_KINDS} — Studio's get_job has no "
                              "default kind"})
    payload = {"kind": kind}
    job_id = args.get("id", args.get("job_id"))
    if job_id is not None:
        job_id = _as_str(job_id)
        if not job_id:
            return _out({"error": "id must be a non-empty string"})
        payload["id"] = job_id
    wait_s = 0
    if args.get("wait_s") is not None:
        wait_s = _as_int(args.get("wait_s"), 0, 240)
        if wait_s is None:
            return _out({"error": "wait_s must be an integer 0-240"})
        payload["wait_s"] = wait_s
    return _out(_mcp_call("get_job", payload, timeout=wait_s + 60))


@_guarded
def load_model(args, **kwargs):
    chosen = {}
    for key in ("model", "checkpoint", "export"):
        if args.get(key) is not None:
            value = _as_str(args.get(key))
            if not value:
                return _out({"error": f"{key} must be a non-empty string"})
            chosen[key] = value
    if len(chosen) != 1:
        return _out({"error": "pass exactly one of model / checkpoint / "
                              "export (Studio's load_model takes one target)"})
    if "export" in chosen:
        _p = Path(chosen["export"])
        if _p.is_absolute() or ".." in _p.parts:
            return _out({"error": "export must be a name relative to "
                                  "Studio's exports directory (no absolute "
                                  "paths, no '..')"})
    if args.get("confirm") != "LOAD":
        return _out({"error": "refusing to load without confirmation: pass "
                              "confirm='LOAD'. A load can evict the model "
                              "currently in use and takes real memory."})
    payload = dict(chosen)
    kind = args.get("kind")
    if kind is not None:
        if kind not in MODEL_KINDS:
            return _out({"error": f"kind must be one of {MODEL_KINDS}"})
        payload["kind"] = kind
    wait_s = 50
    if args.get("wait_s") is not None:
        wait_s = _as_int(args.get("wait_s"), 0, 240)
        if wait_s is None:
            return _out({"error": "wait_s must be an integer 0-240"})
    payload["wait_s"] = wait_s
    with _start_lock() as locked:
        if not locked:
            return _out({"error": "another start/load check is in progress "
                                  "in a different session; retry in a few "
                                  "seconds"})
        active = _active_training(_mcp_call("studio_status", {}, timeout=60))
        if active is None:
            return _out({"error": "could not verify whether training is "
                                  "running (the status call failed), so the "
                                  "load is refused. Check unsloth_status, "
                                  "then retry."})
        if active[0] == "training":
            return _out({"error": "a training job is in progress; loading "
                                  "a model now would fight it for memory. "
                                  "Wait for the run to finish (unsloth_status "
                                  "to follow it) and load then."})
        return _out(_mcp_call("load_model", payload, timeout=wait_s + 60))


@_guarded
def unload_model(args, **kwargs):
    if args.get("confirm") != "UNLOAD":
        return _out({"error": "refusing to unload without confirmation: "
                              "pass confirm='UNLOAD'. Unloading kills the "
                              "model other sessions may be using."})
    payload = {}
    kind = args.get("kind") or "llm"
    if kind not in MODEL_KINDS + ["all"]:
        return _out({"error": f"kind must be one of {MODEL_KINDS + ['all']}"})
    payload["kind"] = kind
    if args.get("model") is not None:
        model = _as_str(args.get("model"))
        if not model:
            return _out({"error": "model must be a non-empty string"})
        payload["model"] = model
    return _out(_mcp_call("unload_model", payload))


@_guarded
def export_model(args, **kwargs):
    if args.get("confirm") != "EXPORT":
        return _out({"error": "refusing to export without confirmation: "
                              "pass confirm='EXPORT'. An export writes a "
                              "full model copy to disk (tens of GB for GGUF)."})
    extra = args.get("args")
    if extra is None:
        extra = {}
    if isinstance(extra, str):
        try:
            extra = json.loads(extra)
        except Exception:
            return _out({"error": "args string is not valid JSON"})
    if not isinstance(extra, dict):
        return _out({"error": "args must be an object of extra export options"})
    if "hf_token" in extra or "hf_token" in args:
        return _out({"error": "refusing to pass an hf_token through the "
                              "plugin — configure hub credentials in Studio "
                              "itself, never through a tool call"})
    unknown = set(extra) - EXPORT_ARG_KEYS
    if unknown:
        return _out({"error": f"unsupported export options {sorted(unknown)}; "
                              f"allowed: {sorted(EXPORT_ARG_KEYS)}"})
    payload = {k: v for k, v in extra.items() if v is not None}
    for key in ("checkpoint", "format", "save_directory",
                "quantization_method", "quantization", "push_to_hub",
                "repo_id", "private", "max_seq_length", "load_in_4bit",
                "imatrix"):
        if args.get(key) is not None:
            payload[key] = args[key]
    if "quantization" in payload:  # legacy alias from v1.0
        legacy = payload.pop("quantization")
        payload["quantization_method"] = legacy  # explicit top-level wins
    checkpoint = _relative_ref(payload.get("checkpoint"))
    if not checkpoint:
        return _out({"error": "checkpoint is required: a name from "
                              "unsloth_list_runs with include_checkpoints, "
                              "e.g. '<run folder>' or '<run folder>/checkpoint-N'"})
    payload["checkpoint"] = checkpoint
    if payload.get("format") not in EXPORT_FORMATS:
        return _out({"error": f"format is required and must be one of "
                              f"{EXPORT_FORMATS}"})
    save_dir = _folder_name(payload.get("save_directory"))
    if not save_dir:
        return _out({"error": "save_directory is required: a single folder "
                              "name under Studio's exports folder (no paths)"})
    payload["save_directory"] = save_dir
    quant = payload.get("quantization_method")
    if quant is not None:
        if isinstance(quant, str):
            if not quant.strip():
                return _out({"error": "quantization_method must be non-empty"})
        elif isinstance(quant, list):
            if not quant or not all(isinstance(q, str) and q.strip() for q in quant):
                return _out({"error": "quantization_method list must be "
                                      "non-empty strings"})
        else:
            return _out({"error": "quantization_method must be a string or "
                                  "a list of strings"})
    for key in ("push_to_hub", "private", "load_in_4bit", "imatrix"):
        if payload.get(key) is not None:
            coerced = _as_bool(payload.get(key))
            if coerced is None:
                return _out({"error": f"{key} must be a boolean"})
            payload[key] = coerced
    if payload.get("max_seq_length") is not None:
        n = _as_int(payload.get("max_seq_length"), 1, 1048576)
        if n is None:
            return _out({"error": "max_seq_length must be a positive integer"})
        payload["max_seq_length"] = n
    if "repo_id" in payload and not _as_str(payload.get("repo_id")):
        return _out({"error": "repo_id must be a non-empty string"})
    if payload.get("push_to_hub") and not _as_str(payload.get("repo_id")):
        return _out({"error": "push_to_hub needs a repo_id"})
    return _out(_mcp_call("export_model", payload))


@_guarded
def list_tools(args, **kwargs):
    result = _rpc("tools/list", {}, timeout=60)
    if result.pop("_transport_error", False):
        return _out(result)
    tools = result.get("tools")
    if not isinstance(tools, list):
        return _out({"error": "unexpected tools/list response shape"})
    summary = []
    for t in tools:
        if not isinstance(t, dict):
            continue
        schema = t.get("inputSchema") or {}
        summary.append({
            "name": t.get("name"),
            "required": schema.get("required", []),
            "properties": sorted((schema.get("properties") or {}).keys()),
        })
    return _out({"count": len(summary), "tools": summary})


def make_handlers():
    return [studio_status, list_models, list_datasets, check_dataset,
            upload_dataset, start_training, stop_training, cancel_job,
            list_runs, get_job, load_model, unload_model, export_model,
            list_tools]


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

LIST_MODELS = _schema(
    "unsloth_list_models",
    "List the models Unsloth Studio knows about (downloaded and loaded). "
    "Optional: kind filter, loaded_only, a single model (which also "
    "returns Studio's training defaults for it), source local|catalog. "
    "Read-only.",
    {"kind": {"type": "string", "enum": MODEL_KINDS,
              "description": "Model kind filter"},
     "loaded_only": {"type": "boolean", "description": "Only resident models"},
     "model": {"type": "string", "description": "One model id or HF repo id"},
     "source": {"type": "string", "enum": ["local", "catalog"],
                "description": "local (default) or catalog"}})

LIST_DATASETS = _schema("unsloth_list_datasets",
                        "List datasets registered in Unsloth Studio "
                        "(id, label, ref). Read-only.", {})

CHECK_DATASET = _schema(
    "unsloth_check_dataset",
    "Check a dataset's detected format, columns, and suggested column "
    "mapping before training on it (Studio datasets check_format). The "
    "name is a listed dataset's id or a Hugging Face repo id. Read-only.",
    {"name": {"type": "string", "description": "Dataset id or HF repo id"}},
    required=["name"])

UPLOAD_DATASET = _schema(
    "unsloth_upload_dataset",
    "Upload a small dataset file (.jsonl/.json/.csv/.parquet, at most "
    "~2.25 MiB raw — Studio caps the base64 payload at ~3 MiB) into "
    "Studio's dataset uploads. Gated: requires confirm='UPLOAD' because "
    "it reads a local file and sends its contents to Studio; uploads "
    "from credential/config directories are refused. Larger files must "
    "be placed under a Studio dataset root directly and referenced by "
    "path in the training config. Returns Studio's reply plus the local "
    "file's size and sha256, so the registered copy can be verified.",
    {"path": {"type": "string", "description": "Local path of the dataset file"},
     "filename": {"type": "string", "description": "Plain file name to register it under (default: the file's name)"},
     "confirm": {"type": "string", "description": "Must be 'UPLOAD'"}},
    required=["path", "confirm"])

START_TRAINING = _schema(
    "unsloth_start_training",
    "Validate or start an Unsloth Studio training run. ALWAYS validate "
    "first (validate_only=true, the default). A real start requires "
    "confirm='START' and is refused while a training job is already in "
    "progress. kind is 'llm' (default) or 'diffusion'. The config uses "
    "Studio's worker keys (model_name, project_name, training_type, "
    "local_datasets, local_eval_datasets, eval_steps, learning_rate, "
    "num_epochs, lora_r, lora_alpha, ...). Every run should carry an "
    "eval file (local_eval_datasets + eval_steps) or it cannot be judged.",
    {"config": {"type": "object", "description": "Full Studio training config object"},
     "kind": {"type": "string", "enum": ["llm", "diffusion"],
              "description": "Run kind (default 'llm')"},
     "validate_only": {"type": "boolean", "description": "True (default): validate only. False: really start."},
     "confirm": {"type": "string", "description": "Must be 'START' when validate_only is false"}},
    required=["config"])

STOP_TRAINING = _schema(
    "unsloth_stop_training",
    "Stop a training run by job id (saved checkpoint unless save=false). "
    "Gated: requires confirm='STOP'. Never stop a healthy run on a guess.",
    {"job_id": {"type": "string", "description": "The training job id"},
     "confirm": {"type": "string", "description": "Must be 'STOP'"},
     "save": {"type": "boolean", "description": "Save a checkpoint on stop (Studio default true)"}},
    required=["job_id", "confirm"])

CANCEL_JOB = _schema(
    "unsloth_cancel_job",
    "Cancel any Studio job by kind (export, load-adjacent work, recipe, "
    "dataset/model downloads, generation) — the generic form of "
    "unsloth_stop_training. Gated: requires confirm='STOP'.",
    {"kind": {"type": "string", "enum": CANCEL_KINDS,
              "description": "Job kind to cancel"},
     "id": {"type": "string", "description": "Job id (omit to cancel the current job of that kind, where Studio supports it)"},
     "confirm": {"type": "string", "description": "Must be 'STOP'"},
     "save": {"type": "boolean", "description": "For training kinds: save a checkpoint on stop"}},
    required=["kind", "confirm"])

LIST_RUNS = _schema(
    "unsloth_list_runs",
    "Training run history, newest first: status, final step/loss, errors, "
    "run folder. With run_id, that run's saved settings and loss curve. "
    "Set include_checkpoints=true to get every checkpoint name in the "
    "form unsloth_load_model / unsloth_export_model take. limit 1-200 "
    "(default 50 in Studio), offset for paging. Read-only.",
    {"run_id": {"type": "string", "description": "One run's id, for settings + loss curve"},
     "include_checkpoints": {"type": "boolean", "description": "List every checkpoint name per run"},
     "limit": {"type": "integer", "description": "1-200"},
     "offset": {"type": "integer", "description": "Paging offset"}})

GET_JOB = _schema(
    "unsloth_get_job",
    "Look up one Studio job. kind is REQUIRED (Studio has no default): "
    "training | diffusion_training | export | load | download | recipe | "
    "video. Follow a long job with wait_s (0-240) instead of polling: "
    "the call returns when the job finishes, changes state, or wait_s "
    "runs out. Read-only.",
    {"kind": {"type": "string", "enum": JOB_KINDS, "description": "Job kind"},
     "job_id": {"type": "string", "description": "The job id"},
     "wait_s": {"type": "integer", "description": "Seconds to wait for progress (0-240, default 0)"}},
    required=["kind"])

LOAD_MODEL = _schema(
    "unsloth_load_model",
    "Load ONE target in Studio: a model id (from unsloth_list_models), a "
    "training checkpoint ('<run folder>' or '<run folder>/checkpoint-N' "
    "from unsloth_list_runs include_checkpoints), or an export name. "
    "Gated: confirm='LOAD' — a load can evict the model in use and takes "
    "real memory. Intended for smoke-testing a just-trained checkpoint; "
    "never load while a training run is active, and unload afterwards. "
    "wait_s (0-240, default 50) bounds how long Studio waits before "
    "returning a job id to follow with unsloth_get_job kind='load'.",
    {"model": {"type": "string", "description": "Model id or HF repo id"},
     "checkpoint": {"type": "string", "description": "Training checkpoint name"},
     "export": {"type": "string", "description": "Export name, relative to Studio's exports folder"},
     "kind": {"type": "string", "enum": MODEL_KINDS, "description": "Model kind, when it cannot be inferred"},
     "wait_s": {"type": "integer", "description": "0-240, default 50"},
     "confirm": {"type": "string", "description": "Must be 'LOAD'"}},
    required=["confirm"])

UNLOAD_MODEL = _schema(
    "unsloth_unload_model",
    "Unload a loaded model in Studio (kind defaults to 'llm'; 'all' "
    "unloads every kind). Gated: confirm='UNLOAD'.",
    {"kind": {"type": "string", "enum": MODEL_KINDS + ["all"],
              "description": "Which slot to unload (default 'llm')"},
     "model": {"type": "string", "description": "Specific model to unload, where the kind has named slots"},
     "confirm": {"type": "string", "description": "Must be 'UNLOAD'"}},
    required=["confirm"])

EXPORT_MODEL = _schema(
    "unsloth_export_model",
    "Export a trained checkpoint and get a job id back at once; follow "
    "it with unsloth_get_job kind='export'. checkpoint is a name from "
    "unsloth_list_runs include_checkpoints. format: gguf | merged | "
    "lora | base. save_directory is a single folder NAME under Studio's "
    "exports folder (required). For GGUF, quantization_method is one "
    "name or a list (default Q4_K_M in Studio; IQ quants need "
    "imatrix=true). Gated: confirm='EXPORT' — exports write a full model "
    "copy to disk. push_to_hub needs repo_id and hub credentials "
    "configured in Studio itself; hf_token is never accepted here. "
    "Extra Studio options go under 'args' (allowlisted: push_to_hub, "
    "repo_id, private, max_seq_length, load_in_4bit, imatrix, "
    "quantization_method); top-level fields win over 'args'.",
    {"checkpoint": {"type": "string", "description": "Checkpoint name, e.g. '<run folder>/checkpoint-200'"},
     "format": {"type": "string", "enum": EXPORT_FORMATS, "description": "Export format"},
     "save_directory": {"type": "string", "description": "Folder name under Studio's exports folder"},
     "quantization_method": {"description": "GGUF quantization, a string or list of strings, e.g. 'Q4_K_M'"},
     "confirm": {"type": "string", "description": "Must be 'EXPORT'"},
     "args": {"type": "object", "description": "Allowlisted extra export options (see description)"}},
    required=["checkpoint", "format", "save_directory", "confirm"])

LIST_TOOLS = _schema(
    "unsloth_list_tools",
    "List the tools this Studio build's MCP endpoint actually offers, "
    "with each tool's required arguments and property names. Use it to "
    "diagnose surface drift when a call fails unexpectedly. Read-only.",
    {})
