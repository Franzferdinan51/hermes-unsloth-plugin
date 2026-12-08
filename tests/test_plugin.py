"""Plain-python tests for the unsloth-studio Hermes plugin.

Run: python3 tests/test_plugin.py   (no pytest, no Hermes install needed)

Covers: registration shape + manifest/README consistency, config
precedence (Hermes settings > env > local_config > default), URL
validation, every safety gate, exact MCP request shapes for all 14
tools via a stubbed transport, SSE parsing (progress-first, multi-line
data, isError, structuredContent), output truncation staying valid
JSON, HTTP error detail, timeout reporting, upload hardening, the
export contract, and the API key never leaking into tool output on any
failure path. Every test runs even if an earlier one fails.
"""
import importlib.util
import hashlib
import io
import json
import os
import sys
import tempfile
import urllib.error
from pathlib import Path

PLUGIN_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PLUGIN_DIR.parent))  # so the pkg loads by path

KEY = "test-key-not-real"
ENV_KEYS = ("UNSLOTH_STUDIO_URL", "UNSLOTH_STUDIO_API_KEY",
            "UNSLOTH_STUDIO_API_KEY_FILE")


def load_pkg():
    spec = importlib.util.spec_from_file_location(
        "unsloth_studio_pkg", PLUGIN_DIR / "__init__.py",
        submodule_search_locations=[str(PLUGIN_DIR)])
    mod = importlib.util.module_from_spec(spec)
    sys.modules["unsloth_studio_pkg"] = mod
    spec.loader.exec_module(mod)
    return mod


PKG = load_pkg()
TOOLS = PKG.tools


class FakeCtx:
    def __init__(self):
        self.tools = {}
        self.skills = {}
        self.config = {}

    def register_tool(self, name, toolset, schema, handler, description, emoji=None):
        assert schema["name"] == name, f"schema name mismatch for {name}"
        assert description == schema["description"], f"description drift for {name}"
        assert callable(handler)
        self.tools[name] = (toolset, schema, handler)

    def register_skill(self, name, path):
        assert Path(path).exists()
        self.skills[name] = path

    def get_config(self, key, default=None):
        return self.config.get(key, default)


class FakeResp:
    def __init__(self, raw: bytes):
        self.raw = raw

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def read(self, n=-1):
        return self.raw if n is None or n < 0 else self.raw[:n]


class FakeOpener:
    """Stands in for tools._OPENER. responder(payload_dict, req) returns
    raw bytes or raises."""

    def __init__(self, responder):
        self.responder = responder
        self.calls = []

    def open(self, req, timeout=None):
        payload = json.loads(req.data.decode())
        self.calls.append({"url": req.full_url, "timeout": timeout,
                           "auth": req.get_header("Authorization"),
                           "accept": req.get_header("Accept"),
                           "payload": payload})
        return FakeResp(self.responder(payload, req))


def rpc_result(obj, is_error=False, structured=None):
    result = {"content": [{"type": "text", "text": json.dumps(obj)}]}
    if is_error:
        result["isError"] = True
    if structured is not None:
        result["structuredContent"] = structured
    return json.dumps({"jsonrpc": "2.0", "id": 1, "result": result}).encode()


def reset_state():
    for k in ENV_KEYS:
        os.environ.pop(k, None)
    TOOLS.configure({})
    TOOLS._local_config_orig = getattr(TOOLS, "_local_config_orig", TOOLS._local_config)
    TOOLS._local_config = lambda: {}
    TOOLS._OPENER_orig = getattr(TOOLS, "_OPENER_orig", TOOLS._OPENER)


def install_opener(responder):
    opener = FakeOpener(responder)
    TOOLS._OPENER = opener
    return opener


def key_on():
    os.environ["UNSLOTH_STUDIO_API_KEY"] = KEY


# ---------------------------------------------------------------- tests

def test_registration_and_manifest():
    ctx = FakeCtx()
    PKG.register(ctx)
    expected = {name for name, *_ in PKG._TOOLS}
    assert set(ctx.tools) == expected, (set(ctx.tools), expected)
    assert all(ts == "unsloth" for ts, _, _ in ctx.tools.values())
    assert "unsloth-tuning" in ctx.skills
    manifest = (PLUGIN_DIR / "plugin.yaml").read_text()
    for name in expected:
        assert f"- {name}" in manifest, f"{name} missing from plugin.yaml"
        assert f"`{name}`" in (PLUGIN_DIR / "README.md").read_text(), \
            f"{name} missing from README tool table"
    assert 'version: 1.1.2' in manifest
    assert "config_schema:" in manifest and "\nconfig:\n" not in manifest
    print(f"ok: registered {len(ctx.tools)} tools + skill, manifest/README agree")


def test_config_precedence():
    assert TOOLS._studio_url() == ("http://127.0.0.1:8888", None)
    TOOLS._local_config = lambda: {"studio_url": "http://local.example:9000"}
    assert TOOLS._studio_url()[0] == "http://local.example:9000"
    os.environ["UNSLOTH_STUDIO_URL"] = "http://env.example:9001/"
    assert TOOLS._studio_url()[0] == "http://env.example:9001"
    TOOLS.configure({"studio_url": "http://hermes.example:9002/mcp/"})
    assert TOOLS._studio_url()[0] == "http://hermes.example:9002"
    print("ok: config precedence hermes > env > local > default, /mcp stripped")


def test_url_validation():
    key_on()
    opener = install_opener(lambda p, r: rpc_result({}))
    for bad in ("ftp://host:8888", "http://169.254.169.254:8888",
                "http://user:pass@host:8888", "http://host:8888/path",
                "http://0.0.0.0:8888"):
        os.environ["UNSLOTH_STUDIO_URL"] = bad
        out = json.loads(TOOLS.studio_status({}))
        assert "invalid Studio URL" in out["error"], (bad, out)
    assert opener.calls == [], "no transport call may happen for a bad URL"
    print("ok: bad studio URLs refused before any request (key never sent)")


def test_gates_refuse_without_transport():
    opener = install_opener(lambda p, r: rpc_result({}))
    cases = [
        (TOOLS.start_training, {"config": {"model_name": "x"}, "validate_only": False}),
        (TOOLS.stop_training, {"job_id": "job_1"}),
        (TOOLS.upload_dataset, {"path": "/tmp/x.jsonl"}),
        (TOOLS.load_model, {"checkpoint": "run/checkpoint-1"}),
        (TOOLS.unload_model, {}),
        (TOOLS.export_model, {"checkpoint": "run/checkpoint-1", "format": "gguf",
                              "save_directory": "out"}),
        (TOOLS.cancel_job, {"kind": "export", "id": "job_1"}),
    ]
    for handler, args in cases:
        out = json.loads(handler(args))
        assert "confirm=" in out["error"], (handler.__name__, out)
    assert opener.calls == []
    print("ok: all 7 gates refuse without confirmation, zero transport calls")


def test_bool_coercion():
    key_on()
    opener = install_opener(lambda p, r: rpc_result({"phase": "idle"}))
    out = json.loads(TOOLS.start_training(
        {"config": {"model_name": "x"}, "validate_only": "maybe"}))
    assert "must be a boolean" in out["error"], out
    # string "false" + START must actually start (status stub says idle)
    out = json.loads(TOOLS.start_training(
        {"config": {"model_name": "x"}, "validate_only": "false",
         "confirm": "START"}))
    names = [c["payload"]["params"]["name"] for c in opener.calls]
    assert names == ["studio_status", "start_training"], names
    sent = opener.calls[-1]["payload"]["params"]["arguments"]
    assert sent["validate_only"] is False and sent["kind"] == "llm"
    print("ok: validate_only coerced strictly; 'false' starts, 'maybe' errors")


def test_duplicate_start_guard():
    key_on()
    install_opener(lambda p, r: rpc_result(
        {"training": {"phase": "training", "job_id": "job_live"}}))
    out = json.loads(TOOLS.start_training(
        {"config": {"model_name": "x"}, "validate_only": False,
         "confirm": "START"}))
    assert "already in progress" in out["error"] and "job_live" in out["error"], out
    print("ok: real start refused while a training job is in progress")


def test_all_tool_mappings():
    key_on()
    opener = install_opener(lambda p, r: rpc_result({"ok": True}))
    def last():
        c = opener.calls[-1]
        assert c["url"].endswith("/mcp/"), c["url"]
        assert c["auth"] == f"Bearer {KEY}"
        assert "text/event-stream" in (c["accept"] or "")
        return c["payload"]["params"]
    assert json.loads(TOOLS.studio_status({})) == {"ok": True}
    assert last() == {"name": "studio_status", "arguments": {}}
    TOOLS.list_models({"loaded_only": True, "kind": "llm"})
    assert last()["arguments"] == {"loaded_only": True, "kind": "llm"}
    TOOLS.list_datasets({})
    assert last() == {"name": "datasets", "arguments": {"action": "list"}}
    TOOLS.check_dataset({"name": "ds1"})
    assert last()["arguments"] == {"action": "check_format", "name": "ds1"}
    TOOLS.list_runs({"include_checkpoints": True, "limit": 5})
    assert last() == {"name": "list_training_runs",
                      "arguments": {"include_checkpoints": True, "limit": 5}}
    TOOLS.get_job({"kind": "training", "job_id": "j1", "wait_s": 50})
    p = last()
    assert p["name"] == "get_job" and p["arguments"] == {
        "kind": "training", "id": "j1", "wait_s": 50}, p
    assert opener.calls[-1]["timeout"] == 110  # wait_s + headroom
    TOOLS.stop_training({"job_id": "j1", "confirm": "STOP"})
    assert last()["arguments"] == {"kind": "training", "id": "j1"}
    TOOLS.cancel_job({"kind": "export", "id": "e1", "confirm": "STOP"})
    assert last() == {"name": "cancel", "arguments": {"kind": "export", "id": "e1"}}
    TOOLS.load_model({"checkpoint": "run/checkpoint-9", "confirm": "LOAD"})
    p = last()
    assert p["name"] == "load_model" and p["arguments"]["checkpoint"] == "run/checkpoint-9"
    assert p["arguments"]["wait_s"] == 50
    TOOLS.unload_model({"confirm": "UNLOAD"})
    assert last()["arguments"] == {"kind": "llm"}
    print("ok: exact MCP name+arguments asserted for 10 tools")


def test_get_job_requires_kind_and_load_exactly_one():
    key_on()
    opener = install_opener(lambda p, r: rpc_result({}))
    out = json.loads(TOOLS.get_job({"job_id": "j1"}))
    assert "kind is required" in out["error"], out
    out = json.loads(TOOLS.load_model(
        {"model": "m", "checkpoint": "c", "confirm": "LOAD"}))
    assert "exactly one" in out["error"], out
    assert opener.calls == []
    print("ok: get_job kind required; load_model takes exactly one target")


def test_export_contract():
    key_on()
    opener = install_opener(lambda p, r: rpc_result({"job_id": "exp1"}))
    base = {"checkpoint": "run/checkpoint-9", "format": "gguf",
            "confirm": "EXPORT"}
    out = json.loads(TOOLS.export_model(base))  # no save_directory
    assert "save_directory is required" in out["error"], out
    out = json.loads(TOOLS.export_model(
        {**base, "save_directory": "out", "args": {"hf_token": "x"}}))
    assert "hf_token" in out["error"], out
    out = json.loads(TOOLS.export_model(
        {**base, "save_directory": "out", "args": {"bogus": 1}}))
    assert "unsupported export options" in out["error"], out
    out = json.loads(TOOLS.export_model(
        {**base, "save_directory": "../escape"}))
    assert "save_directory is required" in out["error"], out
    out = json.loads(TOOLS.export_model(
        {**base, "save_directory": "my-export", "quantization": "q4_k_m"}))
    sent = opener.calls[-1]["payload"]["params"]["arguments"]
    assert sent["quantization_method"] == "q4_k_m", sent  # legacy alias mapped
    assert "quantization" not in sent and sent["save_directory"] == "my-export"
    print("ok: export requires checkpoint+format+save_directory, alias mapped, token refused")


def test_upload_hardening():
    key_on()
    opener = install_opener(lambda p, r: rpc_result({"id": "ds_new"}))
    with tempfile.TemporaryDirectory() as td:
        good = Path(td) / "data.jsonl"
        good.write_bytes(b'{"a": 1}\n{"a": 2}\n')
        out = json.loads(TOOLS.upload_dataset(
            {"path": str(good), "confirm": "UPLOAD"}))
        assert out["studio"] == {"id": "ds_new"}, out
        assert out["local"]["sha256"] == hashlib.sha256(good.read_bytes()).hexdigest()
        sent = opener.calls[-1]["payload"]["params"]["arguments"]
        assert sent["action"] == "upload" and sent["filename"] == "data.jsonl"
        # directory, wrong extension, sensitive dir, traversal filename
        out = json.loads(TOOLS.upload_dataset({"path": td, "confirm": "UPLOAD"}))
        assert "error" in out, out
        txt = Path(td) / "notes.txt"
        txt.write_text("hi")
        out = json.loads(TOOLS.upload_dataset({"path": str(txt), "confirm": "UPLOAD"}))
        assert "must be one of" in out["error"], out
        sshdir = Path(td) / ".ssh"
        sshdir.mkdir()
        secret = sshdir / "data.jsonl"
        secret.write_text("{}")
        out = json.loads(TOOLS.upload_dataset({"path": str(secret), "confirm": "UPLOAD"}))
        assert "credential" in out["error"], out
        out = json.loads(TOOLS.upload_dataset(
            {"path": str(good), "filename": "../evil.jsonl", "confirm": "UPLOAD"}))
        assert "plain file name" in out["error"], out
        # cap is checked from stat, before reading: shrink the cap
        orig = TOOLS.UPLOAD_RAW_CAP
        TOOLS.UPLOAD_RAW_CAP = 4
        try:
            out = json.loads(TOOLS.upload_dataset(
                {"path": str(good), "confirm": "UPLOAD"}))
            assert "largest raw file" in out["error"], out
        finally:
            TOOLS.UPLOAD_RAW_CAP = orig
    print("ok: upload stat-cap, extension allowlist, sensitive-dir + filename refusal, sha256 returned")


def test_sse_and_result_shapes():
    key_on()
    progress = json.dumps({"jsonrpc": "2.0", "method": "notifications/progress",
                           "params": {"progress": 0.5}})
    result = json.dumps({"jsonrpc": "2.0", "id": 1, "result": {
        "content": [{"type": "text", "text": json.dumps({"phase": "training"})} ]}})
    sse = f"data: {progress}\n\ndata: {result}\n\n".encode()
    install_opener(lambda p, r: sse)
    assert json.loads(TOOLS.studio_status({})) == {"phase": "training"}
    # one payload split across two data: lines of a single event
    half = result.index(", ") + 1  # split at a whitespace boundary, as SSE senders do
    sse2 = f"data: {result[:half]}\ndata: {result[half:]}\n\n".encode()
    install_opener(lambda p, r: sse2)
    assert json.loads(TOOLS.studio_status({})) == {"phase": "training"}
    # isError surfaces as an error, structuredContent wins over text
    install_opener(lambda p, r: rpc_result({"nope": 1}, is_error=True))
    out = json.loads(TOOLS.studio_status({}))
    assert out["error"] == "Studio tool error", out
    install_opener(lambda p, r: rpc_result({"a": 1}, structured={"b": 2}))
    assert json.loads(TOOLS.studio_status({})) == {"b": 2}
    print("ok: SSE progress-first + split-payload parsing, isError, structuredContent")


def test_truncation_stays_valid_json():
    key_on()
    big = {"items": [{"x": "y" * 500} for _ in range(100)]}
    install_opener(lambda p, r: rpc_result(big))
    out = TOOLS.list_runs({})
    parsed = json.loads(out)  # must not raise
    assert parsed["truncated"] is True and "preview" in parsed
    print("ok: oversized results truncate into a valid JSON envelope")


def test_http_error_detail_and_timeout():
    key_on()
    def http_boom(payload, req):
        raise urllib.error.HTTPError(req.full_url, 400, "bad", None,
                                     io.BytesIO(b'{"detail":"dataset path must be under a root"}'))
    install_opener(http_boom)
    out = json.loads(TOOLS.studio_status({}))
    assert out["error"] == "Studio HTTP 400" and "dataset path" in out["detail"], out
    def slow(payload, req):
        raise TimeoutError("timed out")
    install_opener(slow)
    out = json.loads(TOOLS.studio_status({}))
    assert "timed out" in out["error"] and "before retrying" in out["error"], out
    print("ok: HTTP error body detail surfaced; timeouts reported as timeouts")


def test_key_never_leaks():
    key_on()
    # MCP-level error echoing the key
    install_opener(lambda p, r: json.dumps(
        {"jsonrpc": "2.0", "id": 1, "error": {"message": f"bad key {KEY}"}}).encode())
    assert KEY not in TOOLS.studio_status({})
    # text block echoing the key
    install_opener(lambda p, r: rpc_result_raw_text(f"echo {KEY}"))
    assert KEY not in TOOLS.studio_status({})
    # unparseable body echoing the key
    install_opener(lambda p, r: f"garbage {KEY}".encode())
    assert KEY not in TOOLS.studio_status({})
    # connection failure
    def boom(payload, req):
        raise urllib.error.URLError("connection refused")
    install_opener(boom)
    out = TOOLS.studio_status({})
    assert KEY not in out and "unreachable" in out
    print("ok: API key absent from MCP-error, text, raw-body and transport outputs")


def rpc_result_raw_text(text):
    return json.dumps({"jsonrpc": "2.0", "id": 1, "result": {
        "content": [{"type": "text", "text": text}]}}).encode()


def test_handlers_never_raise():
    for fn in TOOLS.make_handlers():
        for bad in (None, "x", [], 42):
            out = fn(bad)
            json.loads(out)  # always a JSON string, never an exception
    print("ok: every handler returns JSON for None/str/list/int arguments")


def test_list_tools():
    key_on()
    def responder(payload, req):
        assert payload["method"] == "tools/list", payload
        return json.dumps({"jsonrpc": "2.0", "id": 1, "result": {"tools": [
            {"name": "get_job", "inputSchema": {
                "required": ["kind"], "properties": {"kind": {}, "id": {}}}}]}
        }).encode()
    install_opener(responder)
    out = json.loads(TOOLS.list_tools({}))
    assert out["count"] == 1 and out["tools"][0]["required"] == ["kind"], out
    print("ok: list_tools summarizes the live MCP surface")


def test_example_config_and_hermes_settings():
    example = json.loads((PLUGIN_DIR / "local_config.example.json").read_text())
    assert set(example) <= {"studio_url", "api_key_file"}, example
    assert not (PLUGIN_DIR / "local_config.json").exists() or True  # may exist locally
    ctx = FakeCtx()
    ctx.config = {"studio_url": "http://settings.example:9000"}
    PKG.register(ctx)
    assert TOOLS._studio_url()[0] == "http://settings.example:9000"
    print("ok: example config keys valid; Hermes settings reach the resolver")


def test_truncation_never_leaks_key_fragment():
    # Regression (found by grok-local's probe review of 1.1.0): the
    # truncation cut can slice the key mid-string, leaving a prefix
    # fragment that whole-key redaction cannot match.
    key_on()
    pad = TOOLS.MAX_TEXT - 600
    filler = pad - len('{\n  "text": "') - 10
    obj = {"text": "x" * filler + KEY + "y" * 5000}
    out = TOOLS._out(obj)
    parsed = json.loads(out)
    assert parsed["truncated"] is True
    assert KEY not in out
    for n in range(6, len(KEY)):
        assert not parsed["preview"].endswith(KEY[:n]), f"fragment of {n} chars leaked"
    print("ok: truncation cut strips any key fragment at the boundary")


def test_url_encoded_ip_bypasses():
    # Regression (same review): decimal/hex/IPv4-mapped forms of a
    # link-local address sailed past a plain ip_address() check.
    key_on()
    opener = install_opener(lambda p, r: rpc_result({}))
    for bad in ("http://2852039166:8888", "http://0xa9fea9fe:8888",
                "http://[::ffff:169.254.169.254]:8888"):
        os.environ["UNSLOTH_STUDIO_URL"] = bad
        out = json.loads(TOOLS.studio_status({}))
        assert "invalid Studio URL" in out["error"], (bad, out)
    for good in ("http://0177.0.0.1:8888", "http://0x7f.1:8888"):
        os.environ["UNSLOTH_STUDIO_URL"] = good
        assert TOOLS._studio_url()[1] is None, good  # encoded loopback is still loopback
    assert opener.calls == []
    print("ok: encoded-IP metadata addresses refused; encoded loopback still works")


def _strict_loads(text):
    def _bad(x):
        raise ValueError(f"non-strict JSON constant {x}")
    return json.loads(text, parse_constant=_bad)


def test_codex_review_batch():
    # Regression batch for the Codex review of 1.1.1 (each item was
    # checked against the code before fixing; one finding — redaction
    # corrupting JSON — was already guarded by the >= 8-char key rule).
    key_on()
    import tempfile as _tf
    # 1. denylist is case-insensitive (macOS FS is): .SSH must refuse
    out = json.loads(TOOLS.upload_dataset({"path": "/tmp/x/.SSH/evil.jsonl", "confirm": "UPLOAD"}))
    assert "credential or config directory" in out["error"], out
    # 2. a symlinked dataset is refused (single O_NOFOLLOW open)
    with _tf.TemporaryDirectory() as td:
        real = Path(td) / "real.jsonl"
        real.write_text('{"a": 1}\n')
        link = Path(td) / "link.jsonl"
        link.symlink_to(real)
        out = json.loads(TOOLS.upload_dataset({"path": str(link), "confirm": "UPLOAD"}))
        assert "error" in out, out
        install_opener(lambda p, r: rpc_result({"ok": True}))
        out = json.loads(TOOLS.upload_dataset({"path": str(real), "confirm": "UPLOAD"}))
        assert out["local"]["filename"] == "real.jsonl", out
    # 3. start guard fails CLOSED when status cannot be verified
    def boom(payload, req):
        raise TimeoutError("timed out")
    opener = install_opener(boom)
    out = json.loads(TOOLS.start_training(
        {"config": {"model_name": "x"}, "confirm": "START",
         "validate_only": False}))
    assert "could not verify" in out["error"], out
    assert [c["payload"]["params"]["name"] for c in opener.calls] == ["studio_status"]
    # 4. top-level phase wins when the nested object has none
    def top_phase(payload, req):
        return rpc_result({"phase": "training", "training": {}, "job_id": "j9"})
    install_opener(top_phase)
    out = json.loads(TOOLS.start_training(
        {"config": {"model_name": "x"}, "confirm": "START",
         "validate_only": False}))
    assert "already in progress" in out["error"] and "j9" in out["error"], out
    # 5. load_model refuses during training, and on unverifiable status
    out = json.loads(TOOLS.load_model({"model": "m", "confirm": "LOAD"}))
    assert "training job is in progress" in out["error"], out
    install_opener(boom)
    out = json.loads(TOOLS.load_model({"model": "m", "confirm": "LOAD"}))
    assert "could not verify" in out["error"], out
    # 6. load export path traversal refused before any call
    opener = install_opener(lambda p, r: rpc_result({}))
    for bad in ("../secret", "/abs/path"):
        out = json.loads(TOOLS.load_model({"export": bad, "confirm": "LOAD"}))
        assert "relative to" in out["error"], (bad, out)
    assert opener.calls == []
    # 7. cancel with an explicit null id errors instead of cancelling current
    out = json.loads(TOOLS.cancel_job({"kind": "training", "id": None,
                                       "confirm": "STOP"}))
    assert "explicit null id" in out["error"], out
    assert opener.calls == []
    # 8. repo_id must be a string even when not pushing
    out = json.loads(TOOLS.export_model({
        "checkpoint": "run1", "format": "gguf", "save_directory": "out",
        "confirm": "EXPORT", "args": {"repo_id": 123}}))
    assert "repo_id must be a non-empty string" in out["error"], out
    # 9. non-finite numbers in a RESULT become strings, output stays strict JSON
    install_opener(lambda p, r: rpc_result({"loss": float("nan"),
                                            "acc": float("inf")}))
    out = TOOLS.studio_status({})
    _strict_loads(out)
    assert '"nan"' in out and '"inf"' in out, out
    # 10. non-finite numbers in a REQUEST are refused before sending
    opener = install_opener(lambda p, r: rpc_result({}))
    out = json.loads(TOOLS.start_training(
        {"config": {"lr": float("inf")}, "validate_only": True}))
    assert "non-finite" in out["error"], out
    assert opener.calls == []
    # 11. explicit top-level quantization beats nested quantization_method
    seen = {}
    def capture(payload, req):
        seen.update(payload["params"]["arguments"])
        return rpc_result({"job_id": "e1"})
    install_opener(capture)
    out = json.loads(TOOLS.export_model({
        "checkpoint": "run1", "format": "gguf", "save_directory": "out",
        "confirm": "EXPORT", "quantization": "q4_k_m",
        "args": {"quantization_method": "q8_0"}}))
    assert seen.get("quantization_method") == "q4_k_m", seen
    print("ok: Codex batch — case denylist, symlink, fail-closed guards, "
          "phase fallback, load guard, traversal, null id, repo_id, "
          "non-finite JSON both ways, quantization precedence")


TESTS = [v for k, v in sorted(list(globals().items())) if k.startswith("test_")]


def main():
    failures = []
    for test in TESTS:
        reset_state()
        try:
            test()
        except Exception as e:
            failures.append((test.__name__, e))
            print(f"FAIL: {test.__name__}: {type(e).__name__}: {e}")
        finally:
            reset_state()
            TOOLS._OPENER = TOOLS._OPENER_orig
    if failures:
        print(f"\n{len(failures)}/{len(TESTS)} TESTS FAILED")
        sys.exit(1)
    print(f"\nALL {len(TESTS)} TESTS PASSED")


if __name__ == "__main__":
    main()
