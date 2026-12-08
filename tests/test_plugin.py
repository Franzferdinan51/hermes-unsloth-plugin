"""Plain-python smoke tests for the unsloth-studio Hermes plugin.

Run: python3 tests/test_plugin.py   (no pytest, no Hermes install needed)
Covers: registration shape, the START/STOP gates refusing without
confirmation, config defaults carrying nothing site-specific, the MCP
request shape via a stubbed transport, and the API key never leaking
into tool output.
"""
import importlib.util
import json
import os
import sys
from pathlib import Path

PLUGIN_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PLUGIN_DIR.parent))  # so the pkg loads by path


def load_pkg():
    # The directory name has a hyphen; load it as a package explicitly.
    spec = importlib.util.spec_from_file_location(
        "unsloth_studio_pkg", PLUGIN_DIR / "__init__.py",
        submodule_search_locations=[str(PLUGIN_DIR)])
    mod = importlib.util.module_from_spec(spec)
    sys.modules["unsloth_studio_pkg"] = mod
    spec.loader.exec_module(mod)
    return mod


class FakeCtx:
    def __init__(self):
        self.tools = {}
        self.skills = {}

    def register_tool(self, name, toolset, schema, handler, description, emoji=None):
        assert schema["name"] == name, f"schema name mismatch for {name}"
        assert callable(handler)
        self.tools[name] = (toolset, schema, handler)

    def register_skill(self, name, path):
        assert Path(path).exists()
        self.skills[name] = path


def main():
    pkg = load_pkg()
    tools = pkg.tools

    # 1. Registration shape: every declared tool + the skill.
    ctx = FakeCtx()
    pkg.register(ctx)
    expected = {name for name, *_ in pkg._TOOLS}
    assert set(ctx.tools) == expected, (set(ctx.tools), expected)
    assert all(ts == "unsloth" for ts, _, _ in ctx.tools.values())
    assert "unsloth-tuning" in ctx.skills
    print(f"ok: registered {len(ctx.tools)} tools + skill")

    # 2. Config defaults carry nothing site-specific.
    assert tools._studio_url() == "http://127.0.0.1:8888"
    print("ok: default studio url is loopback")

    # 3. Gates refuse without confirmation (no transport touched).
    out = json.loads(tools.start_training(
        {"config": {"model_name": "x"}, "validate_only": False}))
    assert "confirm='START'" in out["error"], out
    out = json.loads(tools.stop_training({"job_id": "job_1"}))
    assert "confirm='STOP'" in out["error"], out
    out = json.loads(tools.start_training({"config": {}}))
    assert "non-empty" in out["error"], out
    print("ok: START/STOP gates refuse without confirmation")

    # 4. Stubbed transport: request shape + key handling.
    os.environ["UNSLOTH_STUDIO_API_KEY"] = "test-key-not-real"
    captured = {}

    class FakeResp:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self):
            return json.dumps({"result": {"content": [
                {"type": "text", "text": json.dumps({"phase": "training"})}
            ]}}).encode()

    def fake_urlopen(req, timeout=None):
        captured["url"] = req.full_url
        captured["auth"] = req.get_header("Authorization")
        captured["accept"] = req.get_header("Accept")
        captured["payload"] = json.loads(req.data.decode())
        return FakeResp()

    orig = tools.urllib.request.urlopen
    tools.urllib.request.urlopen = fake_urlopen
    try:
        out = tools.studio_status({})
        assert json.loads(out) == {"phase": "training"}, out
        assert captured["url"].endswith("/mcp/"), captured["url"]
        assert captured["auth"] == "Bearer test-key-not-real"
        assert "text/event-stream" in (captured["accept"] or ""), captured
        params = captured["payload"]["params"]
        assert params["name"] == "studio_status" and params["arguments"] == {}
        # Validation path reaches the transport without a gate complaint.
        out = tools.start_training(
            {"config": {"model_name": "x"}, "validate_only": True})
        assert captured["payload"]["params"]["name"] == "start_training"
        assert captured["payload"]["params"]["arguments"]["validate_only"] is True
    finally:
        tools.urllib.request.urlopen = orig
        del os.environ["UNSLOTH_STUDIO_API_KEY"]
    print("ok: MCP request shape + auth header via stubbed transport")

    # 5. The key never appears in output, even on transport failure.
    os.environ["UNSLOTH_STUDIO_API_KEY"] = "test-key-not-real"
    def boom(req, timeout=None):
        raise OSError("connection refused")
    tools.urllib.request.urlopen = boom
    try:
        out = tools.studio_status({})
        assert "test-key-not-real" not in out, out
        assert "unreachable" in out, out
    finally:
        tools.urllib.request.urlopen = orig
        del os.environ["UNSLOTH_STUDIO_API_KEY"]
    print("ok: API key absent from error output")

    print("ALL TESTS PASSED")


if __name__ == "__main__":
    main()
