import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

from pier.agents.factory import AgentFactory
from pier.agents.installed.kimi_code import DEFAULT_KIMI_CODE_VERSION, KimiCode
from pier.models.agent.context import AgentContext
from pier.models.agent.name import AgentName


@dataclass
class _FakeExecResult:
    return_code: int = 0
    stdout: str = ""
    stderr: str = ""


class _FakeEnvironment:
    """Minimal environment stub recording exec calls made by KimiCode.run()."""

    def __init__(self, *, fail_on_run: bool = False) -> None:
        self.calls: list[dict[str, Any]] = []
        self._fail_on_run = fail_on_run

    def agent_process_env(self, env: dict[str, str] | None) -> dict[str, str] | None:
        return env

    async def exec(
        self,
        command: str,
        user: str | int | None = None,
        env: dict[str, str] | None = None,
        cwd: str | None = None,
        timeout_sec: int | None = None,
    ) -> _FakeExecResult:
        self.calls.append(
            {
                "command": command,
                "user": user,
                "env": dict(env) if env is not None else None,
                "cwd": cwd,
                "timeout_sec": timeout_sec,
            }
        )
        if self._fail_on_run and "kimi -m " in command:
            return _FakeExecResult(return_code=1, stderr="simulated failure")
        return _FakeExecResult(return_code=0)


def test_kimi_code_is_registered(tmp_path: Path):
    agent = AgentFactory.create_agent_from_name(
        AgentName.KIMI_CODE,
        logs_dir=tmp_path,
        model_name="openai/kimi-k3-1-pro",
    )

    assert isinstance(agent, KimiCode)
    assert agent.name() == "kimi-code"
    assert agent.SUPPORTS_ATIF is True
    assert agent.version() == DEFAULT_KIMI_CODE_VERSION


def test_kimi_code_install_spec_verifies_pinned_binary_as_agent(
    tmp_path: Path,
):
    agent = KimiCode(
        logs_dir=tmp_path,
        model_name="kimi-k3-1-pro",
        version="0.29.0",
    )

    spec = agent.install_spec()

    assert spec.agent_name == "kimi-code"
    assert spec.version == "0.29.0"
    assert len(spec.steps) == 2

    root_step, agent_step = spec.steps
    assert root_step.user == "root"
    assert "install.sh" not in root_step.run
    assert "https://" not in root_step.run

    assert agent_step.user == "agent"
    assert "install.sh" not in agent_step.run
    assert (
        "https://code.kimi.com/kimi-code/binaries/0.29.0/kimi-code-${TARGET}"
        in agent_step.run
    )
    assert (
        "44f0aed58655790b78fe8ac1bf44217f3fc0e65977abb7426f9edca943ddc444"
        in agent_step.run
    )
    assert (
        "6338898f8dd67f9f823fc0054c142cde0a1e2d1d1e2ebcedb343adcb8165394a"
        in agent_step.run
    )
    assert "sha256sum -c -" in agent_step.run
    assert 'install -m 0755 "$BIN_FILE" "$HOME/.local/bin/kimi"' in agent_step.run
    assert "Expected kimi-code 0.29.0" in agent_step.run
    assert (
        spec.verification_command
        == 'export PATH="$HOME/.local/bin:$PATH"; kimi --version'
    )


def test_kimi_code_requires_sha256_for_unpinned_versions(tmp_path: Path):
    with pytest.raises(ValueError, match="No pinned SHA-256 checksums"):
        KimiCode(logs_dir=tmp_path, model_name="kimi-k3-1-pro", version="9.9.9")

    with pytest.raises(ValueError, match="Invalid SHA-256"):
        KimiCode(
            logs_dir=tmp_path,
            model_name="kimi-k3-1-pro",
            version="9.9.9",
            binary_sha256="not-a-digest",
        )

    custom_digest = "a" * 64
    agent = KimiCode(
        logs_dir=tmp_path,
        model_name="kimi-k3-1-pro",
        version="9.9.9",
        binary_sha256={"linux-x64": custom_digest},
    )
    agent_step = agent.install_spec().steps[1]
    assert custom_digest in agent_step.run
    assert "binaries/9.9.9/kimi-code-${TARGET}" in agent_step.run
    assert agent.parse_version("kimi-code 0.29.0 (linux-x64)") == "0.29.0"


def test_kimi_code_network_allowlist_default_and_custom_url(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    for var in ("KIMI_BASE_URL", "OPENAI_API_BASE", "OPENAI_BASE_URL"):
        monkeypatch.delenv(var, raising=False)

    default_agent = KimiCode(logs_dir=tmp_path, model_name="kimi-k3-1-pro")
    assert set(default_agent.network_allowlist().domains) == {"api.moonshot.ai"}

    custom_agent = KimiCode(
        logs_dir=tmp_path,
        model_name="openai/kimi-k3-1-pro",
        extra_env={"KIMI_BASE_URL": "https://gateway.example.com/v1"},
    )
    assert set(custom_agent.network_allowlist().domains) == {"gateway.example.com"}


def test_kimi_code_resolves_model_provider_and_effort(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    for var in (
        "KIMI_PROVIDER_TYPE",
        "THINK_MODE",
        "KIMI_THINKING_EFFORT",
        "THINK_EFFORT",
    ):
        monkeypatch.delenv(var, raising=False)

    agent = KimiCode(
        logs_dir=tmp_path,
        model_name="openai/kimi-k3-1-pro",
        provider_type="kimi",
        thinking_effort="high",
    )
    assert agent._resolve_model_id() == "kimi-k3-1-pro"
    assert agent._resolve_provider_type() == "kimi"
    assert agent._resolve_thinking_effort() == "high"

    env_agent = KimiCode(
        logs_dir=tmp_path,
        model_name="kimi-k3-1-pro",
        extra_env={"THINK_MODE": "kimi", "THINK_EFFORT": "low"},
    )
    assert env_agent._resolve_provider_type() == "kimi"
    assert env_agent._resolve_thinking_effort() == "low"


@pytest.mark.asyncio
async def test_kimi_code_run_writes_config_hides_secret_and_cleans_up(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    for var in ("KIMI_API_KEY", "OPENAI_API_KEY", "KIMI_BASE_URL"):
        monkeypatch.delenv(var, raising=False)

    secret = "sk-test-secret-value-12345"
    agent = KimiCode(
        logs_dir=tmp_path,
        model_name="openai/kimi-k3-1-pro",
        thinking_effort="max",
        reasoning_key="reasoning_content",
        extra_env={
            "KIMI_API_KEY": secret,
            "KIMI_BASE_URL": "https://gateway.example.com/v1/",
        },
    )
    env = _FakeEnvironment()
    context = AgentContext()

    await agent.run("Fix the bug", env, context)  # type: ignore[arg-type]

    assert len(env.calls) == 4
    setup_call, run_call, copy_call, cleanup_call = env.calls

    # Setup seeds migrations-effort.json and config.toml without embedding the raw key in argv.
    assert "migrations-effort.json" in setup_call["command"]
    assert "thinking-effort-max-to-high" in setup_call["command"]
    assert 'default_permission_mode = "auto"' in setup_call["command"]
    assert 'reasoning_key = "reasoning_content"' in setup_call["command"]
    assert secret not in setup_call["command"]
    assert setup_call["env"]["KIMI_EVAL_API_KEY"] == secret
    assert setup_call["env"]["KIMI_EVAL_BASE_URL"] == "https://gateway.example.com/v1"

    # Main run strips API keys from its process environment.
    assert (
        "kimi -m eval/kimi-k3-1-pro -p 'Fix the bug' --output-format stream-json"
        in run_call["command"]
    )
    assert "KIMI_EVAL_API_KEY" not in run_call["env"]
    assert secret not in run_call["command"]

    # Post-run copies sessions and logs (never config.toml) and wipes /tmp/kimi-code-home.
    assert "/sessions" in copy_call["command"]
    assert "config.toml" not in copy_call["command"]
    assert "rm -rf /tmp/kimi-code-home" in cleanup_call["command"]


@pytest.mark.asyncio
async def test_kimi_code_run_cleans_up_on_nonzero_exit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.delenv("KIMI_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    agent = KimiCode(
        logs_dir=tmp_path,
        model_name="kimi-k3-1-pro",
        extra_env={"KIMI_API_KEY": "sk-cleanup-check"},
    )
    env = _FakeEnvironment(fail_on_run=True)

    with pytest.raises(RuntimeError, match="Command failed"):
        await agent.run("Solve task", env, AgentContext())  # type: ignore[arg-type]

    assert any("rm -rf /tmp/kimi-code-home" in c["command"] for c in env.calls)


def test_kimi_code_converts_wire_jsonl_to_atif_and_populates_context(tmp_path: Path):
    wire_dir = tmp_path / "sessions" / "sess-abc" / "agents" / "main"
    wire_dir.mkdir(parents=True)
    events = [
        {"type": "metadata", "protocol_version": "1.1", "created_at": 1779256791085},
        {
            "type": "context.append_message",
            "message": {
                "role": "user",
                "content": [{"type": "text", "text": "Fix the failing test."}],
                "toolCalls": [],
            },
            "time": 1779256800000,
        },
        {"type": "llm.request", "thinkingEffort": "max", "time": 1779256800050},
        {
            "type": "context.append_loop_event",
            "event": {"type": "step.begin", "uuid": "s1", "turnId": "0", "step": 1},
            "time": 1779256800100,
        },
        {
            "type": "context.append_loop_event",
            "event": {
                "type": "content.part",
                "uuid": "c1",
                "stepUuid": "s1",
                "part": {"type": "think", "think": "Let me inspect the test file."},
            },
            "time": 1779256800150,
        },
        {
            "type": "context.append_loop_event",
            "event": {
                "type": "content.part",
                "uuid": "c2",
                "stepUuid": "s1",
                "part": {"type": "text", "text": "Reading test file."},
            },
            "time": 1779256800200,
        },
        {
            "type": "context.append_loop_event",
            "event": {
                "type": "tool.call",
                "uuid": "tc1",
                "stepUuid": "s1",
                "toolCallId": "call_1",
                "name": "Read",
                "args": {"path": "tests/test_app.py"},
            },
            "time": 1779256800250,
        },
        {
            "type": "context.append_loop_event",
            "event": {
                "type": "tool.result",
                "parentUuid": "tc1",
                "toolCallId": "call_1",
                "result": {"output": "assert 1 == 2"},
            },
            "time": 1779256800300,
        },
        {
            "type": "context.append_loop_event",
            "event": {
                "type": "step.end",
                "uuid": "s1",
                "finishReason": "tool_use",
                "usage": {
                    "inputOther": 100,
                    "inputCacheRead": 40,
                    "inputCacheCreation": 10,
                    "output": 25,
                },
            },
            "time": 1779256800350,
        },
        {
            "type": "context.apply_compaction",
            "summary": "compacted",
            "compactedCount": 1,
            "tokensBefore": 150,
            "tokensAfter": 50,
            "time": 1779256800400,
        },
        {
            "type": "context.append_loop_event",
            "event": {"type": "step.begin", "uuid": "s2", "turnId": "0", "step": 2},
            "time": 1779256800500,
        },
        {
            "type": "context.append_loop_event",
            "event": {
                "type": "content.part",
                "uuid": "c3",
                "stepUuid": "s2",
                "part": {"type": "text", "text": "Fixed the test."},
            },
            "time": 1779256800600,
        },
        {
            "type": "context.append_loop_event",
            "event": {
                "type": "step.end",
                "uuid": "s2",
                "finishReason": "end_turn",
                "usage": {
                    "inputOther": 200,
                    "inputCacheRead": 50,
                    "inputCacheCreation": 0,
                    "output": 15,
                },
            },
            "time": 1779256800700,
        },
    ]
    (wire_dir / "wire.jsonl").write_text(
        "\n".join(json.dumps(e) for e in events) + "\n", encoding="utf-8"
    )

    agent = KimiCode(
        logs_dir=tmp_path,
        model_name="openai/kimi-k3-1-pro",
        thinking_effort="max",
    )
    context = AgentContext()
    agent.populate_context_post_run(context)

    assert context.n_input_tokens == 400
    assert context.n_cache_tokens == 90
    assert context.n_output_tokens == 40
    assert context.peak_context_tokens == 250
    assert context.summarization_count == 1
    assert context.n_agent_steps == 2
    assert context.metadata == {
        "kimi_code_version": DEFAULT_KIMI_CODE_VERSION,
        "provider_type": "openai",
        "configured_thinking_effort": "max",
        "observed_thinking_efforts": ["max"],
    }

    trajectory_path = tmp_path / "trajectory.json"
    assert trajectory_path.is_file()
    atif = json.loads(trajectory_path.read_text(encoding="utf-8"))
    assert atif["schema_version"] == "ATIF-v1.7"
    assert atif["session_id"] == "sess-abc"
    assert atif["agent"]["name"] == "kimi-code"
    assert len(atif["steps"]) == 3
    assert atif["steps"][0]["source"] == "user"
    assert atif["steps"][0]["message"] == "Fix the failing test."
    assert atif["steps"][1]["source"] == "agent"
    assert atif["steps"][1]["reasoning_content"] == "Let me inspect the test file."
    assert atif["steps"][1]["message"] == "Reading test file."
    assert atif["steps"][1]["tool_calls"][0]["function_name"] == "Read"
    assert atif["steps"][1]["observation"]["results"][0]["content"] == "assert 1 == 2"
    assert atif["steps"][1]["metrics"]["prompt_tokens"] == 150
    assert atif["steps"][2]["message"] == "Fixed the test."
    assert atif["final_metrics"]["extra"]["peak_context_tokens"] == 250
    assert atif["final_metrics"]["extra"]["summarization_count"] == 1
