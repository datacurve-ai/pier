"""Pier installed agent adapter for Moonshot AI's Kimi Code CLI (>= 0.29.0)."""

from __future__ import annotations

import json
import re
import shlex
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Any

from pier.agents.installed.base import BaseInstalledAgent, with_prompt_template
from pier.agents.network import allowlist_from_urls
from pier.environments.base import BaseEnvironment
from pier.models.agent.context import AgentContext
from pier.models.agent.install import AgentInstallSpec, InstallStep
from pier.models.agent.name import AgentName
from pier.models.agent.network import NetworkAllowlist
from pier.models.trajectories import (
    Agent,
    FinalMetrics,
    Metrics,
    Observation,
    ObservationResult,
    Step,
    ToolCall,
    Trajectory,
)
from pier.models.trial.paths import EnvironmentPaths
from pier.utils.trajectory_metrics import (
    extra_with_context_metrics,
    peak_context_tokens_from_steps,
    populate_context_from_final_metrics,
    sum_known,
)
from pier.utils.trajectory_utils import format_trajectory_json

DEFAULT_KIMI_CODE_VERSION = "0.29.0"
DEFAULT_MAX_CONTEXT_SIZE = 1_048_576
DEFAULT_MAX_RETRIES_PER_STEP = 10

_KIMI_BINARY_BASE_URL = "https://code.kimi.com/kimi-code/binaries"
_SHA256_RE = re.compile(r"^[0-9a-fA-F]{64}$")
_VERSION_RE = re.compile(r"^[0-9A-Za-z._+-]+$")
_SUPPORTED_TARGETS = ("linux-x64", "linux-arm64", "darwin-x64", "darwin-arm64")

# SHA-256 digests from https://code.kimi.com/kimi-code/binaries/0.29.0/manifest.json
_PINNED_BINARY_SHA256: dict[str, dict[str, str]] = {
    "0.29.0": {
        "linux-x64": "44f0aed58655790b78fe8ac1bf44217f3fc0e65977abb7426f9edca943ddc444",
        "linux-arm64": "6338898f8dd67f9f823fc0054c142cde0a1e2d1d1e2ebcedb343adcb8165394a",
        "darwin-x64": "afd1c85bb2b7735181ceb06c8370875f63652034a8cb6f3845cc2b09d2ac189c",
        "darwin-arm64": "5cccf53604f20c5499ea10c3094298f49a1ad59fa90cddd9fd7e0ba44815fdd3",
    },
}


@dataclass
class _PendingStep:
    """In-flight agent step accumulated from kimi-code wire.jsonl loop events."""

    uuid: str | None
    timestamp: str | None = None
    text_parts: list[str] = field(default_factory=list)
    thinking_parts: list[str] = field(default_factory=list)
    tool_calls: list[ToolCall] = field(default_factory=list)
    observations: list[ObservationResult] = field(default_factory=list)
    metrics: Metrics | None = None
    completed: bool = False


class KimiCode(BaseInstalledAgent):
    """Pier installed agent for Moonshot AI's Kimi Code CLI (``>= 0.29.0``).

    Downloads the pinned ``kimi-code`` release binary as the agent user,
    verifies its SHA-256 digest and reported version before installing into
    ``$HOME/.local/bin/kimi``, writes a headless ``config.toml`` inside an
    isolated ``KIMI_CODE_HOME`` directory (with credentials removed on exit),
    restricts sandbox egress via :meth:`network_allowlist`, and converts
    session ``wire.jsonl`` logs into augmented ATIF v1.7 trajectories.
    """

    SUPPORTS_ATIF: bool = True
    _OUTPUT_FILENAME = "kimi-code.jsonl"
    _REMOTE_KIMI_HOME = PurePosixPath("/tmp/kimi-code-home")

    def __init__(
        self,
        *args: Any,
        version: str | None = None,
        binary_sha256: str | dict[str, str] | None = None,
        provider_type: str | None = None,
        thinking_effort: str | None = None,
        max_context_size: int | None = None,
        max_retries_per_step: int | None = None,
        reasoning_key: str | None = None,
        **kwargs: Any,
    ) -> None:
        resolved_version = version or DEFAULT_KIMI_CODE_VERSION
        if not _VERSION_RE.fullmatch(resolved_version):
            raise ValueError(f"Invalid kimi-code version: {resolved_version!r}")
        self._binary_sha256 = self._resolve_binary_checksums(
            resolved_version, binary_sha256
        )
        super().__init__(*args, version=resolved_version, **kwargs)
        self._provider_type = provider_type
        self._thinking_effort = thinking_effort
        self._max_context_size = (
            int(max_context_size) if max_context_size else DEFAULT_MAX_CONTEXT_SIZE
        )
        self._max_retries_per_step = (
            int(max_retries_per_step)
            if max_retries_per_step is not None
            else DEFAULT_MAX_RETRIES_PER_STEP
        )
        self._reasoning_key = reasoning_key

    @staticmethod
    def _resolve_binary_checksums(
        version: str, binary_sha256: str | dict[str, str] | None
    ) -> dict[str, str]:
        if binary_sha256 is None:
            pinned = _PINNED_BINARY_SHA256.get(version)
            if pinned is None:
                raise ValueError(
                    f"No pinned SHA-256 checksums for kimi-code {version!r}. "
                    "Pass binary_sha256='<64-hex-sha256>' or a target->sha256 mapping."
                )
            return dict(pinned)
        if isinstance(binary_sha256, str):
            digest = binary_sha256.strip().lower()
            if not _SHA256_RE.fullmatch(digest):
                raise ValueError(
                    f"Invalid SHA-256 digest for kimi-code: {binary_sha256!r}"
                )
            return {"*": digest}
        if isinstance(binary_sha256, dict) and binary_sha256:
            normalized: dict[str, str] = {}
            for target, raw_digest in binary_sha256.items():
                if target not in _SUPPORTED_TARGETS:
                    raise ValueError(
                        f"Unsupported kimi-code target {target!r}; "
                        f"expected one of {', '.join(_SUPPORTED_TARGETS)}"
                    )
                digest = str(raw_digest).strip().lower()
                if not _SHA256_RE.fullmatch(digest):
                    raise ValueError(
                        f"Invalid SHA-256 digest for target {target!r}: {raw_digest!r}"
                    )
                normalized[target] = digest
            return normalized
        raise ValueError(
            "binary_sha256 must be a 64-char hex string or non-empty target->sha256 dict"
        )

    @staticmethod
    def name() -> str:
        return AgentName.KIMI_CODE.value

    def get_version_command(self) -> str | None:
        return 'export PATH="$HOME/.local/bin:$PATH"; kimi --version'

    def parse_version(self, stdout: str) -> str:
        text = stdout.strip()
        match = re.search(r"(\d+\.\d+\.\d+(?:[-+][0-9A-Za-z.-]+)?)", text)
        if match:
            return match.group(1)
        for line in text.splitlines():
            line = line.strip()
            if line:
                return line
        return text

    def _resolve_base_url(self) -> str:
        for key in ("KIMI_BASE_URL", "OPENAI_API_BASE", "OPENAI_BASE_URL"):
            if val := self._get_env(key):
                return val.rstrip("/")
        return "https://api.moonshot.ai/v1"

    def _resolve_api_key(self) -> str:
        for key in ("KIMI_API_KEY", "OPENAI_API_KEY"):
            if val := self._get_env(key):
                return val
        raise ValueError(
            "Missing API key for KimiCode agent: set KIMI_API_KEY or OPENAI_API_KEY"
        )

    def _resolve_provider_type(self) -> str:
        if self._provider_type:
            return self._provider_type
        if val := self._get_env("KIMI_PROVIDER_TYPE"):
            return val
        think_mode = (self._get_env("THINK_MODE") or "").strip().lower()
        if think_mode == "kimi":
            return "kimi"
        return "openai"

    def _resolve_thinking_effort(self) -> str:
        if self._thinking_effort:
            return self._thinking_effort
        for key in ("KIMI_THINKING_EFFORT", "THINK_EFFORT"):
            if val := self._get_env(key):
                return val.strip()
        return "max"

    def _resolve_model_id(self) -> str:
        if not self.model_name:
            raise ValueError("Model name is required for KimiCode agent")
        # Accept "openai/kimi-k3-1-pro", "kimi/kimi-k3-1-pro", or bare "kimi-k3-1-pro".
        return self.model_name.split("/", 1)[-1]

    def network_allowlist(self) -> NetworkAllowlist:
        urls: list[str] = []
        for key in ("KIMI_BASE_URL", "OPENAI_API_BASE", "OPENAI_BASE_URL"):
            if val := self._get_env(key):
                urls.append(val)
        return allowlist_from_urls(
            urls, default_domains=[] if urls else ["api.moonshot.ai"]
        )

    def install_spec(self) -> AgentInstallSpec:
        version = self._version or DEFAULT_KIMI_CODE_VERSION
        root_run = (
            "set -euo pipefail; "
            "if ! command -v curl >/dev/null 2>&1; then "
            "  if command -v apt-get >/dev/null 2>&1; then "
            "    apt-get update && apt-get install -y --no-install-recommends curl ca-certificates; "
            "  elif command -v apk >/dev/null 2>&1; then "
            "    apk add --no-cache curl ca-certificates bash; "
            "  elif command -v dnf >/dev/null 2>&1; then "
            "    dnf install -y curl ca-certificates; "
            "  elif command -v yum >/dev/null 2>&1; then "
            "    yum install -y curl ca-certificates; "
            "  fi; "
            "fi"
        )

        if "*" in self._binary_sha256:
            checksum_block = f'EXPECTED_SHA256="{self._binary_sha256["*"]}"'
        else:
            case_arms = "\n".join(
                f'  {target}) EXPECTED_SHA256="{digest}" ;;'
                for target, digest in sorted(self._binary_sha256.items())
            )
            checksum_block = (
                'case "$TARGET" in\n'
                f"{case_arms}\n"
                '  *) echo "No pinned SHA-256 for kimi-code target: $TARGET" >&2; exit 1 ;;\n'
                "esac"
            )

        version_regex = re.escape(version)
        agent_run = f"""
set -euo pipefail
case "$(uname -s)" in
  Linux) OS="linux" ;;
  Darwin) OS="darwin" ;;
  *) echo "Unsupported OS: $(uname -s)" >&2; exit 1 ;;
esac
case "$(uname -m)" in
  x86_64|amd64) ARCH="x64" ;;
  arm64|aarch64) ARCH="arm64" ;;
  *) echo "Unsupported architecture: $(uname -m)" >&2; exit 1 ;;
esac
if [ "$OS" = "linux" ] && {{ [ -f /lib/libc.musl-x86_64.so.1 ] || [ -f /lib/libc.musl-aarch64.so.1 ]; }}; then
  echo "Alpine/musl Linux is not supported by kimi-code glibc binaries" >&2
  exit 1
fi
TARGET="${{OS}}-${{ARCH}}"
{checksum_block}
TMPDIR_KIMI="$(mktemp -d)"
trap 'rm -rf "$TMPDIR_KIMI"' EXIT
BIN_URL="{_KIMI_BINARY_BASE_URL}/{version}/kimi-code-${{TARGET}}"
BIN_FILE="${{TMPDIR_KIMI}}/kimi"
curl -fsSL "$BIN_URL" -o "$BIN_FILE"
if command -v sha256sum >/dev/null 2>&1; then
  printf '%s  %s\\n' "$EXPECTED_SHA256" "$BIN_FILE" | sha256sum -c -
elif command -v shasum >/dev/null 2>&1; then
  printf '%s  %s\\n' "$EXPECTED_SHA256" "$BIN_FILE" | shasum -a 256 -c -
else
  echo "sha256sum or shasum is required to verify kimi-code" >&2
  exit 1
fi
chmod 0755 "$BIN_FILE"
ACTUAL_VERSION="$("$BIN_FILE" --version)"
printf '%s\\n' "$ACTUAL_VERSION"
printf '%s\\n' "$ACTUAL_VERSION" | grep -Eq {shlex.quote(f"(^|[^0-9]){version_regex}([^0-9]|$)")} || {{
  echo "Expected kimi-code {version}, got: $ACTUAL_VERSION" >&2
  exit 1
}}
mkdir -p "$HOME/.local/bin"
install -m 0755 "$BIN_FILE" "$HOME/.local/bin/kimi"
touch "$HOME/.bashrc"
grep -Fq 'export PATH="$HOME/.local/bin:$PATH"' "$HOME/.bashrc" || echo 'export PATH="$HOME/.local/bin:$PATH"' >> "$HOME/.bashrc"
export PATH="$HOME/.local/bin:$PATH"
kimi --version
""".strip()

        return AgentInstallSpec(
            agent_name=self.name(),
            version=version,
            steps=[
                InstallStep(
                    user="root",
                    env={"DEBIAN_FRONTEND": "noninteractive"},
                    run=root_run,
                ),
                InstallStep(
                    user="agent",
                    run=agent_run,
                ),
            ],
            verification_command=self.get_version_command(),
        )

    @with_prompt_template
    async def run(
        self, instruction: str, environment: BaseEnvironment, context: AgentContext
    ) -> None:
        model_id = self._resolve_model_id()
        base_url = self._resolve_base_url()
        api_key = self._resolve_api_key()
        provider_type = self._resolve_provider_type()
        effort = self._resolve_thinking_effort()
        reasoning_key = self._reasoning_key or self._get_env("KIMI_MODEL_REASONING_KEY")

        model_alias = f"eval/{model_id}"
        remote_home = self._REMOTE_KIMI_HOME.as_posix()
        agent_dir = EnvironmentPaths.agent_dir.as_posix()
        output_file = (EnvironmentPaths.agent_dir / self._OUTPUT_FILENAME).as_posix()

        run_env = self.build_process_env(
            {
                "KIMI_CODE_HOME": remote_home,
                "KIMI_DISABLE_TELEMETRY": "1",
                "KIMI_CODE_NO_AUTO_UPDATE": "1",
                "KIMI_DISABLE_CRON": "1",
                "KIMI_EVAL_BASE_URL": base_url,
            }
        )
        # Ensure API keys are not passed in long-running exec environments;
        # kimi-code reads credentials exclusively from config.toml.
        for secret_key in ("KIMI_API_KEY", "OPENAI_API_KEY", "KIMI_EVAL_API_KEY"):
            run_env.pop(secret_key, None)

        setup_env = {**run_env, "KIMI_EVAL_API_KEY": api_key}

        # Build config.toml with shell-expanded key/base_url so the API key never
        # appears verbatim in the command string logged by Pier.
        reasoning_line = (
            f"reasoning_key = {json.dumps(reasoning_key)}\n"
            if reasoning_key and provider_type == "openai"
            else ""
        )
        config_lines = [
            f"default_model = {json.dumps(model_alias)}",
            'default_permission_mode = "auto"',
            "telemetry = false",
            "",
            "[providers.eval]",
            f"type = {json.dumps(provider_type)}",
            'base_url = "${KIMI_EVAL_BASE_URL}"',
            'api_key = "${KIMI_EVAL_API_KEY}"',
            "",
            f"[models.{json.dumps(model_alias)}]",
            'provider = "eval"',
            f"model = {json.dumps(model_id)}",
            f"max_context_size = {self._max_context_size}",
            'capabilities = ["thinking", "always_thinking", "image_in", "tool_use"]',
            'support_efforts = ["low", "medium", "high", "xhigh", "max"]',
            f"default_effort = {json.dumps(effort)}",
        ]
        if reasoning_line:
            config_lines.append(reasoning_line.rstrip("\n"))
        config_lines.extend(
            [
                "",
                "[thinking]",
                "enabled = true",
                f"effort = {json.dumps(effort)}",
                'keep = "all"',
                "",
                "[loop_control]",
                f"max_retries_per_step = {self._max_retries_per_step}",
                "",
                "[tools]",
                'disabled = ["EnterPlanMode", "ExitPlanMode"]',
            ]
        )
        config_toml_template = "\n".join(config_lines)

        # Pre-seed migrations-effort.json so kimi-code 0.29.0 does not silently
        # rewrite thinking.effort = "max" to "high" on a fresh KIMI_CODE_HOME.
        setup_cmd = (
            f"mkdir -p {shlex.quote(remote_home)} {shlex.quote(agent_dir)} && "
            f"chmod 700 {shlex.quote(remote_home)} && "
            f"cat > {shlex.quote(remote_home + '/migrations-effort.json')} <<'JSON'\n"
            '{"thinking-effort-max-to-high": "2026-01-01T00:00:00.000Z"}\n'
            "JSON\n"
            f"cat > {shlex.quote(remote_home + '/config.toml')} <<TOML\n"
            f"{config_toml_template}\n"
            "TOML\n"
            f"chmod 600 {shlex.quote(remote_home + '/config.toml')}"
        )
        await self.exec_as_agent(environment, command=setup_cmd, env=setup_env)

        escaped_instruction = shlex.quote(instruction)
        run_cmd = (
            'export PATH="$HOME/.local/bin:$PATH"; '
            f"kimi -m {shlex.quote(model_alias)} "
            f"-p {escaped_instruction} "
            "--output-format stream-json "
            f"2>&1 </dev/null | tee {shlex.quote(output_file)}"
        )

        try:
            await self.exec_as_agent(environment, command=run_cmd, env=run_env)
        finally:
            # Copy session wire logs and diagnostic logs (never config.toml / API key).
            try:
                copy_cmd = (
                    f"mkdir -p {shlex.quote(agent_dir)}\n"
                    f"if [ -d {shlex.quote(remote_home + '/sessions')} ]; then\n"
                    f"  rm -rf {shlex.quote(agent_dir + '/sessions')}\n"
                    f"  cp -R {shlex.quote(remote_home + '/sessions')} {shlex.quote(agent_dir + '/sessions')}\n"
                    "fi\n"
                    f"if [ -d {shlex.quote(remote_home + '/logs')} ]; then\n"
                    f"  rm -rf {shlex.quote(agent_dir + '/kimi-logs')}\n"
                    f"  cp -R {shlex.quote(remote_home + '/logs')} {shlex.quote(agent_dir + '/kimi-logs')}\n"
                    "fi"
                )
                await self.exec_as_agent(environment, command=copy_cmd, env=run_env)
            except Exception:
                pass
            # Always remove config.toml / API key from the container filesystem.
            try:
                await self.exec_as_agent(
                    environment,
                    command=f"rm -rf {shlex.quote(remote_home)}",
                    env=run_env,
                )
            except Exception:
                pass

    @staticmethod
    def _millis_to_iso(timestamp_ms: Any) -> str | None:
        if not isinstance(timestamp_ms, (int, float)) or isinstance(timestamp_ms, bool):
            return None
        try:
            return datetime.fromtimestamp(
                timestamp_ms / 1000, tz=timezone.utc
            ).isoformat()
        except (OSError, ValueError, OverflowError):
            return None

    @staticmethod
    def _extract_usage_counts(usage: dict[str, Any]) -> tuple[int, int, int]:
        input_other = int(usage.get("inputOther") or 0)
        cache_read = int(usage.get("inputCacheRead") or 0)
        cache_create = int(usage.get("inputCacheCreation") or 0)
        output = int(usage.get("output") or 0)
        return input_other + cache_read + cache_create, cache_read, output

    @staticmethod
    def _extract_message_text(content: Any) -> str:
        if isinstance(content, str):
            return content
        if not isinstance(content, list):
            return ""
        parts: list[str] = []
        for item in content:
            if isinstance(item, dict) and item.get("type") == "text":
                text = item.get("text")
                if isinstance(text, str):
                    parts.append(text)
            elif isinstance(item, str):
                parts.append(item)
        return "".join(parts)

    @staticmethod
    def _normalize_tool_result(result: Any) -> str | None:
        if result is None:
            return None
        if isinstance(result, str):
            return result
        if isinstance(result, dict):
            if isinstance(result.get("output"), str) and len(result) == 1:
                return result["output"]
            return json.dumps(result, ensure_ascii=False)
        return json.dumps(result, ensure_ascii=False)

    def _find_wire_files(self) -> list[Path]:
        sessions_root = self.logs_dir / "sessions"
        if not sessions_root.is_dir():
            return []
        wire_files = sorted(sessions_root.rglob("wire.jsonl"))
        # Prefer the primary agent wire file first when subagent wire files exist.
        wire_files.sort(
            key=lambda p: (0 if p.parent.name == "main" else 1, p.as_posix())
        )
        return wire_files

    @staticmethod
    def _read_jsonl(path: Path) -> list[dict[str, Any]]:
        events: list[dict[str, Any]] = []
        try:
            lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError:
            return events
        for raw in lines:
            raw = raw.strip()
            if not raw:
                continue
            try:
                parsed = json.loads(raw)
            except json.JSONDecodeError:
                continue
            if isinstance(parsed, dict):
                events.append(parsed)
        return events

    def _extract_session_id(self, wire_path: Path) -> str:
        # Session wire files live under sessions/<session_id>/agents/<agent>/wire.jsonl
        # or sessions/<session_id>/wire.jsonl.
        sessions_root = self.logs_dir / "sessions"
        try:
            rel = wire_path.relative_to(sessions_root)
            if rel.parts:
                return rel.parts[0]
        except ValueError:
            pass
        return "unknown"

    def _convert_wire_events_to_trajectory(
        self,
        events: list[dict[str, Any]],
        *,
        session_id: str = "unknown",
    ) -> tuple[Trajectory | None, set[str], int]:
        """Convert kimi-code ``wire.jsonl`` events to an augmented ATIF v1.7 trajectory.

        Returns ``(trajectory, observed_thinking_efforts, completed_agent_steps)``.
        """
        steps: list[Step] = []
        pending_order: list[_PendingStep] = []
        pending_by_uuid: dict[str, _PendingStep] = {}
        pending_by_tool_call_id: dict[str, _PendingStep] = {}
        pending_by_tool_uuid: dict[str, _PendingStep] = {}
        efforts_seen: set[str] = set()
        summarization_count = 0
        usage_records: list[tuple[int, int, int]] = []
        completed_agent_steps = 0

        def get_or_create_pending(
            step_uuid: str | None, timestamp: str | None
        ) -> _PendingStep:
            if step_uuid and step_uuid in pending_by_uuid:
                return pending_by_uuid[step_uuid]
            if pending_order and not pending_order[-1].completed:
                return pending_order[-1]
            pending = _PendingStep(uuid=step_uuid, timestamp=timestamp)
            pending_order.append(pending)
            if step_uuid:
                pending_by_uuid[step_uuid] = pending
            return pending

        def flush_pending(pending: _PendingStep) -> None:
            if (
                not pending.completed
                and not pending.text_parts
                and not pending.thinking_parts
                and not pending.tool_calls
                and not pending.observations
                and pending.metrics is None
            ):
                return
            reasoning = "".join(pending.thinking_parts).strip() or None
            message = "".join(pending.text_parts).strip()
            steps.append(
                Step(
                    step_id=len(steps) + 1,
                    timestamp=pending.timestamp,
                    source="agent",
                    model_name=self.model_name,
                    message=message,
                    reasoning_content=reasoning,
                    tool_calls=pending.tool_calls or None,
                    observation=(
                        Observation(results=pending.observations)
                        if pending.observations
                        else None
                    ),
                    metrics=pending.metrics,
                    llm_call_count=1,
                )
            )

        def flush_all_pending() -> None:
            while pending_order:
                flush_pending(pending_order.pop(0))
            pending_by_uuid.clear()
            pending_by_tool_call_id.clear()
            pending_by_tool_uuid.clear()

        for ev in events:
            ev_type = ev.get("type")
            ts = self._millis_to_iso(ev.get("time"))

            if ev_type == "llm.request":
                if effort := ev.get("thinkingEffort"):
                    efforts_seen.add(str(effort))
                continue

            if ev_type == "usage.record":
                usage = ev.get("usage")
                if isinstance(usage, dict):
                    usage_records.append(self._extract_usage_counts(usage))
                continue

            if ev_type == "context.apply_compaction":
                summarization_count += 1
                continue

            if ev_type == "context.append_message":
                message = ev.get("message")
                if isinstance(message, dict) and message.get("role") == "user":
                    flush_all_pending()
                    text = self._extract_message_text(message.get("content"))
                    steps.append(
                        Step(
                            step_id=len(steps) + 1,
                            timestamp=ts,
                            source="user",
                            message=text,
                        )
                    )
                continue

            if ev_type != "context.append_loop_event":
                continue

            inner = ev.get("event")
            if not isinstance(inner, dict):
                continue
            inner_type = inner.get("type")

            if inner_type == "step.begin":
                step_uuid = (
                    str(inner["uuid"]) if inner.get("uuid") is not None else None
                )
                pending = _PendingStep(uuid=step_uuid, timestamp=ts)
                pending_order.append(pending)
                if step_uuid:
                    pending_by_uuid[step_uuid] = pending
            elif inner_type == "content.part":
                step_uuid = (
                    str(inner["stepUuid"])
                    if inner.get("stepUuid") is not None
                    else None
                )
                pending = get_or_create_pending(step_uuid, ts)
                part = inner.get("part")
                if isinstance(part, dict):
                    part_type = part.get("type")
                    if part_type == "think":
                        think = part.get("think")
                        if isinstance(think, str) and think:
                            pending.thinking_parts.append(think)
                    elif part_type == "text":
                        text = part.get("text")
                        if isinstance(text, str) and text:
                            pending.text_parts.append(text)
            elif inner_type == "tool.call":
                step_uuid = (
                    str(inner["stepUuid"])
                    if inner.get("stepUuid") is not None
                    else None
                )
                pending = get_or_create_pending(step_uuid, ts)
                call_id = str(inner.get("toolCallId") or inner.get("uuid") or "")
                fn_name = str(inner.get("name") or "")
                raw_args = inner.get("args")
                args: dict[str, Any] = (
                    raw_args
                    if isinstance(raw_args, dict)
                    else {"raw": raw_args}
                    if raw_args is not None
                    else {}
                )
                pending.tool_calls.append(
                    ToolCall(
                        tool_call_id=call_id,
                        function_name=fn_name,
                        arguments=args,
                    )
                )
                if call_id:
                    pending_by_tool_call_id[call_id] = pending
                if inner.get("uuid") is not None:
                    pending_by_tool_uuid[str(inner["uuid"])] = pending
            elif inner_type == "tool.result":
                call_id = (
                    str(inner["toolCallId"])
                    if inner.get("toolCallId") is not None
                    else None
                )
                parent_uuid = (
                    str(inner["parentUuid"])
                    if inner.get("parentUuid") is not None
                    else None
                )
                target = (
                    pending_by_tool_call_id.get(call_id) if call_id else None
                ) or (pending_by_tool_uuid.get(parent_uuid) if parent_uuid else None)
                if target is None:
                    target = get_or_create_pending(None, ts)
                target.observations.append(
                    ObservationResult(
                        source_call_id=call_id,
                        content=self._normalize_tool_result(inner.get("result")),
                    )
                )
            elif inner_type == "step.end":
                completed_agent_steps += 1
                step_uuid = (
                    str(inner["uuid"]) if inner.get("uuid") is not None else None
                )
                pending = get_or_create_pending(step_uuid, ts)
                if pending.timestamp is None:
                    pending.timestamp = ts
                usage = inner.get("usage")
                if isinstance(usage, dict):
                    inp, cache, out = self._extract_usage_counts(usage)
                    pending.metrics = Metrics(
                        prompt_tokens=inp,
                        completion_tokens=out,
                        cached_tokens=cache,
                    )
                pending.completed = True

        flush_all_pending()

        if not steps:
            return None, efforts_seen, completed_agent_steps

        agent_steps = [s for s in steps if s.source == "agent"]
        total_prompt = sum_known(
            s.metrics.prompt_tokens if s.metrics else None for s in agent_steps
        )
        total_completion = sum_known(
            s.metrics.completion_tokens if s.metrics else None for s in agent_steps
        )
        total_cached = sum_known(
            s.metrics.cached_tokens if s.metrics else None for s in agent_steps
        )
        peak_context = peak_context_tokens_from_steps(steps)

        # Fall back to usage.record aggregates if any agent step omitted per-step usage.
        if usage_records and (total_prompt is None or total_completion is None):
            total_prompt = sum(r[0] for r in usage_records)
            total_cached = sum(r[1] for r in usage_records)
            total_completion = sum(r[2] for r in usage_records)
            if peak_context is None:
                peak_context = max(r[0] for r in usage_records)

        final_metrics = FinalMetrics(
            total_prompt_tokens=total_prompt,
            total_completion_tokens=total_completion,
            total_cached_tokens=total_cached,
            total_steps=len(steps),
            extra=extra_with_context_metrics(
                None,
                peak_context_tokens=peak_context,
                summarization_count=summarization_count,
            ),
        )

        trajectory = Trajectory(
            schema_version="ATIF-v1.7",
            session_id=session_id,
            agent=Agent(
                name=self.name(),
                version=self.version() or "unknown",
                model_name=self.model_name,
            ),
            steps=steps,
            final_metrics=final_metrics,
        )
        return trajectory, efforts_seen, completed_agent_steps

    def populate_context_post_run(self, context: AgentContext) -> None:
        wire_files = self._find_wire_files()
        efforts_seen: set[str] = set()
        total_completed_steps = 0
        primary_trajectory: Trajectory | None = None

        # Aggregate usage across all wire files (e.g. main + subagents) while emitting
        # the primary session wire log as trajectory.json.
        fallback_input = 0
        fallback_cache = 0
        fallback_output = 0
        fallback_peak = 0

        for wire_path in wire_files:
            events = self._read_jsonl(wire_path)
            if not events:
                continue

            is_primary = primary_trajectory is None
            if is_primary:
                trajectory, file_efforts, completed = (
                    self._convert_wire_events_to_trajectory(
                        events, session_id=self._extract_session_id(wire_path)
                    )
                )
                primary_trajectory = trajectory
                efforts_seen.update(file_efforts)
                total_completed_steps += completed

            saw_usage_record = False
            step_end_usages: list[dict[str, Any]] = []
            for ev in events:
                ev_type = ev.get("type")
                if ev_type == "llm.request" and ev.get("thinkingEffort"):
                    efforts_seen.add(str(ev["thinkingEffort"]))
                elif ev_type == "usage.record":
                    usage = ev.get("usage")
                    if isinstance(usage, dict):
                        saw_usage_record = True
                        inp, cache, out = self._extract_usage_counts(usage)
                        fallback_input += inp
                        fallback_cache += cache
                        fallback_output += out
                        fallback_peak = max(fallback_peak, inp)
                elif ev_type == "context.append_loop_event":
                    inner = ev.get("event")
                    if isinstance(inner, dict) and inner.get("type") == "step.end":
                        if not is_primary:
                            total_completed_steps += 1
                        usage = inner.get("usage")
                        if isinstance(usage, dict):
                            step_end_usages.append(usage)

            if not saw_usage_record and step_end_usages:
                for usage in step_end_usages:
                    inp, cache, out = self._extract_usage_counts(usage)
                    fallback_input += inp
                    fallback_cache += cache
                    fallback_output += out
                    fallback_peak = max(fallback_peak, inp)

        if primary_trajectory is not None:
            trajectory_path = self.logs_dir / "trajectory.json"
            try:
                trajectory_path.write_text(
                    format_trajectory_json(primary_trajectory.to_json_dict()),
                    encoding="utf-8",
                )
            except OSError as exc:
                self.logger.debug(
                    "Failed to write trajectory file %s: %s",
                    trajectory_path,
                    exc,
                )

            if primary_trajectory.final_metrics is not None:
                populate_context_from_final_metrics(
                    context, primary_trajectory.final_metrics
                )

        # If multiple wire files (subagents) or usage-only wire logs exist, ensure
        # run-level totals reflect all recorded usage.
        if (primary_trajectory is None or len(wire_files) > 1) and (
            fallback_input > 0 or fallback_output > 0
        ):
            context.n_input_tokens = fallback_input
            context.n_cache_tokens = fallback_cache
            context.n_output_tokens = fallback_output
            context.peak_context_tokens = max(
                context.peak_context_tokens or 0, fallback_peak
            )

        if total_completed_steps > 0:
            context.n_agent_steps = total_completed_steps

        context.metadata = {
            "kimi_code_version": self._version,
            "provider_type": self._resolve_provider_type(),
            "configured_thinking_effort": self._resolve_thinking_effort(),
            "observed_thinking_efforts": sorted(efforts_seen),
        }
