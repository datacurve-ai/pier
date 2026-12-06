import json

import pytest
from typer.testing import CliRunner

from pier.cli.main import app
from pier.models.trial.config import AgentConfig
from pier.utils.env import get_required_host_vars, resolve_env_vars


def test_sensitive_env_serializes_to_host_references(monkeypatch):
    monkeypatch.delenv("PIER_TEST_API_KEY", raising=False)
    values = {
        "PIER_TEST_API_KEY": "dummy-inline-secret",
        "DBPASSWORD": "dummy-compact-secret",
        "MONKEY_COUNT": "4",
        "AUTHOR_NAME": "A. Contributor",
        "KEYCLOAK_URL": "https://example.invalid",
        "MODEL_KEYWORDS": "cache",
        "ACCESS_TOKEN": "${SAVED_TOKEN}",
    }
    stored = json.loads(AgentConfig(env=values).model_dump_json())["env"]

    assert stored == {
        **values,
        "PIER_TEST_API_KEY": "${PIER_TEST_API_KEY}",
        "DBPASSWORD": "${DBPASSWORD}",
    }
    with pytest.raises(ValueError, match="PIER_TEST_API_KEY"):
        resolve_env_vars(stored)

    monkeypatch.setenv("PIER_TEST_API_KEY", "dummy-host-secret")
    monkeypatch.setenv("DBPASSWORD", "dummy-host-password")
    monkeypatch.setenv("SAVED_TOKEN", "dummy-saved-secret")
    assert resolve_env_vars(stored) == {
        **values,
        "PIER_TEST_API_KEY": "dummy-host-secret",
        "DBPASSWORD": "dummy-host-password",
        "ACCESS_TOKEN": "dummy-saved-secret",
    }


@pytest.mark.parametrize("masked", ["****", "fake****xyz"])
def test_legacy_redaction_uses_fresh_host_value(monkeypatch, masked):
    key = "PIER_TEST_TOKEN"
    monkeypatch.setenv(key, masked)

    with pytest.raises(ValueError, match="was redacted"):
        resolve_env_vars({key: masked})

    monkeypatch.setenv(key, "fresh-test-value")
    assert resolve_env_vars({key: masked}) == {key: "fresh-test-value"}
    assert get_required_host_vars({key: masked}) == [(key, None)]


def test_legacy_false_positive_can_be_restored(monkeypatch):
    monkeypatch.setenv("AUTHOR_NAME", "A. Contributor")
    assert resolve_env_vars({"AUTHOR_NAME": "****"}) == {
        "AUTHOR_NAME": "A. Contributor"
    }
    assert resolve_env_vars({"LOG_LEVEL": "****"}) == {"LOG_LEVEL": "****"}


@pytest.mark.parametrize("scope", ["agent", "environment", "verifier"])
def test_resume_requires_redacted_env_before_cleanup(tmp_path, monkeypatch, scope):
    monkeypatch.delenv("PIER_TEST_TOKEN", raising=False)
    masked = "fake****xyz"
    stored_env = {"env": {"PIER_TEST_TOKEN": masked}}
    config = {"agents": [stored_env]} if scope == "agent" else {scope: stored_env}
    (tmp_path / "config.json").write_text(json.dumps(config), encoding="utf-8")
    trial_dir = tmp_path / "trial"
    trial_dir.mkdir()
    (trial_dir / "result.json").write_text("{}", encoding="utf-8")

    result = CliRunner().invoke(app, ["job", "resume", "--job-path", str(tmp_path)])

    assert result.exit_code == 1
    assert "PIER_TEST_TOKEN" in result.output
    assert "was redacted" in result.output
    assert masked not in result.output
    assert (trial_dir / "result.json").exists()
