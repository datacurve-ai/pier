import os
from collections import defaultdict
from unittest.mock import AsyncMock, Mock

from typer.testing import CliRunner

from pier.cli import jobs
from pier.cli.main import app
from pier.environments.factory import EnvironmentFactory
from pier.job import Job
from pier.models.job.config import JobConfig


def test_resume_cleanup_preserves_critiques_metadata_dir(tmp_path):
    config = JobConfig(job_name="job", jobs_dir=tmp_path)
    job_dir = tmp_path / "job"
    job_dir.mkdir()
    (job_dir / "config.json").write_text(config.model_dump_json(), encoding="utf-8")

    critiques_dir = job_dir / ".critiques" / "olympus-qa-v3"
    critiques_dir.mkdir(parents=True)
    (critiques_dir / "result.json").write_text("{}", encoding="utf-8")

    incomplete_trial_dir = job_dir / "task__abc123"
    incomplete_trial_dir.mkdir()
    (incomplete_trial_dir / "config.json").write_text("{}", encoding="utf-8")

    job = Job(config, _task_configs=[], _metrics=defaultdict(list))
    job._close_logger_handlers()

    assert (job_dir / ".critiques").is_dir()
    assert critiques_dir.is_dir()
    assert not incomplete_trial_dir.exists()


def test_resume_loads_env_file_before_creating_job(tmp_path, monkeypatch):
    config = JobConfig(job_name="job", jobs_dir=tmp_path)
    job_dir = tmp_path / "job"
    job_dir.mkdir()
    (job_dir / "config.json").write_text(config.model_dump_json(), encoding="utf-8")
    env_file = tmp_path / "resume.env"
    env_file.write_text("PIER_TEST_RESUME_VALUE=from-file\n", encoding="utf-8")
    monkeypatch.setenv("PIER_TEST_RESUME_VALUE", "from-shell")

    async def create_job(_config):
        assert os.environ["PIER_TEST_RESUME_VALUE"] == "from-file"
        return Mock(run=AsyncMock())

    monkeypatch.setattr(Job, "create", create_job)
    monkeypatch.setattr(EnvironmentFactory, "run_preflight", Mock())
    monkeypatch.setattr(jobs, "print_job_results_tables", Mock())

    result = CliRunner().invoke(
        app, ["job", "resume", "--job-path", str(job_dir), "--env-file", str(env_file)]
    )

    assert result.exit_code == 0, result.exception


def test_resume_reports_missing_env_file(tmp_path):
    (tmp_path / "config.json").write_text("{}", encoding="utf-8")
    result = CliRunner().invoke(
        app,
        [
            "job",
            "resume",
            "--job-path",
            str(tmp_path),
            "--env-file",
            str(tmp_path / "missing.env"),
        ],
    )

    assert result.exit_code == 1
    assert "Env file not found" in result.output
