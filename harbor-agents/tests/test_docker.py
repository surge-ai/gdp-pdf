"""Tests for the Docker build-context staging helpers."""

import shutil
import subprocess
import zipfile
from pathlib import Path

import pytest

from harbor_agents import docker
from harbor_agents.docker import (
    dockerfile_snippet,
    openhands_runner_path,
    package_root_path,
    stage_openhands_runner,
)


def test_runner_path_points_at_shipped_script():
    path = openhands_runner_path()
    assert path.is_file()
    assert path.name == "runner.py"


def test_package_root_carries_project_and_lockfile():
    root = package_root_path()
    assert "openhands-sdk==" in (root / "pyproject.toml").read_text()
    assert (root / "uv.lock").is_file()


def test_package_root_prefers_project_files_bundled_in_the_wheel(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    (tmp_path / "pyproject.toml").write_text("[project]\n")
    (tmp_path / "uv.lock").write_text("version = 1\n")
    monkeypatch.setattr(docker, "_BUNDLED_PROJECT_DIR", tmp_path)

    assert package_root_path() == tmp_path


def test_wheel_bundles_the_runner_project(tmp_path: Path):
    if shutil.which("uv") is None:
        pytest.skip("uv is not installed")
    project = Path(__file__).resolve().parents[1]
    subprocess.run(
        ["uv", "build", "--wheel", "--out-dir", str(tmp_path), str(project)],
        check=True,
        capture_output=True,
    )

    with zipfile.ZipFile(next(tmp_path.glob("harbor_agents-*.whl"))) as wheel:
        names = set(wheel.namelist())
        metadata = next(
            wheel.read(n).decode() for n in names if n.endswith(".dist-info/METADATA")
        )
    assert "agent_harness/runner.py" in names
    assert "harbor_agents/runner_project/pyproject.toml" in names
    assert "harbor_agents/runner_project/uv.lock" in names
    requires = [l for l in metadata.splitlines() if l.startswith("Requires-Dist:")]
    assert not [r for r in requires if "agent-harness" in r or "openhands" in r]
    assert "Requires-Dist: harbor>=0.22.0" in requires


def test_dockerfile_snippet_syncs_runner_venv():
    snippet = dockerfile_snippet()
    assert "COPY openhands-runner/ /app/openhands-runner/" in snippet
    assert "uv sync --no-config --frozen" in snippet
    assert "pip install --no-cache-dir uv==" in snippet
    assert "--project /app/openhands-runner" in snippet


def test_stage_requires_a_dockerfile(tmp_path: Path):
    with pytest.raises(FileNotFoundError):
        stage_openhands_runner(tmp_path)


def test_stage_copies_package_and_extends_dockerfile(tmp_path: Path):
    (tmp_path / "Dockerfile").write_text("FROM python:3.13-slim\n")

    stage_openhands_runner(tmp_path)

    runner_dir = tmp_path / "openhands-runner"
    root = package_root_path()
    assert (
        runner_dir / "pyproject.toml"
    ).read_text() == (root / "pyproject.toml").read_text()
    assert (runner_dir / "uv.lock").read_text() == (root / "uv.lock").read_text()
    staged_runner = runner_dir / "src" / "agent_harness" / "runner.py"
    assert staged_runner.read_text() == openhands_runner_path().read_text()
    staged_context = staged_runner.with_name("environment_context.md")
    assert staged_context.read_text() == openhands_runner_path().with_name("environment_context.md").read_text()
    assert not list(runner_dir.rglob("__pycache__"))

    dockerfile = (tmp_path / "Dockerfile").read_text()
    assert dockerfile.startswith("FROM python:3.13-slim")
    assert dockerfile_snippet() in dockerfile


def test_stage_is_idempotent(tmp_path: Path):
    (tmp_path / "Dockerfile").write_text("FROM python:3.13-slim\n")

    stage_openhands_runner(tmp_path)
    once = (tmp_path / "Dockerfile").read_text()
    stage_openhands_runner(tmp_path)
    twice = (tmp_path / "Dockerfile").read_text()

    assert once == twice
    assert twice.count("COPY openhands-runner/") == 1
