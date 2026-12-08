"""Contracts for the pinned Harbor OpenCode converter; no judge calls."""

import asyncio
import json
import sys
from types import SimpleNamespace

import pytest
from harbor.cli.job_plugins import attach_job_plugin, finalize_job_plugins
from harbor.models.trajectories import Trajectory
from harbor.models.trial.config import TrialConfig

from harbor_agents.judge_trajectories import export_trace, main


def _trace(root, name="judge-fixture", *, incomplete=False):
    directory = root / name
    directory.mkdir(parents=True)
    (directory / "request.json").write_text(json.dumps({"prompt": "Check the workbook."}))
    events = [
        {"type": "step_start", "sessionID": "ses_fixture", "timestamp": 1700000000000},
        {"type": "reasoning", "part": {"type": "reasoning", "text": "Check the totals."}},
        {"type": "tool_use", "part": {
            "type": "tool", "tool": "bash", "callID": "call_1",
            "state": {"input": {"command": "inspect workbook.xlsx"}, "output": "Total: 42"},
        }},
    ]
    if incomplete:
        events.append({"type": "error", "error": {"name": "APIError", "data": {"message": "timeout"}}})
    else:
        events.extend([
            {"type": "text", "part": {"type": "text", "text": '{"score": 1}'}},
            {"type": "step_finish", "part": {
                "cost": 0.01, "tokens": {"input": 20, "output": 10, "reasoning": 5},
            }},
        ])
    (directory / "events.jsonl").write_text(
        "CLI preamble\n" + "\n".join(json.dumps(event) for event in events) + "\n{truncated",
    )
    return directory


@pytest.mark.parametrize("incomplete", [False, True])
def test_export_reuses_harbor_reasoning_and_tool_conversion(tmp_path, incomplete):
    trace = _trace(tmp_path, incomplete=incomplete)
    with (trace / "events.jsonl").open("r+") as log:
        saved = log.read()
        log.seek(0)
        log.write(json.dumps({"type": "step_finish", "part": {}}) + "\n" + saved)
    original = (trace / "events.jsonl").read_bytes()
    output = export_trace(trace, model="provider/judge-model")
    saved = output.read_text()
    document = Trajectory.model_validate_json(saved)
    assert document.session_id == "ses_fixture"
    assert document.agent.model_name == "provider/judge-model"
    assert document.steps[0].message == "Check the workbook."
    [step] = [step for step in document.steps if step.source == "agent"]
    assert step.reasoning_content == "Check the totals."
    assert step.tool_calls[0].function_name == "bash"
    assert step.tool_calls[0].arguments == {"command": "inspect workbook.xlsx"}
    assert step.observation.results[0].source_call_id == "call_1"
    assert step.observation.results[0].content == "Total: 42"
    assert document.extra["role"] == "judge"
    if incomplete:
        assert step.extra["incomplete"] is True
        assert step.metrics is None
        assert document.extra["errors"][0]["name"] == "APIError"
    else:
        assert step.message == '{"score": 1}'
        assert step.metrics.extra["reasoning_tokens"] == 5
        assert document.final_metrics.total_prompt_tokens == 20
        assert document.final_metrics.total_cost_usd == 0.01
    assert (trace / "events.jsonl").read_bytes() == original
    # Re-exporting yields the same shareable artifact.
    assert export_trace(trace, model="provider/judge-model").read_text() == saved


def test_cli_exports_other_traces_when_one_fails(tmp_path, monkeypatch, capsys):
    broken = _trace(tmp_path, "judge-broken")
    (broken / "events.jsonl").write_text("")
    good = _trace(tmp_path, "judge-good")
    ignored = _trace(tmp_path, "agent")
    monkeypatch.setattr(sys, "argv", ["export", str(tmp_path)])
    assert main() == 1
    assert (good / "trajectory.json").exists()
    assert not (ignored / "trajectory.json").exists()
    assert "No judge turns found" in capsys.readouterr().err


def test_cli_accepts_one_trace_directory(tmp_path, monkeypatch):
    trace = _trace(tmp_path)
    monkeypatch.setattr(sys, "argv", ["export", str(trace)])
    assert main() == 0
    document = json.loads((trace / "trajectory.json").read_text())
    assert "model_name" not in document["agent"]


@pytest.mark.parametrize("incomplete", [False, True])
@pytest.mark.parametrize("model", [None, "provider/judge-model"])
def test_job_plugin_exports_only_the_ended_trials_traces(tmp_path, incomplete, model):
    config = TrialConfig(
        task={"path": tmp_path}, trials_dir=tmp_path, trial_name="trial-one",
        verifier={"env": {"REWARDKIT_MODEL": model} if model else {}},
    )
    root = tmp_path / config.trial_name / "verifier/opencode"
    traces = [_trace(root, f"judge-{i}", incomplete=incomplete) for i in range(2)]
    ignored = [
        _trace(root, "agent"),
        _trace(tmp_path / "trial-two/verifier/opencode"),
    ]
    hooks = []
    starts = []

    async def run():
        # Use Harbor's real plugin loader to pin the lifecycle contract.
        plugin = await attach_job_plugin(
            SimpleNamespace(on_trial_started=starts.append, on_trial_ended=hooks.append),
            "harbor_agents.judge_trajectories:JudgeTrajectories",
        )
        assert len(hooks) == len(starts) == 1
        original = config.verifier
        await starts[0](SimpleNamespace(config=config))
        assert config.verifier is not original
        assert "OPENCODE_CONFIG_CONTENT" not in original.env
        assert not any(trace.joinpath("trajectory.json").exists() for trace in traces)
        await hooks[0](SimpleNamespace(config=config))
        await finalize_job_plugins([plugin], SimpleNamespace())

    asyncio.run(run())
    for trace in traces:
        document = Trajectory.model_validate_json((trace / "trajectory.json").read_text())
        assert document.agent.model_name == model
        step = document.steps[1]
        assert step.reasoning_content == "Check the totals."
        assert bool(step.extra and step.extra.get("incomplete")) == incomplete
    assert not any(trace.joinpath("trajectory.json").exists() for trace in ignored)


def test_job_plugin_continues_after_export_failure_and_missing_logs(tmp_path, caplog):
    config = TrialConfig(task={"path": tmp_path}, trials_dir=tmp_path, trial_name="trial")
    root = tmp_path / config.trial_name / "verifier/opencode"
    broken = _trace(root, "judge-broken")
    (broken / "events.jsonl").write_text("")
    good = _trace(root, "judge-good")
    hooks = []
    starts = []

    async def run():
        await attach_job_plugin(
            SimpleNamespace(on_trial_started=starts.append, on_trial_ended=hooks.append),
            "harbor_agents.judge_trajectories:JudgeTrajectories",
        )
        await hooks[0](SimpleNamespace(config=config))
        config.trial_name = "missing-logs"
        await hooks[0](SimpleNamespace(config=config))

    asyncio.run(run())
    assert (good / "trajectory.json").exists()
    assert "Could not export judge trajectory" in caplog.text


@pytest.mark.parametrize("key", ["OPENCODE_CONFIG", "OPENCODE_CONFIG_DIR", "OPENCODE_CONFIG_CONTENT"])
def test_summary_defaults_preserve_custom_opencode_configuration(tmp_path, key, caplog):
    from harbor_agents.judge_trajectories import JudgeTrajectories

    config = TrialConfig(task={"path": tmp_path}, verifier={"env": {key: "custom"}})
    original = config.verifier
    plugin = JudgeTrajectories()
    for _ in range(2):
        asyncio.run(plugin.on_trial_start(SimpleNamespace(config=config)))
    assert config.verifier is original
    assert config.verifier.env == {key: "custom"}
    # Logged once per job, not once per trial.
    assert caplog.text.count("configure judge summary visibility explicitly") == 1


def test_job_plugin_hooks_never_raise(caplog):
    # Harbor's Trial._emit does not catch hook exceptions, so the plugin must.
    from harbor_agents.judge_trajectories import JudgeTrajectories

    plugin = JudgeTrajectories()
    asyncio.run(plugin.on_trial_start(SimpleNamespace(config=None)))
    asyncio.run(plugin.on_trial_end(SimpleNamespace(config=None)))
    assert "Could not configure judge summary visibility" in caplog.text
    assert "Could not locate judge traces" in caplog.text


@pytest.mark.parametrize("tokens", [None, 0])
def test_judge_usage_preserves_unknown_and_zero(tmp_path, tokens):
    trace = _trace(tmp_path)
    path = trace / "events.jsonl"
    events = [json.loads(line) for line in path.read_text().splitlines()[1:-1]]
    finish = events[-1]["part"]
    finish["reason"] = "stop"
    finish["tokens"].pop("reasoning")
    if tokens is not None:
        finish["tokens"]["reasoning"] = tokens
    path.write_text("\n".join(map(json.dumps, events)))
    document = json.loads(export_trace(trace).read_text())
    step = document["steps"][-1]
    assert step["metrics"]["extra"]["reasoning_tokens"] == tokens
    assert step["extra"]["finish_reason"] == "stop"
