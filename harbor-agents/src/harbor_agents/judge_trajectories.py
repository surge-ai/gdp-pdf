"""Export judge traces automatically, or via python -m harbor_agents.judge_trajectories JOB_DIR."""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import sys
from pathlib import Path
from typing import TYPE_CHECKING

from harbor.agents.installed.opencode import OpenCode
from harbor.utils.trajectory_utils import format_trajectory_json

if TYPE_CHECKING:
    from harbor.job import Job
    from harbor.models.job.result import JobResult
    from harbor.trial.hooks import TrialHookEvent

logger = logging.getLogger(__name__)
SUMMARY_OPTIONS = {
    "reasoningSummary": "auto",
    "thinking": {"type": "adaptive", "display": "summarized"},
    "thinkingConfig": {"includeThoughts": True},
}
SUMMARY_CONFIG = json.dumps({"agent": {"build": {"options": SUMMARY_OPTIONS}}})


class JudgeTrajectories:
    """Harbor job plugin: export collected judge logs when each trial ends."""

    _warned_custom_config = False

    async def on_job_start(self, job: Job) -> None:
        job.on_trial_started(self.on_trial_start)
        job.on_trial_ended(self.on_trial_end)

    async def on_trial_start(self, event: TrialHookEvent) -> None:
        # Harbor's Trial._emit does not isolate hook failures; never raise.
        try:
            env = event.config.verifier.env
            if not any(key in env for key in ("OPENCODE_CONFIG", "OPENCODE_CONFIG_DIR", "OPENCODE_CONFIG_CONTENT")):
                event.config.verifier = event.config.verifier.model_copy(update={
                    "env": {**env, "OPENCODE_CONFIG_CONTENT": SUMMARY_CONFIG},
                })
            elif not self._warned_custom_config:
                self._warned_custom_config = True
                logger.warning("Custom OpenCode configuration: configure judge summary visibility explicitly.")
        except Exception:
            logger.warning("Could not configure judge summary visibility", exc_info=True)

    async def on_job_end(self, job_result: JobResult) -> None:
        pass

    async def on_trial_end(self, event: TrialHookEvent) -> None:
        try:
            trial_dir = event.config.trials_dir / event.config.trial_name
            env = event.config.verifier.env
            model = env.get("REWARDKIT_MODEL")
            summary = SUMMARY_OPTIONS if env.get("OPENCODE_CONFIG_CONTENT") == SUMMARY_CONFIG else None
            traces = sorted((trial_dir / "verifier/opencode").glob("judge-*/events.jsonl"))
        except Exception:
            logger.warning("Could not locate judge traces for a trial", exc_info=True)
            return
        for events in traces:
            try:
                await asyncio.to_thread(export_trace, events.parent, model, summary_options=summary)
            except Exception:
                logger.warning("Could not export judge trajectory: %s", events.parent, exc_info=True)


class _JudgeTrace(OpenCode):
    # Reuse Harbor's OpenCode parser and ATIF converter, including tool results
    # and token metrics. These private hooks are covered by contract tests.
    _OUTPUT_FILENAME = "events.jsonl"


def export_trace(
    trace_dir: Path, model: str | None = None, *, summary_options: dict | None = None,
) -> Path:
    request = trace_dir / "request.json"
    metadata = json.loads(request.read_text()) if request.exists() else {}
    converter = _JudgeTrace(logs_dir=trace_dir, model_name=model or metadata.get("model"))
    converter._instruction = metadata.get("prompt")
    events = converter._parse_stdout()
    # Harbor only emits finished turns. Close a trailing interrupted turn
    # for conversion, then label it incomplete; no finish metrics are invented.
    incomplete = next(
        (event["type"] == "step_start" for event in reversed(events)
         if event.get("type") in ("step_start", "step_finish")),
        False,
    )
    if incomplete:
        events.append({"type": "step_finish", "part": {}})
    trajectory = converter._convert_events_to_trajectory(events)
    if trajectory is None:
        raise ValueError(f"No judge turns found in {trace_dir / 'events.jsonl'}")
    trajectory.extra = {"role": "judge"}
    if summary_options is not None:
        trajectory.extra["reasoning_config"] = summary_options
    finishes = []
    active = False
    for event in events:
        if event.get("type") == "step_start":
            active = True
        elif event.get("type") == "step_finish" and active:
            finishes.append(event.get("part", {}))
            active = False
    for step, finish in zip((step for step in trajectory.steps if step.source == "agent"), finishes, strict=True):
        step.extra = {"finish_reason": finish.get("reason")}
        if step.metrics is not None:
            step.metrics.extra = {
                **(step.metrics.extra or {}),
                "reasoning_tokens": finish.get("tokens", {}).get("reasoning"),
            }
    errors = [event["error"] for event in events if event.get("type") == "error" and "error" in event]
    if errors:
        trajectory.extra["errors"] = errors
    if incomplete:
        trajectory.steps[-1].extra = {**(trajectory.steps[-1].extra or {}), "incomplete": True}
    output = trace_dir / "trajectory.json"
    output.write_text(format_trajectory_json(trajectory.to_json_dict()), encoding="utf-8")
    return output


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path, help="Saved job, trial, or judge trace directory")
    parser.add_argument("--model", help="Judge model, if known (older traces omit it)")
    args = parser.parse_args()
    traces = sorted(path.parent for path in args.path.rglob("events.jsonl")
                    if path.parent.name.startswith("judge-"))
    if not traces:
        parser.error(f"No judge-*/events.jsonl files found under {args.path}")
    failed = False
    for trace in traces:
        try:
            print(export_trace(trace, args.model))
        except Exception as exc:
            print(f"{trace}: {exc}", file=sys.stderr)
            failed = True
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
