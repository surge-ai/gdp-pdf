from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import litellm

from gdp_pdf import transcript
from gdp_pdf.config import GradingConfig
from gdp_pdf.schema import (
    AttemptRecord,
    AttemptStatus,
    BenchmarkScore,
    GradeRecord,
    RubricGrade,
    RubricResult,
    Task,
)

# A JSON schema gives LiteLLM enough to *enforce* structured output across
# providers: OpenAI/Gemini use native structured outputs, and Anthropic is
# driven via forced tool use. Without a schema, `json_object` is only best-effort
# on Anthropic, hence the tolerant fallback parser below. The shape mirrors the
# Surge `whole_rubric` schema: a `scores` array of {criterion_id, rationale,
# score} with score constrained to the strings "0"/"1".
_SCORES_SCHEMA = {
    "type": "json_schema",
    "json_schema": {
        "name": "whole_rubric_scores",
        "strict": True,
        "schema": {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "scores": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "additionalProperties": False,
                        "properties": {
                            "criterion_id": {"type": "string"},
                            "rationale": {"type": "string"},
                            "score": {"type": "string", "enum": ["0", "1"]},
                        },
                        "required": ["criterion_id", "rationale", "score"],
                    },
                }
            },
            "required": ["scores"],
        },
    },
}


def grade_attempt(
    task: Task,
    attempt: AttemptRecord,
    grading: GradingConfig,
    output_dir: Path,
) -> GradeRecord:
    """Grade a response against all rubric items and set its score."""
    record = GradeRecord(
        task_id=task.id,
        variant=attempt.variant,
        model=attempt.model,
        attempt_index=attempt.attempt_index,
        judge_model=grading.judge_model,
    )

    def _log(judge_transcript: dict[str, Any]) -> None:
        transcript.write(
            output_dir,
            "grades",
            f"{task.id}.{attempt.variant}#{attempt.attempt_index}",
            {
                "judge_model": grading.judge_model,
                "task_id": task.id,
                "variant": attempt.variant,
                "attempt_index": attempt.attempt_index,
                "graded_response_text": attempt.response_text,
                "score": record.score,
                "error": record.error,
                "rubric_grades": [
                    {"rubric_id": g.rubric_id, "result": g.result.value, "explanation": g.explanation}
                    for g in record.rubric_grades
                ],
                **judge_transcript,
            },
        )

    if attempt.status is not AttemptStatus.COMPLETED:
        record.error = f"attempt not gradable (status={attempt.status.value})"
        record.rubric_grades = [
            RubricGrade(r.id, RubricResult.ERROR, "attempt not completed") for r in task.rubrics
        ]
        _log({"skipped": "attempt not completed"})
        return record

    try:
        verdicts, judge_transcript = _judge(task, attempt.response_text, grading.judge_model)
    except Exception as exc:  # noqa: BLE001 - persist failure, keep grading others
        record.error = f"{type(exc).__name__}: {exc}"
        record.rubric_grades = [
            RubricGrade(r.id, RubricResult.ERROR, "judge call failed") for r in task.rubrics
        ]
        _log({"judge_error": record.error})
        return record

    grades: list[RubricGrade] = []
    for rubric in task.rubrics:
        verdict = verdicts.get(rubric.id)
        if verdict is None:
            grades.append(RubricGrade(rubric.id, RubricResult.ERROR, "no verdict returned"))
            continue
        result = RubricResult.PASS if _score_passes(verdict.get("score")) else RubricResult.FAIL
        grades.append(RubricGrade(rubric.id, result, verdict.get("rationale")))

    record.rubric_grades = grades
    record.score = _fraction_passed(grades)
    _log(judge_transcript)
    return record


def _judge(
    task: Task, response_text: str, judge_model: str
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    # Criteria are passed as a JSON array of {id, text}; the judge echoes each
    # `criterion_id` back so scores map unambiguously to rubric items. This is the
    # verbatim Surge `whole_rubric` prompt (also used by the pdf-benchmark Harbor
    # judge). Values are interpolated via f-strings, so braces in the prompt or
    # response are treated literally (unlike str.format).
    criteria_json = json.dumps([{"id": r.id, "text": r.criterion} for r in task.rubrics])
    user = (
        "Read the following prompt and response pair and evaluate it against all criteria:\n\n"
        f"Prompt: {task.prompt}\n"
        f"Response: {response_text}\n"
        f"All Criteria: {criteria_json}\n\n"
        "Score each criterion individually and return a JSON object with a 'scores' array "
        "containing objects with 'criterion_id' (the id from the criterion), 'rationale', and "
        "'score' keys.\n\n"
        '**Important:** For each criterion, the score must be between 0 and 1 inclusive. Use only '
        '"0" (does not satisfy the criterion) or "1" (perfectly satisfies the criterion). Do not '
        "use any other values or decimals."
    )
    # Prefer schema-enforced structured output; fall back to plain json_object if
    # the provider/proxy rejects the schema. The tolerant parser handles any
    # residual fencing/prose.
    messages = [{"role": "user", "content": user}]
    try:
        response = litellm.completion(
            model=judge_model,
            messages=messages,
            response_format=_SCORES_SCHEMA,
            num_retries=4,
        )
        response_format = "json_schema"
    except Exception:  # noqa: BLE001 - proxy may not accept json_schema; degrade gracefully
        response = litellm.completion(
            model=judge_model,
            messages=messages,
            response_format={"type": "json_object"},
            num_retries=4,
        )
        response_format = "json_object"
    raw_text = response.choices[0].message.content or ""
    # Build the transcript before parsing so the raw judge text is always captured,
    # even when the payload is malformed (parse failures degrade to empty verdicts
    # rather than raising, so the offending output stays inspectable).
    judge_transcript: dict[str, Any] = {
        "judge_request": {
            "model": judge_model,
            "response_format": response_format,
            "messages": messages,
        },
        "judge_raw_text": raw_text,
        "judge_raw_response": transcript.dump_response(response),
    }
    try:
        verdicts = _parse_scores(raw_text)
    except (json.JSONDecodeError, ValueError, TypeError) as exc:
        judge_transcript["judge_parse_error"] = f"{type(exc).__name__}: {exc}"
        verdicts = {}
    return verdicts, judge_transcript


def _parse_scores(raw_text: str) -> dict[str, dict[str, Any]]:
    """Map criterion_id -> score entry, tolerating the shape variants models emit.

    Accepts the canonical `{"scores": [{criterion_id, score, rationale}, ...]}`
    plus a bare top-level array and a dict keyed by criterion_id (with either a
    nested object or a scalar score), so a stray shape from one provider doesn't
    crash the whole grade.
    """
    payload = _extract_json_object(raw_text)
    scores = payload.get("scores", payload) if isinstance(payload, dict) else payload
    verdicts: dict[str, dict[str, Any]] = {}
    for entry in _normalize_score_entries(scores):
        cid = entry.get("criterion_id")
        if cid is not None:
            verdicts[str(cid)] = entry
    return verdicts


def _normalize_score_entries(scores: Any) -> list[dict[str, Any]]:
    if isinstance(scores, list):
        return [e for e in scores if isinstance(e, dict)]
    if isinstance(scores, dict):
        entries: list[dict[str, Any]] = []
        for cid, value in scores.items():
            if isinstance(value, dict):
                entries.append({"criterion_id": cid, **value})
            else:
                entries.append({"criterion_id": cid, "score": value})
        return entries
    return []


def _score_passes(raw_score: Any) -> bool:
    """A criterion passes when its score reads as 1 (strict "0"/"1", tolerant of
    numeric/`"1.0"` variants)."""
    try:
        return float(str(raw_score).strip()) >= 0.5
    except (TypeError, ValueError):
        return False


def _extract_json_object(content: str) -> dict[str, Any]:
    """Parse a JSON object from judge output, tolerating fences/surrounding prose."""
    text = content.strip()
    if not text:
        return {}
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    # Strip ```json ... ``` fences if present.
    fenced = re.search(r"```(?:json)?\s*(.*?)\s*```", text, re.DOTALL)
    if fenced:
        try:
            return json.loads(fenced.group(1))
        except json.JSONDecodeError:
            pass
    # Fall back to the outermost { ... } span.
    start, end = text.find("{"), text.rfind("}")
    if 0 <= start < end:
        return json.loads(text[start : end + 1])
    raise json.JSONDecodeError("no JSON object found in judge output", text, 0)


def _fraction_passed(grades: list[RubricGrade]) -> float:
    if not grades:
        return 0.0
    passed = sum(1 for g in grades if g.result is RubricResult.PASS)
    return passed / len(grades)


def benchmark_score(grades: list[GradeRecord]) -> BenchmarkScore:
    """Aggregate both leaderboard metrics across tasks for a model/variant.

    Multiple attempts of the same task are averaged before aggregating, so the
    metrics are per-task. Reports the primary all-rubrics-pass rate and the
    secondary mean criteria pass rate.
    """
    by_task: dict[str, list[GradeRecord]] = {}
    for grade in grades:
        by_task.setdefault(grade.task_id, []).append(grade)

    if not by_task:
        return BenchmarkScore(0.0, 0.0, 0)

    all_pass_values: list[float] = []
    mean_values: list[float] = []
    for task_grades in by_task.values():
        all_pass_values.append(
            sum(1.0 if _all_passed(g) else 0.0 for g in task_grades) / len(task_grades)
        )
        mean_values.append(sum(g.score for g in task_grades) / len(task_grades))

    n = len(by_task)
    return BenchmarkScore(
        all_pass_rate=sum(all_pass_values) / n,
        mean_criteria_pass_rate=sum(mean_values) / n,
        num_tasks=n,
    )


def _all_passed(grade: GradeRecord) -> bool:
    return bool(grade.rubric_grades) and all(
        g.result is RubricResult.PASS for g in grade.rubric_grades
    )
