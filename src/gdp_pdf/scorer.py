"""Whole-rubric model-graded scorer.

A judge model reads the (prompt, response) pair once and scores every rubric
criterion 0/1 in a single call. Each sample yields two values that map directly
to the leaderboard numbers:

- `all_pass`: 1.0 iff every criterion is satisfied (the headline metric),
- `mean_criteria`: the fraction of criteria satisfied.

The prompt is the verbatim Surge `whole_rubric` prompt. Structured output is
requested as JSON and parsed tolerantly, so a stray shape from one provider
does not crash the grade.
"""

from __future__ import annotations

import json
import re
from typing import Any

from inspect_ai.model import get_model
from inspect_ai.scorer import Score, Scorer, Target, mean, scorer
from inspect_ai.solver import TaskState


@scorer(metrics={"all_pass": [mean()], "mean_criteria": [mean()]})
def rubric_scorer(judge_model: str) -> Scorer:
    grader = get_model(judge_model)

    async def score(state: TaskState, target: Target) -> Score:
        rubrics: list[dict[str, str]] = state.metadata.get("rubrics", [])
        prompt: str = state.metadata.get("prompt", state.input_text)
        answer = state.output.completion

        result = await grader.generate(_judge_prompt(prompt, answer, rubrics))
        verdicts = _parse_scores(result.completion)

        grades: list[dict[str, Any]] = []
        passed = 0
        for rubric in rubrics:
            verdict = verdicts.get(rubric["id"])
            ok = verdict is not None and _score_passes(verdict.get("score"))
            passed += 1 if ok else 0
            grades.append(
                {
                    "rubric_id": rubric["id"],
                    "result": "pass" if ok else "fail",
                    "rationale": (verdict or {}).get("rationale"),
                }
            )

        n = len(rubrics)
        return Score(
            value={
                "all_pass": 1.0 if n and passed == n else 0.0,
                "mean_criteria": passed / n if n else 0.0,
            },
            answer=answer,
            explanation=result.completion,
            metadata={"rubric_grades": grades},
        )

    return score


def _judge_prompt(prompt: str, response_text: str, rubrics: list[dict[str, str]]) -> str:
    # Criteria are passed as a JSON array of {id, text}; the judge echoes each
    # `criterion_id` back so scores map unambiguously to rubric items. Values are
    # interpolated via f-strings, so braces in the content stay literal.
    criteria_json = json.dumps([{"id": r["id"], "text": r["criterion"]} for r in rubrics])
    return (
        "Read the following prompt and response pair and evaluate it against all criteria:\n\n"
        f"Prompt: {prompt}\n"
        f"Response: {response_text}\n"
        f"All Criteria: {criteria_json}\n\n"
        "Score each criterion individually and return a JSON object with a 'scores' array "
        "containing objects with 'criterion_id' (the id from the criterion), 'rationale', and "
        "'score' keys.\n\n"
        '**Important:** For each criterion, the score must be between 0 and 1 inclusive. Use only '
        '"0" (does not satisfy the criterion) or "1" (perfectly satisfies the criterion). Do not '
        "use any other values or decimals."
    )


def _parse_scores(raw_text: str) -> dict[str, dict[str, Any]]:
    """Map criterion_id -> score entry, tolerating the shape variants models emit.

    Accepts the canonical `{"scores": [{criterion_id, score, rationale}, ...]}`
    plus a bare top-level array and a dict keyed by criterion_id, so a stray
    shape from one provider doesn't crash the whole grade.
    """
    try:
        payload = _extract_json_object(raw_text)
    except (json.JSONDecodeError, ValueError, TypeError):
        return {}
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
    """A criterion passes when its score reads as 1 (tolerant of numeric/`"1.0"`)."""
    try:
        return float(str(raw_score).strip()) >= 0.5
    except (TypeError, ValueError):
        return False


def _extract_json_object(content: str) -> Any:
    """Parse JSON from judge output, tolerating fences/surrounding prose."""
    text = content.strip()
    if not text:
        return {}
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    fenced = re.search(r"```(?:json)?\s*(.*?)\s*```", text, re.DOTALL)
    if fenced:
        try:
            return json.loads(fenced.group(1))
        except json.JSONDecodeError:
            pass
    start, end = text.find("{"), text.rfind("}")
    if 0 <= start < end:
        return json.loads(text[start : end + 1])
    raise json.JSONDecodeError("no JSON object found in judge output", text, 0)
