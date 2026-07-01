from __future__ import annotations

import json
from pathlib import Path

from gdp_pdf.schema import (
    AttemptRecord,
    AttemptStatus,
    GradeRecord,
    RubricGrade,
    RubricResult,
)

ATTEMPTS_FILE = "attempts.jsonl"
GRADES_FILE = "grades.jsonl"


def has_attempt(output_dir: Path, task_id: str, variant: str, attempt_index: int) -> bool:
    """Return whether a COMPLETED attempt already exists for resume semantics.

    Only completed attempts count as "done": errored/refused attempts should be
    retried on the next run. Keyed on the variant name (not the model) so two
    variants of the same model (e.g. default vs. max reasoning) are distinct.
    """
    for record in read_attempts(output_dir):
        if (
            record.task_id == task_id
            and record.variant == variant
            and record.attempt_index == attempt_index
            and record.status is AttemptStatus.COMPLETED
        ):
            return True
    return False


def append_attempt(output_dir: Path, record: AttemptRecord) -> None:
    """Persist an attempt immediately after generation."""
    _append(Path(output_dir) / ATTEMPTS_FILE, _attempt_to_dict(record))


def read_attempts(output_dir: Path) -> list[AttemptRecord]:
    """Read persisted attempts (all rows, including superseded retries)."""
    return [_attempt_from_dict(d) for d in _read(Path(output_dir) / ATTEMPTS_FILE)]


def latest_attempts(output_dir: Path) -> list[AttemptRecord]:
    """Deduped attempts: one per (task, variant, index), preferring completed.

    The store is append-only, so a retried attempt leaves an older errored row.
    Keep the completed row if any, else the last-written row.
    """
    best: dict[tuple[str, str, int], AttemptRecord] = {}
    for record in read_attempts(output_dir):
        key = (record.task_id, record.variant, record.attempt_index)
        current = best.get(key)
        if current is None or record.status is AttemptStatus.COMPLETED:
            best[key] = record
    return list(best.values())


def append_grade(output_dir: Path, record: GradeRecord) -> None:
    """Persist a grade immediately after checking an attempt."""
    _append(Path(output_dir) / GRADES_FILE, _grade_to_dict(record))


def read_grades(output_dir: Path) -> list[GradeRecord]:
    """Read persisted grades (all rows, including superseded retries)."""
    return [_grade_from_dict(d) for d in _read(Path(output_dir) / GRADES_FILE)]


def latest_grades(output_dir: Path) -> list[GradeRecord]:
    """Deduped grades: one per (task, variant, index), preferring successful ones."""
    best: dict[tuple[str, str, int], GradeRecord] = {}
    for record in read_grades(output_dir):
        key = (record.task_id, record.variant, record.attempt_index)
        current = best.get(key)
        if current is None or record.error is None:
            best[key] = record
    return list(best.values())


def _append(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, ensure_ascii=False) + "\n")


def _read(path: Path) -> list[dict]:
    path = Path(path)
    if not path.exists():
        return []
    out: list[dict] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            out.append(json.loads(line))
    return out


def _attempt_to_dict(record: AttemptRecord) -> dict:
    return {
        "task_id": record.task_id,
        "variant": record.variant,
        "model": record.model,
        "attempt_index": record.attempt_index,
        "status": record.status.value,
        "response_text": record.response_text,
        "usage": record.usage,
        "cost": record.cost,
        "error": record.error,
    }


def _attempt_from_dict(d: dict) -> AttemptRecord:
    return AttemptRecord(
        task_id=d["task_id"],
        variant=d["variant"],
        model=d["model"],
        attempt_index=d["attempt_index"],
        status=AttemptStatus(d["status"]),
        response_text=d.get("response_text", ""),
        usage=d.get("usage", {}),
        cost=d.get("cost", {}),
        error=d.get("error"),
    )


def _grade_to_dict(record: GradeRecord) -> dict:
    return {
        "task_id": record.task_id,
        "variant": record.variant,
        "model": record.model,
        "attempt_index": record.attempt_index,
        "judge_model": record.judge_model,
        "rubric_grades": [
            {"rubric_id": g.rubric_id, "result": g.result.value, "explanation": g.explanation}
            for g in record.rubric_grades
        ],
        "score": record.score,
        "error": record.error,
    }


def _grade_from_dict(d: dict) -> GradeRecord:
    return GradeRecord(
        task_id=d["task_id"],
        variant=d["variant"],
        model=d["model"],
        attempt_index=d["attempt_index"],
        judge_model=d["judge_model"],
        rubric_grades=[
            RubricGrade(
                rubric_id=g["rubric_id"],
                result=RubricResult(g["result"]),
                explanation=g.get("explanation"),
            )
            for g in d.get("rubric_grades", [])
        ],
        score=d.get("score", 0.0),
        error=d.get("error"),
    )
