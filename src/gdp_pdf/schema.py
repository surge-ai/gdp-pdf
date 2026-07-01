from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Any


class AttemptStatus(StrEnum):
    COMPLETED = "completed"
    ERRORED = "errored"


class RubricResult(StrEnum):
    PASS = "pass"
    FAIL = "fail"
    ERROR = "error"


@dataclass(frozen=True)
class RubricItem:
    id: str
    criterion: str


@dataclass(frozen=True)
class Task:
    id: str
    prompt: str
    attachments: list[Path] = field(default_factory=list)
    rubrics: list[RubricItem] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class AttemptRecord:
    task_id: str
    variant: str
    model: str
    attempt_index: int
    status: AttemptStatus
    response_text: str = ""
    usage: dict[str, Any] = field(default_factory=dict)
    cost: dict[str, Any] = field(default_factory=dict)
    error: str | None = None


@dataclass
class RubricGrade:
    rubric_id: str
    result: RubricResult
    explanation: str | None = None


@dataclass
class GradeRecord:
    task_id: str
    variant: str
    model: str
    attempt_index: int
    judge_model: str
    rubric_grades: list[RubricGrade] = field(default_factory=list)
    score: float = 0.0
    error: str | None = None


@dataclass
class BenchmarkScore:
    all_pass_rate: float
    # Average fraction of rubric criteria passed across tasks.
    mean_criteria_pass_rate: float
    num_tasks: int
