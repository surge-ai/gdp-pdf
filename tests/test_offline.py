"""Offline smoke tests: no network, no API keys.

Exercises everything except the actual model/judge calls (those need provider
keys): config parsing, YAML task-pack loading, multimodal encoding, JSONL
round-trip with resume, and benchmark scoring.

Run with: .venv/bin/python tests/test_offline.py
"""

from __future__ import annotations

import tempfile
from pathlib import Path

from gdp_pdf.config import DatasetSource, load_config
from gdp_pdf.dataset import load_task_pack, load_tasks
from gdp_pdf.jsonl_store import append_attempt, append_grade, has_attempt, read_grades
from gdp_pdf.litellm_client import build_message_content
from gdp_pdf.rubric_judge import (
    _normalize_score_entries,
    _parse_scores,
    _score_passes,
    benchmark_score,
)
from gdp_pdf.schema import (
    AttemptRecord,
    AttemptStatus,
    GradeRecord,
    RubricGrade,
    RubricResult,
)

REPO = Path(__file__).resolve().parent.parent
PACK = REPO / "task_packs" / "sample_pdf"


def test_load_task_pack() -> None:
    tasks = {t.id: t for t in load_task_pack(PACK)}
    assert set(tasks) == {"sample_001", "sample_002"}
    for task in tasks.values():
        assert task.prompt.strip()
        assert len(task.attachments) == 1 and task.attachments[0].exists()
        assert task.rubrics and all(r.id and r.criterion for r in task.rubrics)
    assert [r.id for r in tasks["sample_002"].rubrics] == ["r1", "r2", "r3", "r4"]
    # dispatch via load_tasks(DatasetSource) gives the same result
    assert {t.id for t in load_tasks(DatasetSource(task_pack=PACK))} == set(tasks)


def test_build_message_content() -> None:
    task = load_task_pack(PACK)[0]
    content = build_message_content(task.prompt, task.attachments)
    assert content[0]["type"] == "text"
    pdf_part = content[1]
    assert pdf_part["type"] == "file"
    assert pdf_part["file"]["file_data"].startswith("data:application/pdf;base64,")


def test_load_config_offline() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        cfg_path = Path(tmp) / "cfg.yaml"
        cfg_path.write_text(
            f"""
dataset:
  task_pack: {PACK}
output_dir: {tmp}/runs
variants:
  - name: v1
    model: example-model
    attempts: 2
    reasoning_effort: high
grading:
  judge_model: gemini-2.5-flash
"""
        )
        cfg = load_config(cfg_path)
        assert cfg.dataset.task_pack == PACK
        assert cfg.dataset.hf_repo is None
        assert cfg.variants[0].attempts == 2
        assert cfg.variants[0].reasoning_effort == "high"


def test_jsonl_roundtrip_and_resume() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp)
        rec = AttemptRecord("t1", "v1", "m", 0, AttemptStatus.COMPLETED, response_text="hi")
        assert not has_attempt(out, "t1", "v1", 0)
        append_attempt(out, rec)
        assert has_attempt(out, "t1", "v1", 0)
        assert not has_attempt(out, "t1", "v1", 1)
        # a different variant of the same model is a separate run
        assert not has_attempt(out, "t1", "v2", 0)


def test_benchmark_score() -> None:
    grades = [
        GradeRecord(
            "t1", "v1", "m", 0, "judge",
            rubric_grades=[
                RubricGrade("r1", RubricResult.PASS),
                RubricGrade("r2", RubricResult.PASS),
            ],
            score=1.0,
        ),
        GradeRecord(
            "t2", "v1", "m", 0, "judge",
            rubric_grades=[
                RubricGrade("r1", RubricResult.PASS),
                RubricGrade("r2", RubricResult.FAIL),
            ],
            score=0.5,
        ),
    ]
    score = benchmark_score(grades)
    assert score.num_tasks == 2
    assert score.all_pass_rate == 0.5          # 1 of 2 tasks fully passed
    assert score.mean_criteria_pass_rate == 0.75  # (1.0 + 0.5) / 2


def test_parse_whole_rubric_scores() -> None:
    # Canonical Surge `whole_rubric` shape: {"scores": [{criterion_id, score, rationale}]}.
    canonical = (
        '{"scores": [{"criterion_id": "r1", "score": "1", "rationale": "ok"}, '
        '{"criterion_id": "r2", "score": "0", "rationale": "no"}]}'
    )
    verdicts = _parse_scores(canonical)
    assert set(verdicts) == {"r1", "r2"}
    assert _score_passes(verdicts["r1"]["score"]) is True
    assert _score_passes(verdicts["r2"]["score"]) is False
    assert verdicts["r1"]["rationale"] == "ok"

    # Fenced output and a bare top-level array both parse.
    fenced = '```json\n[{"criterion_id": "r1", "score": "1", "rationale": "ok"}]\n```'
    assert set(_parse_scores(fenced)) == {"r1"}

    # A dict keyed by criterion_id (a shape some models emit) is normalized.
    keyed = {"r1": {"score": "1"}, "r2": "0"}
    entries = _normalize_score_entries(keyed)
    assert {e["criterion_id"] for e in entries} == {"r1", "r2"}


def test_score_passes_tolerates_variants() -> None:
    assert _score_passes("1") is True
    assert _score_passes(1) is True
    assert _score_passes("1.0") is True
    assert _score_passes("0") is False
    assert _score_passes(None) is False
    assert _score_passes("nope") is False


def _run_all() -> None:
    test_load_task_pack()
    test_build_message_content()
    test_load_config_offline()
    test_jsonl_roundtrip_and_resume()
    test_benchmark_score()
    test_parse_whole_rubric_scores()
    test_score_passes_tolerates_variants()
    print("all offline tests passed")


if __name__ == "__main__":
    _run_all()
