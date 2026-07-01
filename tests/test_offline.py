"""Offline smoke tests: no network, no API keys, no model calls.

Exercises the two pieces of custom logic that Inspect doesn't provide: loading
GDP.pdf tasks into `Sample`s (multimodal content + rubric metadata) and the
tolerant parsing behind the whole-rubric scorer.

Run with: .venv/bin/python tests/test_offline.py
"""

from __future__ import annotations

from pathlib import Path

from inspect_ai.model import ContentDocument, ContentText

from gdp_pdf.dataset import load_samples
from gdp_pdf.scorer import _normalize_score_entries, _parse_scores, _score_passes

REPO = Path(__file__).resolve().parent.parent
PACK = REPO / "task_packs" / "sample_pdf"


def test_load_task_pack_samples() -> None:
    samples = {s.id: s for s in load_samples(task_pack=str(PACK)).samples}
    assert set(samples) == {"sample_001", "sample_002"}
    for sample in samples.values():
        assert sample.metadata["prompt"].strip()
        rubrics = sample.metadata["rubrics"]
        assert rubrics and all(r["id"] and r["criterion"] for r in rubrics)
    assert [r["id"] for r in samples["sample_002"].metadata["rubrics"]] == [
        "r1",
        "r2",
        "r3",
        "r4",
    ]


def test_sample_multimodal_content() -> None:
    sample = load_samples(task_pack=str(PACK)).samples[0]
    content = sample.input[0].content
    assert isinstance(content[0], ContentText)
    assert isinstance(content[1], ContentDocument)
    assert content[1].mime_type == "application/pdf"


def test_limit() -> None:
    assert len(load_samples(task_pack=str(PACK), limit=1).samples) == 1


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

    # Malformed output degrades to empty verdicts instead of raising.
    assert _parse_scores("sorry, I can't help with that") == {}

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
    test_load_task_pack_samples()
    test_sample_multimodal_content()
    test_limit()
    test_parse_whole_rubric_scores()
    test_score_passes_tolerates_variants()
    print("all offline tests passed")


if __name__ == "__main__":
    _run_all()
