"""The GDP.pdf Inspect task.

Run it with the Inspect CLI, e.g.

    inspect eval src/gdp_pdf/task.py --model openai/gpt-4o \\
        -T judge_model=google/gemini-2.5-flash

Inspect provides everything else: concurrency (`--max-connections`), retries,
verbatim transcripts and `.eval` logs (`inspect view`), resume
(`inspect eval-retry`), and repeated attempts for variance (`--epochs N`).
"""

from __future__ import annotations

from inspect_ai import Task, task
from inspect_ai.solver import generate

from gdp_pdf.dataset import load_samples
from gdp_pdf.scorer import rubric_scorer

DEFAULT_HF_REPO = "surgeai/GDP.pdf"
DEFAULT_JUDGE_MODEL = "google/gemini-2.5-flash"


@task
def gdp_pdf(
    hf_repo: str | None = DEFAULT_HF_REPO,
    split: str = "test",
    task_pack: str | None = None,
    limit: int | None = None,
    judge_model: str = DEFAULT_JUDGE_MODEL,
) -> Task:
    """Multimodal document prompts graded against expert rubric criteria.

    The model under test answers each prompt (with its PDF/image attachment) in
    a single completion; `judge_model` then scores the answer against every
    rubric item, reporting `all_pass` and `mean_criteria`.

    Pass `task_pack=<dir>` to run a local offline pack instead of the Hugging
    Face dataset.
    """
    return Task(
        dataset=load_samples(
            hf_repo=hf_repo, split=split, task_pack=task_pack, limit=limit
        ),
        solver=generate(),
        scorer=rubric_scorer(judge_model=judge_model),
    )
