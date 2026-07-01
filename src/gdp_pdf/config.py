from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import yaml


@dataclass(frozen=True)
class RunVariant:
    """A model paired with an attempt count.

    GDP.pdf has no execution modes or tools: each attempt is a single
    multimodal completion over the task prompt plus its attachments. The same
    model may appear as multiple variants (e.g. different reasoning effort).
    """

    name: str
    model: str
    attempts: int = 1
    reasoning_effort: str | None = None
    max_output_tokens: int | None = None
    extra: dict[str, object] = field(default_factory=dict)


@dataclass(frozen=True)
class DatasetSource:
    """Where tasks come from.

    The primary source is the Hugging Face dataset (`surgeai/GDP.pdf`): a parquet
    metadata table plus PDFs stored via Git LFS. A local YAML `task_pack` is the
    secondary offline format. Provide exactly one of `hf_repo` or `task_pack`.
    """

    hf_repo: str | None = None
    split: str = "test"
    task_pack: Path | None = None
    # Optional cap on number of tasks (first N), for quick partial runs.
    limit: int | None = None


@dataclass(frozen=True)
class GradingConfig:
    judge_model: str


@dataclass(frozen=True)
class RunConfig:
    dataset: DatasetSource
    output_dir: Path
    variants: list[RunVariant]
    grading: GradingConfig
    max_workers: int = 1
    resume: bool = True


def load_config(path: Path) -> RunConfig:
    """Load a run config from a YAML file."""
    raw = yaml.safe_load(Path(path).read_text())
    if not isinstance(raw, dict):
        raise ValueError(f"config must be a mapping, got {type(raw).__name__}")

    ds = raw.get("dataset") or {}
    dataset = DatasetSource(
        hf_repo=ds.get("hf_repo"),
        split=ds.get("split", "test"),
        task_pack=Path(ds["task_pack"]) if ds.get("task_pack") else None,
        limit=ds.get("limit"),
    )

    variants = [_parse_variant(v) for v in raw.get("variants", [])]
    if not variants:
        raise ValueError("config must define at least one variant")

    g = raw.get("grading") or {}
    if "judge_model" not in g:
        raise ValueError("config must define grading.judge_model")
    grading = GradingConfig(judge_model=g["judge_model"])

    return RunConfig(
        dataset=dataset,
        output_dir=Path(raw["output_dir"]),
        variants=variants,
        grading=grading,
        max_workers=int(raw.get("max_workers", 1)),
        resume=bool(raw.get("resume", True)),
    )


def _parse_variant(v: dict) -> RunVariant:
    known = {
        "name",
        "model",
        "attempts",
        "reasoning_effort",
        "max_output_tokens",
        "extra",
    }
    # Accept both an explicit `extra:` block and stray top-level provider params;
    # both are forwarded verbatim as LiteLLM completion kwargs.
    extra = dict(v.get("extra") or {})
    extra.update({k: val for k, val in v.items() if k not in known})
    return RunVariant(
        name=v["name"],
        model=v["model"],
        attempts=int(v.get("attempts", 1)),
        reasoning_effort=v.get("reasoning_effort"),
        max_output_tokens=v.get("max_output_tokens"),
        extra=extra,
    )
