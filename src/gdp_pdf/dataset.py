from __future__ import annotations

import re
from pathlib import Path

import yaml
from datasets import load_dataset
from huggingface_hub import hf_hub_download

from gdp_pdf.config import DatasetSource
from gdp_pdf.schema import RubricItem, Task

PDF_CACHE_DIR = Path("./pdf_cache")

# Matches the HF rubric columns, e.g. "rubric - 12. criterion".
_RUBRIC_RE = re.compile(r"rubric\s*-\s*(\d+)\.\s*criterion", re.IGNORECASE)


def load_tasks(source: DatasetSource) -> list[Task]:
    """Load tasks from whichever source is configured."""
    if (source.hf_repo is None) == (source.task_pack is None):
        raise ValueError("provide exactly one of `hf_repo` or `task_pack`")
    if source.hf_repo is not None:
        return load_hf_dataset(source)
    tasks = load_task_pack(source.task_pack)
    return tasks[: source.limit] if source.limit is not None else tasks


def load_hf_dataset(source: DatasetSource) -> list[Task]:
    """Load + validate tasks from the Hugging Face parquet dataset.

    Reads the configured split, gathers the `rubric - N. criterion` columns into
    `RubricItem`s, and resolves each `pdf_path` to a local file downloaded via
    `hf_hub_download` into `PDF_CACHE_DIR`.
    """
    rows = load_dataset(source.hf_repo, split=source.split)

    tasks: list[Task] = []
    for index, row in enumerate(rows):
        if source.limit is not None and index >= source.limit:
            break
        task_id = str(row.get("task_id") or row.get("id") or index)

        pdf_rel = row["pdf_path"]
        local_pdf = Path(
            hf_hub_download(
                repo_id=source.hf_repo,
                filename=pdf_rel,
                repo_type="dataset",
                cache_dir=str(PDF_CACHE_DIR),
            )
        )

        tasks.append(
            Task(
                id=task_id,
                prompt=row["prompt"],
                attachments=[local_pdf],
                rubrics=_rubrics_from_row(row),
                metadata={"pdf_path": pdf_rel, "source": source.hf_repo},
            )
        )
    return tasks


def _rubrics_from_row(row: dict) -> list[RubricItem]:
    """Collect non-empty `rubric - N. criterion` columns, ordered by N."""
    found: list[tuple[int, str]] = []
    for column, value in row.items():
        match = _RUBRIC_RE.fullmatch(str(column).strip())
        if match and value not in (None, ""):
            found.append((int(match.group(1)), str(value)))
    found.sort(key=lambda pair: pair[0])
    return [RubricItem(id=f"r{n}", criterion=text) for n, text in found]


def load_task_pack(root: Path) -> list[Task]:
    """Load + validate tasks from a local YAML task pack (offline format)."""
    root = Path(root)
    manifest = yaml.safe_load((root / "manifest.yaml").read_text())
    if not manifest or "tasks" not in manifest:
        raise ValueError(f"task pack {root} has no `tasks` in manifest.yaml")

    tasks: list[Task] = []
    for rel in manifest["tasks"]:
        spec = yaml.safe_load((root / rel).read_text())
        attachments = [root / a for a in spec.get("attachments", [])]
        for path in attachments:
            if not path.exists():
                raise FileNotFoundError(f"missing attachment {path} for task {spec['id']}")
        rubrics = [
            RubricItem(id=str(r["id"]), criterion=r["criterion"])
            for r in spec.get("rubrics", [])
        ]
        tasks.append(
            Task(
                id=str(spec["id"]),
                prompt=spec["prompt"],
                attachments=attachments,
                rubrics=rubrics,
                metadata=spec.get("metadata", {}),
            )
        )
    return tasks
