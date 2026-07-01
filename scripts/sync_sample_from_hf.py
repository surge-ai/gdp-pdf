"""Materialize an official GDP.pdf task into a local offline YAML pack.

This pulls one row from `surgeai/GDP.pdf` and writes it as a task pack so that
offline runs exercise a *real* benchmark task (by default the first of the 100).

The output pack contains held-out, evaluation-only benchmark content (the
prompt, the rubric criteria, and the PDF). It is written under a gitignored
directory and must NOT be committed or used as training data.

Usage:
    python scripts/sync_sample_from_hf.py            # first task -> task_packs/official_local/
    python scripts/sync_sample_from_hf.py --index 0 --repo surgeai/GDP.pdf
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import yaml
from datasets import load_dataset
from huggingface_hub import hf_hub_download

from gdp_pdf.dataset import _rubrics_from_row


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", default="surgeai/GDP.pdf")
    parser.add_argument("--split", default="test")
    parser.add_argument("--index", type=int, default=0, help="row index to materialize")
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("task_packs/official_local"),
        help="gitignored output pack directory",
    )
    args = parser.parse_args()

    row = load_dataset(args.repo, split=args.split)[args.index]
    task_id = str(row.get("task_id") or row.get("id") or args.index)

    out = args.out
    (out / "tasks").mkdir(parents=True, exist_ok=True)
    (out / "attachments").mkdir(parents=True, exist_ok=True)

    src_pdf = hf_hub_download(repo_id=args.repo, filename=row["pdf_path"], repo_type="dataset")
    pdf_name = f"{task_id}.pdf"
    shutil.copyfile(src_pdf, out / "attachments" / pdf_name)

    rubrics = [{"id": r.id, "criterion": r.criterion} for r in _rubrics_from_row(row)]
    task_doc = {
        "id": task_id,
        "prompt": row["prompt"],
        "attachments": [f"attachments/{pdf_name}"],
        "rubrics": rubrics,
        "metadata": {"source": args.repo, "split": args.split, "index": args.index},
    }
    (out / "tasks" / f"{task_id}.yaml").write_text(
        yaml.safe_dump(task_doc, sort_keys=False, allow_unicode=True)
    )
    (out / "manifest.yaml").write_text(
        yaml.safe_dump(
            {
                "name": f"official_{task_id}",
                "description": "Held-out GDP.pdf task materialized locally. Do not commit.",
                "tasks": [f"tasks/{task_id}.yaml"],
            },
            sort_keys=False,
        )
    )

    print(f"wrote official task {task_id} ({len(rubrics)} rubrics) to {out}")
    print("point your config's dataset.task_pack at this directory for offline runs")


if __name__ == "__main__":
    main()
