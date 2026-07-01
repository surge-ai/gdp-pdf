"""Measure judge (grader) variance by grading the same attempts K times.

Runs the grader K independent times over a fixed ``attempts.jsonl`` (each pass
into its own dir), then reports:

* Headline stability: ``all_pass_rate`` and ``mean_criteria_pass_rate`` per pass,
  plus mean / range across passes (range is the honest summary at small K).
* Verdict-level agreement over (task, criterion) cells common to every pass:
  - percent non-unanimous cells (simple "flip rate"),
  - Fleiss' kappa (inter-pass agreement on the binary pass/fail label),
  - mean per-cell pass-rate std.

Only cells that graded successfully (no judge error) in *all* passes are used for
the agreement stats, so a parse failure in one pass doesn't distort the rest.

Usage:
    python scripts/grader_variance.py \
        --config configs/opus.max.gemini_judge.yaml \
        --attempts runs/opus_max/attempts.jsonl \
        --runs 3 --out runs/variance/gemini
"""

from __future__ import annotations

import argparse
import shutil
import statistics
from dataclasses import replace
from pathlib import Path

from gdp_pdf import jsonl_store
from gdp_pdf.config import load_config
from gdp_pdf.rubric_judge import benchmark_score
from gdp_pdf.runner import Runner
from gdp_pdf.schema import RubricResult


def grade_passes(config_path: Path, attempts: Path, runs: int, out_root: Path) -> list[Path]:
    base = load_config(config_path)
    out_root.mkdir(parents=True, exist_ok=True)
    dirs: list[Path] = []
    for i in range(1, runs + 1):
        run_dir = out_root / f"run{i}"
        run_dir.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(attempts, run_dir / "attempts.jsonl")
        (run_dir / "grades.jsonl").unlink(missing_ok=True)  # always a clean pass
        print(f"\n=== grading pass {i}/{runs} -> {run_dir} ===")
        Runner(replace(base, output_dir=run_dir)).grade()
        dirs.append(run_dir)
    return dirs


def _binary_cells(run_dir: Path) -> dict[tuple[str, str], int]:
    """Map (task_id, rubric_id) -> 1/0 for each successfully graded pass/fail cell."""
    cells: dict[tuple[str, str], int] = {}
    for g in jsonl_store.latest_grades(run_dir):
        if g.error is not None:
            continue
        for rg in g.rubric_grades:
            if rg.result in (RubricResult.PASS, RubricResult.FAIL):
                cells[(g.task_id, rg.rubric_id)] = 1 if rg.result is RubricResult.PASS else 0
    return cells


def _fleiss_kappa(rows: list[list[int]]) -> float:
    """Fleiss' kappa for N items x 2 categories; rows are [n_fail, n_pass] counts."""
    n_items = len(rows)
    raters = sum(rows[0])
    if n_items == 0 or raters < 2:
        return float("nan")
    p_j = [sum(r[j] for r in rows) / (n_items * raters) for j in (0, 1)]
    p_e = sum(p * p for p in p_j)
    p_bar = sum(
        (sum(c * c for c in row) - raters) / (raters * (raters - 1)) for row in rows
    ) / n_items
    if p_e >= 1.0:  # every cell unanimous and same category -> perfect agreement
        return 1.0
    return (p_bar - p_e) / (1 - p_e)


def analyze(dirs: list[Path]) -> None:
    print("\n" + "=" * 60)
    print(f"GRADER VARIANCE over {len(dirs)} passes")
    print("=" * 60)

    all_pass, mean_crit, ns = [], [], []
    for i, d in enumerate(dirs, 1):
        grades = [g for g in jsonl_store.latest_grades(d) if g.error is None]
        score = benchmark_score(grades)
        all_pass.append(score.all_pass_rate)
        mean_crit.append(score.mean_criteria_pass_rate)
        ns.append(score.num_tasks)
        print(
            f"  pass {i}: all_pass={score.all_pass_rate:.1%}  "
            f"mean_criteria={score.mean_criteria_pass_rate:.1%}  (n={score.num_tasks})"
        )

    def summarize(name: str, xs: list[float]) -> None:
        rng = max(xs) - min(xs)
        std = statistics.stdev(xs) if len(xs) > 1 else 0.0
        print(
            f"  {name:14} mean={statistics.mean(xs):.1%}  "
            f"range={min(xs):.1%}..{max(xs):.1%} (spread {rng:.1%})  std={std:.1%}"
        )

    print("\nheadline stability:")
    summarize("all_pass", all_pass)
    summarize("mean_criteria", mean_crit)
    print(f"  gradable tasks per pass (n): {ns}")

    # Verdict-level agreement on cells graded in EVERY pass.
    per_run = [_binary_cells(d) for d in dirs]
    common = set(per_run[0])
    for cells in per_run[1:]:
        common &= set(cells)
    print(f"\nverdict-level agreement ({len(common)} (task,criterion) cells common to all passes):")
    if not common:
        print("  no common cells to compare")
        return

    non_unanimous = 0
    fleiss_rows: list[list[int]] = []
    cell_stds: list[float] = []
    for key in common:
        votes = [cells[key] for cells in per_run]
        if len(set(votes)) > 1:
            non_unanimous += 1
        fleiss_rows.append([votes.count(0), votes.count(1)])
        cell_stds.append(statistics.pstdev(votes))

    print(f"  non-unanimous cells : {non_unanimous}/{len(common)} = {non_unanimous / len(common):.1%}")
    print(f"  Fleiss' kappa       : {_fleiss_kappa(fleiss_rows):.3f}  (1.0=perfect, >0.8 strong)")
    print(f"  mean per-cell std   : {statistics.mean(cell_stds):.3f}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True, type=Path)
    ap.add_argument("--attempts", required=True, type=Path)
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--out", type=Path, default=Path("runs/variance"))
    ap.add_argument("--analyze-only", action="store_true", help="skip grading; analyze existing dirs")
    args = ap.parse_args()

    if args.analyze_only:
        dirs = sorted(p for p in args.out.glob("run*") if p.is_dir())
    else:
        dirs = grade_passes(args.config, args.attempts, args.runs, args.out)
    analyze(dirs)


if __name__ == "__main__":
    main()
