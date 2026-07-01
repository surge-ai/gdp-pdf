from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed

from gdp_pdf import jsonl_store
from gdp_pdf.config import RunConfig, RunVariant
from gdp_pdf.dataset import load_tasks
from gdp_pdf.litellm_client import generate_attempt
from gdp_pdf.rubric_judge import benchmark_score, grade_attempt
from gdp_pdf.schema import AttemptRecord, AttemptStatus, GradeRecord, Task


class Runner:
    def __init__(self, config: RunConfig) -> None:
        self.config = config

    def run(self) -> None:
        """Generate missing attempts and persist all records."""
        tasks = load_tasks(self.config.dataset)
        out = self.config.output_dir

        jobs: list[tuple[Task, RunVariant, int]] = []
        for variant in self.config.variants:
            for task in tasks:
                for attempt_index in range(variant.attempts):
                    if self.config.resume and jsonl_store.has_attempt(
                        out, task.id, variant.name, attempt_index
                    ):
                        continue
                    jobs.append((task, variant, attempt_index))

        print(f"running {len(jobs)} attempts ({len(tasks)} tasks x {len(self.config.variants)} variants)")
        done = 0
        for record in self._imap_unordered(lambda job: self.run_attempt(*job), jobs):
            jsonl_store.append_attempt(out, record)
            done += 1
            flag = "" if record.status is AttemptStatus.COMPLETED else f" [{record.status.value}]"
            print(f"  [{done}/{len(jobs)}] {record.task_id} {record.variant}#{record.attempt_index}{flag}")

    def run_attempt(
        self,
        task: Task,
        variant: RunVariant,
        attempt_index: int,
    ) -> AttemptRecord:
        """Generate one attempt: a single multimodal completion."""
        return generate_attempt(task, variant, attempt_index, self.config.output_dir)

    def grade(self) -> None:
        """Grade saved attempts against rubrics and report the benchmark score."""
        tasks = {t.id: t for t in load_tasks(self.config.dataset)}
        out = self.config.output_dir

        # Only successfully-graded attempts count as done; errored grades retry.
        graded = {
            (g.task_id, g.variant, g.attempt_index)
            for g in jsonl_store.latest_grades(out)
            if g.error is None
        }
        attempts = jsonl_store.latest_attempts(out)

        to_grade = [
            a
            for a in attempts
            if a.status is AttemptStatus.COMPLETED
            and (a.task_id, a.variant, a.attempt_index) not in graded
            and a.task_id in tasks
        ]
        print(f"grading {len(to_grade)} attempts")
        done = 0
        for record in self._imap_unordered(lambda a: self.grade_attempt(tasks[a.task_id], a), to_grade):
            jsonl_store.append_grade(out, record)
            done += 1
            print(f"  [{done}/{len(to_grade)}] graded {record.task_id} score={record.score:.0%}")

        self._report()

    def grade_attempt(self, task: Task, attempt: AttemptRecord) -> GradeRecord:
        """Score one stored response against its task's rubrics."""
        return grade_attempt(task, attempt, self.config.grading, self.config.output_dir)

    def _report(self) -> None:
        grades = jsonl_store.latest_grades(self.config.output_dir)
        by_variant: dict[str, list[GradeRecord]] = {}
        for grade in grades:
            if grade.error is None:
                by_variant.setdefault(grade.variant, []).append(grade)

        print("\nbenchmark scores:")
        for variant, variant_grades in sorted(by_variant.items()):
            score = benchmark_score(variant_grades)
            print(
                f"  {variant}: all_pass={score.all_pass_rate:.1%} "
                f"mean_criteria={score.mean_criteria_pass_rate:.1%} "
                f"(n={score.num_tasks})"
            )

    def _imap_unordered(self, fn, items):
        """Yield results as they complete so records are persisted incrementally.

        Writing happens in the caller (single thread), so an interrupted parallel
        run keeps every result already finished and resume picks up the rest.
        """
        items = list(items)
        if self.config.max_workers <= 1:
            for item in items:
                yield fn(item)
            return
        with ThreadPoolExecutor(max_workers=self.config.max_workers) as pool:
            futures = [pool.submit(fn, item) for item in items]
            for future in as_completed(futures):
                yield future.result()
