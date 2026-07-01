# GDP.pdf (Inspect AI)

The [GDP.pdf benchmark](https://surgehq.ai/benchmarks/gdp-pdf) implemented as an
[Inspect AI](https://inspect.aisi.org.uk) task: generate model responses to
multimodal document prompts and grade them against expert rubric criteria.

GDP.pdf is a multimodal / reasoning benchmark. Each task is a real-world
professional **prompt** paired with one or more **attachments** (PDFs, and
sometimes images) and a list of expert-written **rubric criteria**. A model
produces a single response, which a judge model grades against each rubric item.

This is a thin layer on top of Inspect: a dataset loader
(`src/gdp_pdf/dataset.py`), a whole-rubric scorer (`src/gdp_pdf/scorer.py`), and
the task itself (`src/gdp_pdf/task.py`). Inspect provides everything else —
model calls, retries, concurrency, verbatim transcripts and `.eval` logs,
resume, and repeated attempts.

It does not include the GDP.pdf prompts, attachments, or rubrics. That dataset
is published as a held-out, evaluation-only benchmark (Apache-2.0): do not
train, fine-tune, or select checkpoints on it.

## Install

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e .
```

## Run

```bash
export OPENAI_API_KEY=...     # + any providers for the model under test
export GEMINI_API_KEY=...     # judge model (default: google/gemini-2.5-flash)
huggingface-cli login         # optional; raises HF rate limits

# evaluate all 100 held-out tasks with the default HF dataset
inspect eval src/gdp_pdf/task.py --model openai/gpt-4o

# pick the judge, cap tasks, and raise concurrency
inspect eval src/gdp_pdf/task.py \
  --model anthropic/claude-opus-4-20250514 \
  -T judge_model=google/gemini-2.5-flash \
  -T limit=10 \
  --max-connections 8
```

The scorer reports two metrics per model: `all_pass/mean` (the headline
leaderboard number — every rubric criterion satisfied) and
`mean_criteria/mean` (average fraction of criteria satisfied), comparable to the
[public leaderboard](https://surgehq.ai/leaderboards/gdp-pdf).

Useful Inspect flags: `--epochs N` runs each task N times for variance,
`--limit N` caps tasks, `inspect eval-retry` resumes a failed run, and
`inspect view` opens the log viewer with full per-sample transcripts.

## Offline single-task check

To smoke-test without keys, run the task against a local pack with Inspect's
mock model (no network, no judge calls):

```bash
# Inspect chdirs into the task file's directory, so pass task_pack as an
# absolute path ($PWD expands before the CLI runs).
inspect eval src/gdp_pdf/task.py \
  -T task_pack="$PWD/task_packs/sample_pdf" \
  --model mockllm/model -T judge_model=mockllm/model
```

The committed `task_packs/sample_pdf/` is a synthetic placeholder safe to share.
To exercise a *real* task, materialize official task #1 into a local
(git-ignored) pack:

```bash
python scripts/sync_sample_from_hf.py --index 0   # -> task_packs/official_local/
inspect eval src/gdp_pdf/task.py -T task_pack="$PWD/task_packs/official_local" --model ...
```

This pack contains held-out, evaluation-only content and is git-ignored — do not
commit it.

Structural tests (no network/keys) run via:

```bash
python tests/test_offline.py
```
