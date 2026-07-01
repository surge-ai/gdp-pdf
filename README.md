# GDP.pdf Runner

A small runner for the
[GDP.pdf benchmark](https://surgehq.ai/benchmarks/gdp-pdf): generate model
responses to multimodal document prompts and grade them against rubric criteria.

GDP.pdf is a multimodal / reasoning benchmark. Each task is a real-world
professional **prompt** paired with one or more **attachments** (PDFs, and
sometimes images) and a list of expert-written **rubric criteria**. A model
produces a single response, which is graded against each rubric item.

It does not include the GDP.pdf prompts, attachments, or rubrics. That dataset is
published as a held-out, evaluation-only benchmark (Apache-2.0): do not train,
fine-tune, or select checkpoints on it.

## Install

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e .
```

## CLI

```bash
# generate model responses for every task x variant
gdp-pdf run --config configs/local.example.yaml

# grade saved responses against their rubrics and report the benchmark score
gdp-pdf grade --config configs/local.example.yaml
```

`run` writes `attempts.jsonl` and `grade` writes `grades.jsonl` under `output_dir`;
both are append-only and resumable (re-running skips work already on disk).

Every call is also logged verbatim to `output_dir/transcripts/`: one JSON file per
attempt under `transcripts/attempts/` (prompt, completion kwargs, attachment
digests, raw provider response, usage/cost) and one per grade under
`transcripts/grades/` (judge messages, raw judge output, per-rubric verdicts).
Attachments are referenced by path + sha256 rather than re-inlined, so the logs
stay readable. This is always on.

## Testing on the official 100

The config defaults to the Hugging Face dataset, so a full run evaluates all 100
held-out tasks:

```bash
export OPENAI_API_KEY=...    # + any providers your variants use
export GEMINI_API_KEY=...    # judge model
huggingface-cli login        # optional; raises HF rate limits

gdp-pdf run   --config configs/local.example.yaml
gdp-pdf grade --config configs/local.example.yaml
```

`grade` prints, per variant, `all_pass` (the headline leaderboard number) and
`mean_criteria` so you can compare against the
[public leaderboard](https://surgehq.ai/leaderboards/gdp-pdf).

### Offline single-task check

To smoke-test the pipeline on one *real* task without scanning all 100, you can
materialize official task #1 into a local (git-ignored) pack and point the config
at it:

```bash
python scripts/sync_sample_from_hf.py --index 0   # -> task_packs/official_local/
# then set dataset.task_pack: ./task_packs/official_local in your config
```

This pack contains held-out, evaluation-only content and is git-ignored — do not
commit it. The committed `task_packs/sample_pdf/` is a synthetic placeholder safe
to share. Offline structural tests (no network/keys) run via:

```bash
python tests/test_offline.py
```
