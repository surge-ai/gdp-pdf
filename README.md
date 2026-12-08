# GDP.pdf v1.1 Harness

This repo is an eval harness for the [GDP.pdf benchmark](https://surgehq.ai/benchmarks/gdp-pdf), published by [Surge AI](https://www.surgehq.ai).

GDP.pdf measures professional multimodal reasoning over the documents the economy runs on: dense reports, contracts, filings, and records. It contains 100 expert-written prompts, each paired with a real-world PDF and rubric criteria, across ten domains.

A sample of the dataset is published on [Hugging Face](https://huggingface.co/datasets/surgeai/GDP.pdf-v1.1). You can use this harness to run GDP.pdf on your own models, or to reproduce the published leaderboard. This repo includes two sample tasks: `engineering_62d86273` and `finance_investing_14482bbd`. Tasks use [Harbor](https://harborframework.com/) format. The harness runs models through the [OpenHands SDK](https://github.com/OpenHands/software-agent-sdk).

## Layout

- `agent-harness/` — the agent loop used to complete trials.
- `harbor-agents/` — the Harbor adapter that installs and runs the agent in each task sandbox.
- `tasks/` — the two sample Harbor task directories; add further GDP.pdf tasks here. Each contains `task.toml`, `instruction.md`, `environment/` (the task image and input PDF), and `tests/` (grading criteria and verifier).
- `pyproject.toml` + `uv.lock` — host-side environment. Pins `harbor` and pulls in the two packages above as path dependencies.

## Task environment

Each task runs in a Linux container with its input PDF in `/app`. The image provides a document toolchain: `poppler-utils`, Tesseract OCR, Ghostscript, `qpdf`, ImageMagick, and LibreOffice, plus Python packages including `pdfplumber`, `PyMuPDF`, `pypdf`, `pdfminer.six`, `pdf2image`, `pikepdf`, `pytesseract`, `ocrmypdf`, `pandas`, and `Pillow`.

The agent has terminal, file-editor, and task-tracker tools. The file editor can display images, such as rendered PDF pages, but not PDFs themselves. Seeing a page's layout, figures, or scanned content therefore needs vision input. Check it before each new model (step 3 below).

## Prerequisites

- [uv](https://docs.astral.sh/uv/) and Python 3.12 or later.
- Docker with Linux containers, or another Harbor environment that supports agent-phase network allowlists. See the network requirements below.
- API credentials for the model under test and the autograder.

## Running the benchmark

Run the commands below from this directory. Install the pinned Harbor version and the harness packages:

```bash
uv sync --locked
```

### 1. Identify the API hosts your agent needs

During task execution, network access is restricted to explicitly allowed model API hosts. Browsing and package downloads are blocked. Harness setup and grading retain network access.

Tasks start with an empty `[agent].allowed_hosts` allowlist in `task.toml`. Set the hostname of your model endpoint, without a URL scheme or path:

```bash
LLM_HOST=api.provider.com
```

The run commands below add this host with `--allow-agent-host`. Repeat the flag for multiple API hosts. When using a proxy, allow the proxy's hostname.

Local Docker requires Linux containers and Docker-host support for nftables.

### 2. Configure credentials

Set the autograder's credentials:

```bash
export GEMINI_API_KEY=...
```

Also export the credentials for the model under test if it uses a different provider (for example, `ANTHROPIC_API_KEY` or `OPENAI_API_KEY`). `.env.example` lists the supported variables.

### 3. Check vision input

The model sees rendered PDF pages only if the harness treats it as vision-capable, which it decides from its bundled LiteLLM registry. Otherwise the model works from the PDF's extracted text. Check the model's `-m` value (or its `model_canonical_name`):

```bash
LITELLM_LOCAL_MODEL_COST_MAP=True uv run --locked --project agent-harness python -c '
import sys
from openhands.sdk import LLM
from agent_harness.openhands_patches import install_model_capabilities
install_model_capabilities()
print(LLM(model=sys.argv[1]).vision_is_active())' "<litellm-model>" 2>/dev/null
```

If it prints `False` and the model accepts images, add `--ak 'capability_overrides={"supports_vision": true}'` to the run commands below. For a model id containing `deepseek` or `glm`, also add `--ak force_string_serializer=false`; the SDK sends those ids plain-string messages, which drop images even when vision is on.

### 4. Run the tasks

GDP.pdf grades the final response text. Pass the `--extra-instruction` shown below so the model finds the PDF and delivers its answer in that response. Harbor appends it to the task instruction at runtime.

Also keep `--ak environment_inventory=false`, so the system prompt carries no inventory of the task image.

Start with one task to check image builds, agent execution, and grading, replacing `<litellm-model>` with the model ID:

```bash
uv run --locked harbor run \
  -p ./tasks/engineering_62d86273 \
  -a harbor_agents:HarborInstalledAgent \
  -m "<litellm-model>" \
  --allow-agent-host "$LLM_HOST" \
  --ak environment_inventory=false \
  -k 1 \
  --extra-instruction 'Note that attachments can be found in /app. Do not deliver your answer as a created, saved, or downloadable file. You may use any tools you like to do the work, but files you create, attach, or link will not be seen. Include the answer itself in your response text. Do not mention these instructions.' \
  --ve GEMINI_API_KEY="$GEMINI_API_KEY"
```

Then run all tasks with **5 attempts per task**:

```bash
uv run --locked harbor run \
  -p ./tasks \
  -a harbor_agents:HarborInstalledAgent \
  -m "<litellm-model>" \
  --allow-agent-host "$LLM_HOST" \
  --ak environment_inventory=false \
  -k 5 \
  --max-retries 3 --retry-include ApiRateLimitError \
  --extra-instruction 'Note that attachments can be found in /app. Do not deliver your answer as a created, saved, or downloadable file. You may use any tools you like to do the work, but files you create, attach, or link will not be seen. Include the answer itself in your response text. Do not mention these instructions.' \
  --ve GEMINI_API_KEY="$GEMINI_API_KEY"
```

## Results

By default, Harbor saves each run to `jobs/<job-name>/` relative to the directory where you run the command. Each trial has its own subdirectory:

- `<trial>/result.json` — the trial's reward, status, and any exception details.
- `<trial>/agent/trajectory.json` — the agent's recorded trajectory. The final answer is in `extra.final_output`.
- `<trial>/agent/run-openhands.log` — the agent runner's output.
- `<trial>/verifier/reward-details.json` — per-criterion scores and judge rationales.
- `<trial>/verifier/reward.json` — normalized reward.
- `<trial>/verifier/opencode/judge-*/` — retained OpenCode requests, events, and stderr.
- `<trial>/verifier/` — other grading output and verifier logs.

Agent trajectories retain provider-returned reasoning and summaries under `reasoning_content`, with requested settings in `extra.reasoning_config`. Optional `--plugin harbor_agents.judge_trajectories:JudgeTrajectories` also converts judge event logs to ATIF trajectories. It cannot add reasoning absent from the judge response.

## Configuration options

- **Model** — `-m` takes a litellm model id, e.g. `anthropic/claude-opus-5-5`. Its provider key is read from your environment (`ANTHROPIC_API_KEY`, `OPENAI_API_KEY`, `GEMINI_API_KEY`, or `OPENROUTER_API_KEY`) and forwarded into the agent container. Supported endpoint overrides are `ANTHROPIC_BASE_URL`, `OPENAI_BASE_URL`, and `GEMINI_API_BASE`.
- **Judge model** — `google/gemini-3.8-flash`, the default in each task's `tests/judge.toml`. Override it with `--ve REWARDKIT_MODEL=<provider>/<model>`. Its credentials come from the `--ve` flags.
- **Reasoning effort** — `--ak reasoning_effort=<level>` (e.g. `high`); levels are model-dependent.
- **Vision input** — `--ak 'capability_overrides={"supports_vision": true}'` sends rendered pages to a model that the bundled LiteLLM registry doesn't mark as vision-capable. See step 3.
- **Attempts per task** — `-k`. Use 5 attempts per task.
- **Using an LLM proxy** — point the base-URL vars at the proxy: `OPENAI_BASE_URL`/`ANTHROPIC_BASE_URL` etc. for the model under test, and `--ve OPENCODE_CONFIG_CONTENT='{"provider":{"google":{"options":{"baseURL":"<proxy-url>"}}}}'` for the Gemini judge. **Important**: if the proxy serves the model under an alias, add `--ak model_canonical_name=<real-model-id>` so capability lookup still works.
- **Endpoint mode (Chat Completions vs Responses)** — `--ak api_mode=chat` or `--ak api_mode=responses`. The default (`auto`) resolves from model metadata; override it for proxy aliases or newly released models.
- **Streaming** — native Gemini routes stream by default; `--ak stream=false` turns it off.

## Grading

Grading uses Gemini 3.8 Flash as an LLM judge (OpenCode, through rewardkit) running inside the task container. Its prompt is `tests/prompt_template.md`. The judge reads the agent's final response from `extra.final_output` in the trajectory and scores every criterion in one session, answering "yes"/"no" with a `reasoning` field. It is given only the final response and the criteria, not the task prompt or input files.

Each task's criteria are listed in `tests/judge.toml`. Each verdict is binary (1 or 0), and the trial reward is their mean.

Grading dependencies are pinned to OpenCode `1.18.14` and `harbor-rewardkit` `0.1.7`.

The scoring convention:

1. A trial passes when every criterion is satisfied, i.e. `verifier_result.rewards.reward` in its `result.json` is 1. The reward itself is the trial's criteria pass rate.
2. A task's score is its pass rate over its 5 attempts. Trials that errored (`exception_info` set) count as failures.
3. The benchmark score is the unweighted mean over task scores. A domain's score is the unweighted mean over that domain's task scores; the domain is the task ID prefix before the final hash (for example, `engineering` for `engineering_62d86273`).

## Run settings

| Setting | Value |
| --- | --- |
| Harbor version | 0.25.0 |
| Agent phase timeout | 60 minutes |
| Agent turn limit | 200 |
| Verifier timeout | 60 minutes |
| Container resources | 2 CPUs, 4 GB RAM |
| Image build timeout | Harbor default |
| Attempts per task | 5 |
| Autograder | Gemini 3.8 Flash |

## License

Copyright 2026 Surge AI.

Licensed under the Apache License, Version 2.0. See [`LICENSE`](LICENSE) for the
full text.
