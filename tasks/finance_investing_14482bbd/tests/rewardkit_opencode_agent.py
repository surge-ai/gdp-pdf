"""Rewardkit agent-judge backend for OpenCode; copied into each task's tests/.

Rewardkit imports every .py in the tests dir before building judges, so this
registers an "opencode" agent usable as `judge = "opencode"` in judge.toml.
The default judge uses OpenCode's Google provider with GEMINI_API_KEY at
run time; test.sh maps it to OpenCode's native credential name internally.
The model comes from judge.toml,
overridable with `--ve REWARDKIT_MODEL=<provider>/<model>`.
"""

import json
import os
import tempfile
from pathlib import Path

from rewardkit.agents import AgentCLI, register_agent


class OpenCodeCLI(AgentCLI):
    name = "opencode"
    cli_name = "opencode"
    install_script = "npm install -g opencode-ai@latest && opencode --version"

    def build_command(self, prompt, schema, allowed_tools=()):
        # OpenCode has no output-schema flag; spell the required shape out in
        # the prompt and let rewardkit's JSON extraction parse the reply.
        prompt = (
            prompt
            + "\n\nYour final message must be exactly one JSON object matching this "
            + "JSON Schema, with no surrounding prose or code fences:\n"
            + json.dumps(schema)
        )
        # Every invocation (including retries) gets its own retained session
        # store. Besides avoiding SQLite contention, this keeps partial and
        # child-session reasoning that the final-message parser does not see.
        log_root = Path(os.environ.get("REWARDKIT_OPENCODE_LOG_DIR", "/logs/verifier/opencode"))
        log_root.mkdir(parents=True, exist_ok=True)
        trace_dir = Path(tempfile.mkdtemp(prefix="judge-", dir=log_root))
        (trace_dir / "request.json").write_text(
            json.dumps({"prompt": prompt, "schema": schema}, indent=2), encoding="utf-8"
        )
        # Stream to disk before RewardKit parses stdout, including on failure
        # or timeout. Forward argv literally and preserve the CLI's exit code.
        return [
            "bash",
            "-c",
            'trace_dir=$1; shift\n'
            '"$@" 2> >(tee "$trace_dir/stderr.log" >&2) | tee "$trace_dir/events.jsonl"\n'
            'rc=${PIPESTATUS[0]}\n'
            'wait\n'
            'exit "$rc"',
            "opencode-judge",
            str(trace_dir),
            "env",
            f"XDG_DATA_HOME={trace_dir / 'data'}",
            "opencode",
            "run",
            "--format=json",
            "--thinking",
            "--dangerously-skip-permissions",
            prompt,
        ]

    def model_args(self, model):
        return [f"--model={model}"]

    def parse_output(self, raw):
        texts = []
        for line in raw.splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                continue
            if event.get("type") == "text":
                text = event.get("part", {}).get("text", "")
                if text:
                    texts.append(text)
        return texts[-1] if texts else raw


register_agent(OpenCodeCLI)
