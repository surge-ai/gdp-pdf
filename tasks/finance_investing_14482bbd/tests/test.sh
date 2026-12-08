#!/bin/bash
export LITELLM_DROP_PARAMS=true

# One public Gemini key variable for the agent and judge. OpenCode expects
# its native name internally; keep existing native-only configurations working.
if [ -n "${GEMINI_API_KEY:-}" ]; then
    export GOOGLE_GENERATIVE_AI_API_KEY="$GEMINI_API_KEY"
fi

# Pinned: rewardkit 0.2.0 rewrote the agent-judge API (sync AgentCLI ->
# async AgentBackend), which rewardkit_opencode_agent.py targets at 0.1.x.
pip install --quiet 'harbor-rewardkit[all]==0.1.7'

# Run rewardkit against a copy of /tests (which may be mounted read-only).
WORK_DIR=$(mktemp -d)
cp -a /tests/. "$WORK_DIR/"

# Retry transient judge-call failures (rewardkit itself only retries schema
# mismatches) and cap concurrency: individual-mode judging resends the full
# workspace per criterion, which can exceed per-minute input-token quotas.
# -P keeps the cwd (the agent's workspace) off sys.path, so agent-created
# files like inspect.py can't shadow stdlib modules and crash the grader.
python3 -P -c "
import os
import sys
import litellm
litellm.num_retries = 4
from rewardkit.__main__ import main
mcl = os.environ.get('REWARDKIT_MAX_CONCURRENT_LLM', '4')
sys.argv = ['rewardkit', sys.argv[1], '--max-concurrent-llm', mcl]
main()
" "$WORK_DIR"
