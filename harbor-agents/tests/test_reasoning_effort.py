"""Harbor 0.25 rejects agent.kwargs.reasoning_effort unless the agent declares
``AgentCapabilities(reasoning_effort=True)``."""

import pytest

from harbor_agents.agents import HarborInstalledAgent

capabilities = pytest.importorskip("harbor.agents.capabilities")
pytestmark = pytest.mark.skipif(
    "reasoning_effort" not in capabilities.AgentCapabilities.model_fields,
    reason="Harbor before 0.25 has no shared reasoning_effort option",
)


def test_harbor_accepts_the_reasoning_effort_runs_pass():
    HarborInstalledAgent.preflight(
        kwargs={"api_mode": "responses", "reasoning_effort": "xhigh", "environment_inventory": False}
    )
