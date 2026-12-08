"""Bundle agent-harness into the built wheel so it installs with no OpenHands
dependencies on the Harbor host. Editable installs keep using the checkout."""

from __future__ import annotations

from typing import Any

from hatchling.builders.hooks.plugin.interface import BuildHookInterface


class CustomBuildHook(BuildHookInterface):
    def initialize(self, version: str, build_data: dict[str, Any]) -> None:
        if version == "editable":
            return
        build_data["force_include"].update({
            "../agent-harness/src/agent_harness": "agent_harness",
            "../agent-harness/pyproject.toml": "harbor_agents/runner_project/pyproject.toml",
            "../agent-harness/uv.lock": "harbor_agents/runner_project/uv.lock",
        })
