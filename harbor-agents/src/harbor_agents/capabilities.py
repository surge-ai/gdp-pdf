try:
    from harbor.agents.capabilities import AgentCapabilities
except ImportError:  # Harbor 0.22 has no capabilities
    AGENT_CAPABILITIES = None
else:
    # Declare only the fields this Harbor version defines; AgentCapabilities forbids unknown ones.
    # reasoning_effort (Harbor 0.25+): runs pass agent.kwargs.reasoning_effort, which Harbor rejects otherwise.
    AGENT_CAPABILITIES = AgentCapabilities(
        **{name: True for name in ("reasoning_effort",) if name in AgentCapabilities.model_fields}
    )
