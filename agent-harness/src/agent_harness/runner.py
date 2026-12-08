"""Run GDP.pdf trials with the OpenHands SDK.

Every run includes local terminal, file-editor, and task-tracker tools.
Setting ``mcpUrl`` adds tools from an MCP server. Local tools operate in
``workspaceDir``. The SDK's default finish and think tools are disabled;
the agent ends its turn with a plain message.

Contract:
- argv[1] = config JSON path; argv[2] = trajectory JSON output path (a
  dedicated file — stdout carries the SDK's human-readable transcript).
- The trajectory is an ATIF document (harbor's Agent Trajectory Interchange
  Format): the full step record lives in ``steps``, and the harness's run
  verdict (``TrajectoryExtras``) lives under ATIF's ``extra`` field.
- Exits 0 even when the loop errored; the error is recorded in the
  summary's ``stopped_reason``/``error_message`` for the host to act on.
"""

from __future__ import annotations

import json
import os
import sys
from importlib.metadata import PackageNotFoundError, version as _pkg_version
from pathlib import Path
from typing import Any, Literal, NotRequired, Required, TypedDict, cast

# Use the model registry bundled with the pinned LiteLLM. By default LiteLLM
# downloads the latest registry when it is imported, so a model's capabilities
# (vision, output cap, reasoning) would depend on whether the sandbox can reach
# GitHub. The task allowlists block it; local and open-network runs do not.
# Set what the registry gets wrong with --ak capability_overrides.
os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")

from openhands.sdk import (
    LLM,
    Agent,
    AgentContext,
    Conversation,
    ConversationExecutionStatus,
    Event,
    LLMSummarizingCondenser,
    MessageEvent,
    Tool,
)
from openhands.sdk.event import AgentErrorEvent, SystemPromptEvent
from openhands.sdk.event.conversation_error import ConversationErrorEvent
from openhands.sdk.llm.message import content_to_str

# Importing a tool module registers it, so Tool(name=...) can resolve it.
from openhands.tools.file_editor import FileEditorTool
from openhands.tools.task_tracker import TaskTrackerTool
from openhands.tools.terminal import TerminalTool

from agent_harness.atif import build_trajectory, events_to_steps
from agent_harness.openhands_patches import (
    allow_reasoning_replay,
    configure_condenser_transport,
    hide_credentials_from_tools,
    install_model_capabilities,
    install_anthropic_image_cap,
    install_anthropic_thinking_fix,
    install_condensation_thinking_strip,
    install_gemini_truncation_finish_reason,
    install_gemini_thinking_fix,
    install_mistral_chat,
    install_responses_replay,
    install_responses_tool_output_fix,
    is_mistral_model,
    persist_large_tool_outputs,
)

AGENT_ID = "openhands_sdk"
MCP_SERVER_NAME = "gdp_pdf"
# Provider prefixes LiteLLM spells differently. Harbor names the Gemini API
# provider google/; LiteLLM's prefix for it is gemini/.
PROVIDER_ALIASES = {"google": "gemini"}
# Prefixes LiteLLM calls natively. Any other prefix (e.g. xai/)
# goes through LiteLLM's OpenAI client at the provider's OpenAI-compatible
# endpoint, from the <PREFIX>_API_BASE or <PREFIX>_BASE_URL the host sets.
NATIVE_PROVIDERS = ("openai", "anthropic", "gemini")
DEFAULT_PROVIDER_BASES = {"xai": "https://api.x.ai/v1"}
MCP_TOOL_TIMEOUT = 300
LLM_TIMEOUT = 600
WORKSPACE_DIR = "/tmp/openhands_workspace"
STATE_DIR = "/tmp/openhands_state"
DEFAULT_REASONING_SUMMARY = "auto"
ENVIRONMENT_CONTEXT_PATH = Path(__file__).with_name("environment_context.md")


class RunConfig(TypedDict, total=False):
    """Config JSON consumed by ``run()`` (argv[1] of the CLI contract)."""

    model: Required[str]
    """litellm model string, e.g. ``openai/gpt-5``."""

    instruction: Required[str]
    """Task prompt, sent as the first user message."""

    maxTurns: Required[int]
    """Hard cap on agent turns, where a turn is one LLM call and the tool
    calls it issues (SDK ``max_iteration_per_run``)."""

    systemPrompt: str
    """Replaces the SDK's base system prompt; environment context is appended."""

    environmentInventory: bool
    """Append the checked-in environment_context.md. Defaults to True."""

    mcpUrl: str
    """Optional MCP server URL. Adds server tools to the local toolset."""

    workspaceDir: str
    """Agent working directory. Defaults to ``WORKSPACE_DIR``."""

    logDir: str
    """Parent directory for completion logs when logging is enabled.
    Logs are written to its ``completions/`` subdirectory.
    Defaults to the ``WORKSPACE_DIR`` constant."""

    llmKwargs: dict[str, Any]
    """Forwarded to the SDK ``LLM`` constructor, except the intercepted
    keys ``reasoning_effort``, ``reasoning_summary``, ``thought_display``,
    and ``log_completions`` (see ``_resolve_llm_kwargs``)."""


StoppedReason = Literal["end_turn", "max_turns", "stuck", "error"]


class TrajectoryExtras(TypedDict):
    """Harness verdict embedded at the ATIF trajectory's ``extra`` field:
    only what cannot be derived from the rest of the document. (Token/cost
    totals live in ``final_metrics``; model and agent identity in ``agent``;
    tool calls are countable from ``steps``.) Every key is always present;
    hosts should branch on ``stopped_reason`` rather than the exit code
    (the process exits 0 even when the run errored)."""

    final_output: str
    """The agent's final answer: the last agent message. Empty if the
    agent never responded."""

    stopped_reason: StoppedReason
    error_message: str | None

    n_agent_errors: int
    """Agent error events, which the step record omits."""

    reasoning_tokens: int | float | None
    """Summed across agent and condenser LLMs; ``final_metrics`` has no
    slot for reasoning tokens. ``None`` means unknown."""

    reasoning_config: NotRequired[dict[str, Any]]
    llm_calls: NotRequired[dict[str, Any]]


def _validate_config(config: dict[str, Any]) -> RunConfig:
    """Check the required ``RunConfig`` keys, failing with a clear message
    instead of a bare ``KeyError`` mid-run."""
    missing = [key for key in ("model", "instruction", "maxTurns") if key not in config]
    if missing:
        raise ValueError(f"config is missing required key(s): {', '.join(missing)}")
    return cast(RunConfig, config)


def _log(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


def _agent_prompt_kwargs(config: RunConfig) -> dict[str, Any]:
    kwargs: dict[str, Any] = {}
    if config.get("systemPrompt"):
        kwargs["system_prompt"] = config["systemPrompt"]
    if config.get("environmentInventory", True):
        kwargs["agent_context"] = AgentContext(
            system_message_suffix=ENVIRONMENT_CONTEXT_PATH.read_text(encoding="utf-8"),
        )
    return kwargs


def _recorded_system_prompt(events: list[Event], fallback: str) -> str:
    # static_system_message omits AgentContext, including the environment
    # suffix. Record the actual initial SDK message (base + dynamic context).
    for event in events:
        if isinstance(event, SystemPromptEvent):
            return "\n\n".join(content_to_str(event.to_llm_message().content))
    return fallback


def _configure_reasoning(llm: Any, routing_model: str, effort: str | None,
                         summary: str | None) -> None:
    """Send the reasoning settings in the form each route accepts.

    Native Anthropic and Gemini ids take litellm's reasoning_effort param,
    which litellm translates per provider (Gemini: thinkingConfig.thinkingLevel).
    Responses requests take a reasoning object. OpenAI-compatible Chat routes
    take a top-level reasoning_effort in the request body: the SDK drops the
    native param for ids missing from litellm's registry, and some providers
    (Mistral: 422 extra_forbidden) reject the reasoning object.
    """
    responses = llm.uses_responses_api()
    reasoning: dict[str, str] = {}
    if effort == "none" and not is_mistral_model(routing_model):
        # Drop the param entirely (the SDK defaults reasoning models to
        # "high"); some proxies reject any reasoning_effort alongside tools.
        # Mistral takes an explicit "none", sent below.
        llm.reasoning_effort = None
    elif effort is not None:
        # Bare prefixes (claude-, gemini-) cover ids passed without a
        # provider prefix, which litellm resolves via its registry.
        if routing_model.startswith(("anthropic/", "claude-", "gemini/", "gemini-")):
            llm.reasoning_effort = effort
        elif responses:
            reasoning["effort"] = effort
        else:
            llm.reasoning_effort = None
            llm.litellm_extra_body = {**llm.litellm_extra_body, "reasoning_effort": effort}
    # Summaries are a Responses-API feature; Chat requests reject them.
    if summary is not None and responses:
        reasoning["summary"] = summary
    if reasoning:
        llm.litellm_extra_body = {
            **llm.litellm_extra_body,
            "reasoning": {**reasoning, **llm.litellm_extra_body.get("reasoning", {})},
        }


def _resolve_llm_kwargs(
    config: RunConfig,
) -> tuple[dict[str, Any], str | None, str | None]:
    """Split LLM kwargs into ``(constructor_kwargs, reasoning_effort,
    reasoning_summary)``. Summary visibility is independent of effort;
    ``reasoning_summary=none`` disables the default summary request.
    """
    llm_kwargs = dict(config.get("llmKwargs") or {})
    attempts = os.environ.get("SURGE_LLM_REQUEST_ATTEMPTS")
    if attempts is not None:
        count = int(attempts)
        if count < 1:
            raise ValueError("SURGE_LLM_REQUEST_ATTEMPTS must be positive")
        # The pinned SDK calls this num_retries, but counts total attempts.
        llm_kwargs["num_retries"] = count

    effort = llm_kwargs.pop("reasoning_effort", None)
    if effort is not None:
        effort = str(effort).strip().lower() or None

    summary = llm_kwargs.pop("reasoning_summary", DEFAULT_REASONING_SUMMARY)
    if summary is not None:
        summary = str(summary).strip().lower() or None
        if summary in ("none", "off"):
            summary = None

    # thought_display (MAI endpoints) is a request-body param, not an LLM
    # constructor kwarg; route it through litellm_extra_body.
    thought_display = llm_kwargs.pop("thought_display", None)
    if thought_display:
        llm_kwargs["litellm_extra_body"] = {
            **llm_kwargs.get("litellm_extra_body", {}),
            "thought_display": str(thought_display),
        }

    return llm_kwargs, effort, summary


def _openai_compatible_endpoint(provider: str) -> tuple[str | None, str | None]:
    """``(base_url, api_key)`` for a provider LiteLLM doesn't call natively, from
    the host's ``<PREFIX>_API_BASE``/``<PREFIX>_BASE_URL`` and ``<PREFIX>_API_KEY``."""
    prefix = provider.upper().replace("-", "_")
    base_url = (os.environ.get(f"{prefix}_API_BASE") or os.environ.get(f"{prefix}_BASE_URL")
                or DEFAULT_PROVIDER_BASES.get(provider))
    return base_url, os.environ.get(f"{prefix}_API_KEY")


def _capture_completions(llm: LLM, calls: dict[str, Any]) -> None:
    def record(filename: str, data: str) -> None:
        if llm.log_completions:
            path = Path(llm.log_completions_folder) / filename
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(data, encoding="utf-8")
        response = json.loads(data).get("response")
        if not response or not response.get("id"):
            return
        usage = response.get("usage") or {}
        details = usage.get("output_tokens_details") or usage.get("completion_tokens_details") or {}
        call = {"usage_id": llm.usage_id, "reasoning_tokens": details.get("reasoning_tokens")}
        if choices := response.get("choices"):
            call["finish_reason"] = choices[0].get("finish_reason")
        else:
            call["status"] = response.get("status")
            call["incomplete_details"] = response.get("incomplete_details")
        calls[response["id"]] = call

    llm.telemetry.set_log_completions_callback(record)
    llm.telemetry.log_enabled = True


def _usage(*llms: Any) -> dict[str, int | float | None]:
    """Sum token/cost totals across LLMs (agent + condenser), tolerant of
    metrics-API drift: fields stay ``None`` rather than crashing the trial."""
    input_tokens = output_tokens = reasoning_tokens = cache_tokens = None
    cost: float | None = None

    def _accumulate(current: int | float | None, value: Any) -> int | float | None:
        if not isinstance(value, (int, float)):
            return current
        return value if current is None else current + value

    for llm in llms:
        metrics = getattr(llm, "metrics", None)
        if metrics is None:
            continue
        cost = _accumulate(cost, getattr(metrics, "accumulated_cost", None))
        token_usage = getattr(metrics, "accumulated_token_usage", None)
        if token_usage is None:
            continue
        input_tokens = _accumulate(input_tokens, getattr(token_usage, "prompt_tokens", None))
        output_tokens = _accumulate(output_tokens, getattr(token_usage, "completion_tokens", None))
        reasoning_tokens = _accumulate(
            reasoning_tokens, getattr(token_usage, "reasoning_tokens", None)
        )
        cache_tokens = _accumulate(cache_tokens, getattr(token_usage, "cache_read_tokens", None))

    return {
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "reasoning_tokens": reasoning_tokens,
        "cache_tokens": cache_tokens,
        # accumulated_cost is 0.0 when litellm has no pricing for the model
        # (e.g. an aliased model behind a proxy); treat that as "unknown" so
        # downstream cost reporting can fall back to provider dashboards.
        "cost_usd": cost if cost else None,
    }


def _mcp_config(mcp_url: str | None) -> dict[str, Any]:
    """Agent ``mcp_config`` for the task's proxy, empty when proxy-less.

    SDK >= 1.43 takes server-name -> MCPServer directly; the old
    ``{"mcpServers": {...}}`` wrapper is rejected with extra_forbidden.
    """
    if not mcp_url:
        return {}
    return {
        MCP_SERVER_NAME: {
            "url": mcp_url,
            "timeout": MCP_TOOL_TIMEOUT,
        }
    }


def _stopped_reason(saw_error: bool, status_val: Any, hit_max_turns: bool) -> StoppedReason:
    """Map the conversation's end state to the trajectory's stopped_reason."""
    if saw_error:
        # Raised exceptions take precedence over turn exhaustion.
        return "error"
    if status_val == ConversationExecutionStatus.ERROR.value and not hit_max_turns:
        return "error"
    if status_val == ConversationExecutionStatus.STUCK.value:
        return "stuck"
    if status_val == ConversationExecutionStatus.FINISHED.value:
        return "end_turn"
    return "max_turns" if hit_max_turns else "error"


def _agent_version() -> str:
    try:
        return _pkg_version("agent-harness")
    except PackageNotFoundError:
        return "unknown"


def _atif_document(
    extras: TrajectoryExtras,
    model: str | None,
    usage: dict[str, int | float | None] | None = None,
    events: Any = (),
    system_prompt: str | None = None,
    tool_definitions: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Assemble the ATIF trajectory written to argv[2]: the step record from
    the SDK events plus the harness verdict under ``extra``."""
    usage = usage or {}
    return build_trajectory(
        events_to_steps(events, model_name=model or ""),
        {
            # None (metrics API unavailable) passes through and is omitted
            # from final_metrics, keeping "unknown" distinct from a real 0.
            "prompt_tokens": usage.get("input_tokens"),
            "completion_tokens": usage.get("output_tokens"),
            "cached_tokens": usage.get("cache_tokens"),
            "cost_usd": usage.get("cost_usd"),
        },
        agent_name=AGENT_ID,
        agent_version=_agent_version(),
        model_name=model,
        system_prompt=system_prompt,
        tool_definitions=tool_definitions,
        extra=dict(extras),
    )


def _discard_token(*_args: Any, **_kwargs: Any) -> None:
    """No-op token callback: the SDK streams only when one is set."""


def run(raw_config: dict[str, Any]) -> dict[str, Any]:
    config = _validate_config(raw_config)
    install_responses_replay()
    install_responses_tool_output_fix()
    install_model_capabilities()
    install_anthropic_image_cap()
    install_anthropic_thinking_fix()
    install_gemini_thinking_fix()
    install_gemini_truncation_finish_reason()
    hide_credentials_from_tools()

    provider, sep, name = config["model"].partition("/")
    litellm_model = PROVIDER_ALIASES.get(provider, provider) + sep + name
    llm_kwargs, reasoning_effort, reasoning_summary = _resolve_llm_kwargs(config)
    if sep and PROVIDER_ALIASES.get(provider, provider) not in NATIVE_PROVIDERS:
        base_url, api_key = _openai_compatible_endpoint(provider)
        if base_url:
            # LiteLLM lacks clients for some provider prefixes, and its xAI client
            # rejects the Responses `instructions` param. These APIs are
            # OpenAI-compatible, so call them with the OpenAI client.
            litellm_model = "openai/" + name
            llm_kwargs.setdefault("base_url", base_url)
            if api_key:
                llm_kwargs.setdefault("api_key", api_key)
    routing_model = str(llm_kwargs.get("model_canonical_name") or litellm_model)
    if (llm_kwargs.get("api_mode") == "responses"
            and litellm_model.startswith(("anthropic/", "claude-", "gemini/", "gemini-"))):
        # LiteLLM's Responses bridge forwards extra_body and the reasoning object
        # raw to the native Anthropic and Gemini APIs, which reject both.
        _log(f"api_mode=responses is not supported for {litellm_model}; using chat")
        llm_kwargs["api_mode"] = "chat"
    if litellm_model.startswith(("gemini/", "gemini-")):
        # Non-streaming replies cap at 32,768 tokens.
        llm_kwargs.setdefault("stream", True)
    if litellm_model.startswith(("anthropic/", "claude-")):
        install_condensation_thinking_strip()
    # --ak send_reasoning_content=true: replay earlier turns' reasoning for a
    # model the SDK's list and REASONING_REPLAY_MODELS don't cover.
    if llm_kwargs.pop("send_reasoning_content", False):
        allow_reasoning_replay(routing_model)

    # Opt-in per-call request logging (--ak log_completions=true), written to
    # the trial's log dir so it's downloaded with the trial.
    if llm_kwargs.pop("log_completions", False):
        log_root = config.get("logDir") or WORKSPACE_DIR
        llm_kwargs["log_completions"] = True
        llm_kwargs["log_completions_folder"] = os.path.join(log_root, "completions")
        _log(f"completion logging enabled -> {llm_kwargs['log_completions_folder']}")

    def _make_llm(usage_id: str, **overrides: Any) -> Any:
        return LLM(
            usage_id=usage_id,
            model=litellm_model,
            timeout=LLM_TIMEOUT,
            **{**llm_kwargs, **overrides},
        )

    llm = _make_llm("agent")
    # The summarizer passes no token callback.
    condenser_llm = _make_llm("condenser", stream=False)

    if is_mistral_model(routing_model):
        install_mistral_chat()
        if llm.uses_responses_api():
            raise ValueError("Mistral reasoning requires Chat Completions")
    for _llm in (llm, condenser_llm):
        _configure_reasoning(_llm, routing_model, reasoning_effort, reasoning_summary)

    for _llm in (llm, condenser_llm):
        body = _llm.litellm_extra_body
        if litellm_model.startswith(("anthropic/", "claude-")):
            # Only the display option is set here. litellm picks the thinking
            # type per model (adaptive, or enabled + budget_tokens for older
            # ids); the native-Anthropic patch merges this onto its block.
            thinking = body.setdefault("thinking", {})
            if thinking.get("type") != "disabled":
                thinking.setdefault("display", "summarized" if reasoning_summary else "omitted")
        elif litellm_model.startswith(("gemini/", "gemini-")):
            thinking = body.setdefault("generationConfig", {}).setdefault("thinkingConfig", {})
            thinking.setdefault("includeThoughts", reasoning_summary is not None)
            # Forward only an explicitly configured effort: the SDK drops
            # reasoning_effort for ids missing from litellm's registry, while
            # its implicit default must leave the provider default alone. For
            # registered ids, litellm's own mapping is kept by the merge patch.
            if (reasoning_effort not in (None, "none")
                    and not {"thinkingLevel", "thinkingBudget"} & thinking.keys()):
                thinking["thinkingLevel"] = reasoning_effort

    llm_calls: dict[str, Any] = {}
    for _llm in (llm, condenser_llm):
        _capture_completions(_llm, llm_calls)
    configure_condenser_transport(condenser_llm)

    mcp_url = config.get("mcpUrl")
    workspace_dir = config.get("workspaceDir") or WORKSPACE_DIR
    tools = [
        Tool(name=TerminalTool.name),
        Tool(name=FileEditorTool.name),
        Tool(name=TaskTrackerTool.name),
    ]
    mcp_config = _mcp_config(mcp_url)

    agent_kwargs = _agent_prompt_kwargs(config)
    agent = Agent(
        llm=llm,
        tools=tools,
        mcp_config=mcp_config,
        # Disable the default finish and think tools. Final answers arrive
        # as ordinary messages, which the callback captures below.
        include_default_tools=[],
        condenser=LLMSummarizingCondenser(llm=condenser_llm),
        **agent_kwargs,
    )

    hit_max_turns = False
    n_agent_errors = 0
    final_output = ""
    error_message: str | None = None

    def callback(event: Event) -> None:
        nonlocal hit_max_turns, n_agent_errors, final_output, error_message
        if isinstance(event, ConversationErrorEvent):
            hit_max_turns = event.code == "MaxIterationsReached"
        elif isinstance(event, AgentErrorEvent):
            n_agent_errors += 1
            error_message = getattr(event, "error", None) or str(event)
        elif isinstance(event, MessageEvent) and event.source == "agent":
            text = "".join(content_to_str(event.to_llm_message().content))
            if text:
                final_output = text

    conversation = Conversation(
        agent=agent,
        callbacks=[callback],
        token_callbacks=[_discard_token] if llm.stream else None,
        workspace=workspace_dir,
        persistence_dir=STATE_DIR,
        max_iteration_per_run=int(config["maxTurns"]),
    )
    observation_dir = conversation.state.env_observation_persistence_dir
    assert observation_dir is not None
    persist_large_tool_outputs(observation_dir)

    saw_error = False
    try:
        conversation.send_message(config["instruction"])
        conversation.run()
    except Exception as e:  # provider/transport/loop failure
        saw_error = True
        error_message = error_message or str(e)
        _log(f"OpenHands conversation.run() raised: {e}")

    status = getattr(conversation.state, "execution_status", None)
    status_val = getattr(status, "value", status)
    stopped_reason = _stopped_reason(saw_error, status_val, hit_max_turns)

    usage = _usage(llm, condenser_llm)

    extras = TrajectoryExtras(
        final_output=final_output,
        stopped_reason=stopped_reason,
        error_message=error_message,
        n_agent_errors=n_agent_errors,
        reasoning_tokens=usage["reasoning_tokens"],
    )

    extras["reasoning_config"] = {
        "api_mode": "responses" if llm.uses_responses_api() else "chat",
        "stream": bool(llm.stream),
        # Chat routes carry the effort in the request body (see _configure_reasoning).
        "reasoning_effort": llm.reasoning_effort or llm.litellm_extra_body.get("reasoning_effort"),
        "reasoning": llm.litellm_extra_body.get("reasoning"),
        "thinking": llm.litellm_extra_body.get("thinking"),
        "thinkingConfig": llm.litellm_extra_body.get("generationConfig", {}).get("thinkingConfig"),
    }
    extras["llm_calls"] = llm_calls

    # Step record for the ATIF document; the summary is authoritative, so
    # extraction failures degrade the record rather than the trial.
    system_prompt: str | None = None
    tool_definitions: list[dict[str, Any]] | None = None
    events = list(conversation.state.events)
    try:
        system_prompt = _recorded_system_prompt(events, agent.static_system_message)
    except Exception as e:
        _log(f"could not extract system prompt: {e}")
    try:
        tool_definitions = [
            tool.to_openai_tool() for tool in agent.tools_map.values()
        ]
    except Exception as e:
        _log(f"could not extract tool definitions: {e}")
    return _atif_document(
        extras, litellm_model, usage, events, system_prompt, tool_definitions
    )


def main() -> None:
    if len(sys.argv) != 3:
        _log("usage: runner.py <config.json> <output.json>")
        sys.exit(2)

    config_path, output_path = sys.argv[1], sys.argv[2]
    with open(config_path) as f:
        config = json.load(f)
    try:
        result = run(config)
    except Exception as e:
        # Hard failure before/around the loop — still emit a trajectory so
        # the host sees an errored trial rather than a crash.
        result = _atif_document(
            TrajectoryExtras(
                final_output="",
                stopped_reason="error",
                error_message=str(e),
                n_agent_errors=0,
                reasoning_tokens=None,
            ),
            config.get("model"),
        )

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(result, f, indent=2)
    extras = result.get("extra") or {}
    _log(
        f"wrote trajectory to {output_path} "
        f"(stopped_reason={extras.get('stopped_reason')}, "
        f"n_steps={len(result.get('steps') or [])})"
    )


if __name__ == "__main__":
    main()
