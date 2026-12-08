"""Runner contracts that exercise the pinned OpenHands SDK (offline).

These import the SDK, so they pin the runner's assumptions about its API:
the MCP config schema, the conversation status values behind stopped_reason,
and persistence of clipped tool output.
"""

import os

import pytest

os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")

from openhands.sdk import ConversationExecutionStatus  # noqa: E402
from openhands.sdk.event.conversation_error import ConversationErrorEvent  # noqa: E402
from openhands.sdk.llm.message import Message  # noqa: E402
from openhands.sdk.mcp.config import MCPServer  # noqa: E402

from agent_harness import LLM_CREDENTIAL_ENV_VARS  # noqa: E402
from agent_harness.openhands_patches import (  # noqa: E402
    hide_credentials_from_tools,
    persist_large_tool_outputs,
)
from agent_harness.runner import (  # noqa: E402
    ENVIRONMENT_CONTEXT_PATH,
    _agent_prompt_kwargs,
    _mcp_config,
    _recorded_system_prompt,
    _stopped_reason,
)


@pytest.mark.parametrize("custom_prompt", [None, "Custom base prompt."])
def test_environment_context_reaches_model_and_trajectory(monkeypatch, tmp_path, custom_prompt):
    from openhands.sdk import LLM, Agent, Conversation
    from openhands.sdk.event import SystemPromptEvent

    suffix = ENVIRONMENT_CONTEXT_PATH.read_text(encoding="utf-8")
    monkeypatch.setattr(Agent, "step", lambda *args, **kwargs: None)
    config = {"systemPrompt": custom_prompt} if custom_prompt else {}
    llm = LLM(usage_id="test", model="openai/gpt-5")
    agent = Agent(
        llm=llm, tools=[], include_default_tools=[],
        **_agent_prompt_kwargs(config),
    )
    default_base = Agent(llm=llm, tools=[]).static_system_message
    assert agent.static_system_message == (custom_prompt or default_base)
    assert not agent.agent_context.load_public_skills
    assert not agent.agent_context.load_project_skills
    events = []
    conversation = Conversation(
        agent=agent, workspace=str(tmp_path), persistence_dir=str(tmp_path / "state"),
        callbacks=[events.append], max_iteration_per_run=1,
    )
    conversation.send_message("test")
    conversation.run()
    system_event = next(event for event in events if isinstance(event, SystemPromptEvent))
    message = system_event.to_llm_message()
    assert suffix in message.content[-1].text
    recorded = _recorded_system_prompt(events, agent.static_system_message)
    assert recorded.startswith(custom_prompt or default_base)
    assert suffix in recorded


def test_environment_inventory_can_be_disabled_for_baseline(monkeypatch, tmp_path):
    monkeypatch.setattr("agent_harness.runner.ENVIRONMENT_CONTEXT_PATH", tmp_path / "missing.md")
    assert _agent_prompt_kwargs({"environmentInventory": False}) == {}


def test_default_tools_can_be_disabled():
    # The runner passes include_default_tools=[] to drop the SDK's finish
    # and think tools. Pin both sides: the SDK still injects exactly those
    # two by default (so we know what we're opting out of), and an empty
    # list is honored.
    from openhands.sdk import LLM, Agent

    llm = LLM(usage_id="test", model="openai/gpt-5")
    assert Agent(llm=llm, tools=[], mcp_config={}).include_default_tools == [
        "FinishTool",
        "ThinkTool",
    ]
    agent = Agent(llm=llm, tools=[], mcp_config={}, include_default_tools=[])
    assert agent.include_default_tools == []


def test_mcp_config_validates_against_sdk_schema():
    # Regression: the pre-1.43 {"mcpServers": {...}} wrapper shape fails this
    # with extra_forbidden, killing every MCP task at agent construction.
    cfg = _mcp_config("http://localhost:8000/mcp")
    for name, server in cfg.items():
        validated = MCPServer.model_validate(server)
        assert validated.url == "http://localhost:8000/mcp"
        assert validated.timeout == 300


class TestStoppedReason:
    def _status(self, status):
        return status.value

    def test_run_exception_is_error_even_after_max_turns(self):
        status = self._status(ConversationExecutionStatus.ERROR)
        assert _stopped_reason(True, status, hit_max_turns=True) == "error"

    def test_error_status_without_max_turns_is_error(self):
        status = self._status(ConversationExecutionStatus.ERROR)
        assert _stopped_reason(False, status, hit_max_turns=False) == "error"

    def test_max_turns_is_not_a_trial_error(self):
        status = self._status(ConversationExecutionStatus.ERROR)
        assert _stopped_reason(False, status, hit_max_turns=True) == "max_turns"

    def test_stuck(self):
        status = self._status(ConversationExecutionStatus.STUCK)
        assert _stopped_reason(False, status, hit_max_turns=False) == "stuck"

    def test_finished_is_end_turn(self):
        status = self._status(ConversationExecutionStatus.FINISHED)
        assert _stopped_reason(False, status, hit_max_turns=False) == "end_turn"

    def test_unknown_status_is_not_assumed_to_be_max_turns(self):
        assert _stopped_reason(False, None, hit_max_turns=False) == "error"


def test_sdk_iteration_limit_emits_expected_code(monkeypatch, tmp_path):
    from openhands.sdk import LLM, Agent, Conversation

    # Exercise the SDK limit without LLM requests or tool execution.
    monkeypatch.setattr(Agent, "step", lambda *args, **kwargs: None)
    events = []
    conversation = Conversation(
        agent=Agent(
            llm=LLM(usage_id="test", model="openai/gpt-5"),
            tools=[], include_default_tools=[],
        ),
        workspace=str(tmp_path),
        persistence_dir=str(tmp_path / "state"),
        callbacks=[events.append],
        max_iteration_per_run=1,
    )
    conversation.send_message("test")
    conversation.run()
    errors = [event for event in events if isinstance(event, ConversationErrorEvent)]
    assert conversation.state.execution_status == ConversationExecutionStatus.ERROR
    assert errors[-1].code == "MaxIterationsReached"


def test_large_tool_output_is_saved_before_clipping(tmp_path):
    import openhands.sdk.llm.message as message_mod

    original = Message._maybe_truncate_tool_text
    try:
        persist_large_tool_outputs(str(tmp_path))
        text = "x" * (message_mod.DEFAULT_TEXT_CONTENT_LIMIT + 1)
        message = Message(role="tool", content=[], tool_call_id="call_fixture")
        clipped = message._maybe_truncate_tool_text(text)
    finally:
        Message._maybe_truncate_tool_text = original

    files = list(tmp_path.iterdir())
    assert len(clipped) == message_mod.DEFAULT_TEXT_CONTENT_LIMIT
    assert "complete output has been saved" in clipped
    assert len(files) == 1
    assert files[0].read_text() == text


def test_forwarded_credentials_are_hidden_from_tool_processes(monkeypatch):
    import openhands.sdk.utils.command as command_mod
    from openhands.tools.terminal.env import build_terminal_env

    for name in LLM_CREDENTIAL_ENV_VARS:
        monkeypatch.setenv(name, f"secret-{name}")
    monkeypatch.setenv("TASK_SETTING", "keep")
    monkeypatch.setenv("UNLISTED_PROVIDER_API_KEY", "secret-unlisted")
    monkeypatch.setattr(command_mod, "_SENSITIVE_ENV_VARS", command_mod._SENSITIVE_ENV_VARS)
    assert build_terminal_env()["OPENAI_API_KEY"] == "secret-OPENAI_API_KEY"

    hide_credentials_from_tools()
    hide_credentials_from_tools()

    tool_env = build_terminal_env()
    for name in LLM_CREDENTIAL_ENV_VARS:
        assert name not in tool_env
        assert os.environ[name] == f"secret-{name}"
    assert "UNLISTED_PROVIDER_API_KEY" not in tool_env
    assert tool_env["TASK_SETTING"] == "keep"
    assert "SESSION_API_KEY" in command_mod._SENSITIVE_ENV_VARS


@pytest.mark.parametrize("model,options,endpoint,expected", [
    ("openai/gpt-6-astra", {"api_mode": "responses"},
        "/responses", {"reasoning": {"effort": "low", "summary": "auto"}}),
    ("openai/gpt-6-astra", {"api_mode": "responses", "reasoning_summary": "none"},
        "/responses", {"reasoning": {"effort": "low"}}),
    ("openai/gpt-6-astra", {"api_mode": "responses", "reasoning_effort": None},
        "/responses", {"reasoning": {"summary": "auto"}}),
    ("openai/gpt-6-astra", {"api_mode": "responses", "litellm_extra_body": {"reasoning": {"summary": "detailed"}}},
        "/responses", {"reasoning": {"effort": "low", "summary": "detailed"}}),
    ("anthropic/claude-opus-5-5", {}, "/messages", {
        "thinking": {"type": "adaptive", "display": "summarized"}, "output_config": {"effort": "low"}}),
    ("anthropic/claude-opus-4-5", {}, "/messages", {
        "thinking": {"type": "enabled", "budget_tokens": 1024, "display": "summarized"}}),
    ("anthropic/claude-opus-5-5", {"reasoning_effort": "none"}, "/messages", {}),
    # The Responses API bridge cannot reach native Claude or Gemini; they use Chat.
    ("anthropic/claude-opus-5-5", {"api_mode": "responses"}, "/messages", {
        "thinking": {"type": "adaptive", "display": "summarized"}, "output_config": {"effort": "low"}}),
    ("gemini/gemini-3.7-flash", {"api_mode": "responses"},
        ":generateContent", {"generationConfig": {"thinkingConfig": {"includeThoughts": True, "thinkingLevel": "low"}}}),
    ("gemini/gemini-3.8-flash", {"reasoning_effort": None},
        ":generateContent", {"generationConfig": {"thinkingConfig": {"includeThoughts": True}}}),
    ("gemini/gemini-3.7-flash", {"reasoning_effort": None, "model_canonical_name": "gemini/gemini-3.5-flash"},
        ":generateContent", {"generationConfig": {"thinkingConfig": {"includeThoughts": True, "thinkingLevel": "high"}}}),
    ("gemini/gemini-3.7-flash", {"reasoning_summary": "none"},
        ":generateContent", {"generationConfig": {"thinkingConfig": {"includeThoughts": False, "thinkingLevel": "low"}}}),
    ("gemini/gemini-3.8-flash", {"reasoning_effort": "medium", "model_canonical_name": "gemini/gemini-3.7-flash"},
        ":generateContent", {"generationConfig": {"thinkingConfig": {"includeThoughts": True, "thinkingLevel": "medium"}}}),
    # The google/ prefix reaches native Gemini as gemini/.
    ("google/gemini-3.8-flash", {"reasoning_effort": None},
        ":generateContent", {"generationConfig": {"thinkingConfig": {"includeThoughts": True}}}),
    # Mistral rejects the reasoning object (422 extra_forbidden); effort goes top-level.
    ("openai/mistral-large-4", {"reasoning_effort": "high"}, "/chat/completions", {"reasoning_effort": "high"}),
    # OpenAI-compatible Chat routes take a top-level effort, not the reasoning object.
    ("openai/qwen/qwen3.8-max", {"api_mode": "chat"}, "/chat/completions", {"reasoning_effort": "low"}),
    ("openai/qwen/qwen3.8-max", {"api_mode": "chat", "reasoning_effort": "none"}, "/chat/completions", {}),
    ("openai/mistral-large-4", {"reasoning_effort": "none"}, "/chat/completions", {"reasoning_effort": "none"}),
])
def test_reasoning_settings_reach_http_without_changing_effort(monkeypatch, model, options, endpoint, expected):
    import json
    import httpx
    from openhands.sdk.llm import TextContent
    from agent_harness import runner

    class Captured(BaseException):
        pass

    llms = []
    def capture_agent(**kwargs):
        llms.extend([kwargs["llm"], kwargs["condenser"].llm])
        raise Captured

    requests = []
    def capture_http(client, request, **kwargs):
        requests.append((request.url.path, json.loads(request.content)))
        raise Captured

    monkeypatch.setattr(runner, "Agent", capture_agent)
    monkeypatch.setattr(httpx.Client, "send", capture_http)
    for name in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "GEMINI_API_KEY"):
        monkeypatch.setenv(name, "test-key")
    with pytest.raises(Captured):
        runner.run({"model": model, "instruction": "test", "maxTurns": 1,
                    "environmentInventory": False,
                    "llmKwargs": {"reasoning_effort": "low", "num_retries": 0, **options}})
    for llm in llms:
        call = llm.responses if llm.uses_responses_api() else llm.completion
        with pytest.raises(Captured):
            call([Message(role="user", content=[TextContent(text="test")])])
    assert len(requests) == 2
    for path, body in requests:
        assert path.endswith(endpoint)
        for key, value in expected.items():
            actual = body[key]
            if key == "generationConfig":
                actual = {"thinkingConfig": actual["thinkingConfig"]}
            assert actual == value
        assert "extra_body" not in body
        for key in ("reasoning", "thinking", "reasoning_effort"):
            if key not in expected:
                assert key not in body


RESPONSES_XHIGH = {"reasoning": {"effort": "xhigh", "summary": "auto"}}


@pytest.mark.parametrize("model,env,api_mode,url,expected", [
    ("xai/grok-4.7", {"XAI_API_BASE": "https://proxy.test/xai/v1"}, "responses",
        "https://proxy.test/xai/v1/responses", RESPONSES_XHIGH),
    ("xai/grok-4.7", {"XAI_API_BASE": "https://proxy.test/xai/v1"}, "chat",
        "https://proxy.test/xai/v1/chat/completions", {"reasoning_effort": "xhigh"}),
    ("xai/grok-4.7", {}, "responses", "https://api.x.ai/v1/responses", RESPONSES_XHIGH),
    ("deepseek/deepseek-v4.1-flash", {"DEEPSEEK_BASE_URL": "https://proxy.test/deepseek/v1"}, "chat",
        "https://proxy.test/deepseek/v1/chat/completions", {"reasoning_effort": "xhigh"}),
])
def test_other_providers_use_the_openai_client_at_their_endpoint(monkeypatch, model, env, api_mode, url, expected):
    """Provider ids such as xai/grok-4.7: LiteLLM's xAI client rejects the
    Responses `instructions` param, so the runner calls a non-native provider's
    OpenAI-compatible API with the OpenAI client at <PREFIX>_API_BASE/_BASE_URL
    and <PREFIX>_API_KEY."""
    import json
    import httpx
    from openhands.sdk.llm import TextContent
    from agent_harness import runner

    class Captured(BaseException):
        pass

    llms = []
    def capture_agent(**kwargs):
        llms.extend([kwargs["llm"], kwargs["condenser"].llm])
        raise Captured

    requests = []
    def capture_http(client, request, **kwargs):
        requests.append((str(request.url), request.headers["authorization"], json.loads(request.content)))
        raise Captured

    monkeypatch.setattr(runner, "Agent", capture_agent)
    monkeypatch.setattr(httpx.Client, "send", capture_http)
    provider, _, name = model.partition("/")
    prefix = provider.upper()
    for var in ("API_BASE", "BASE_URL"):
        for other in ("XAI", "DEEPSEEK", "OPENAI"):
            monkeypatch.delenv(f"{other}_{var}", raising=False)
    for var, value in {**env, f"{prefix}_API_KEY": "provider-key", "OPENAI_API_KEY": "openai-key"}.items():
        monkeypatch.setenv(var, value)
    with pytest.raises(Captured):
        runner.run({"model": model, "instruction": "test", "maxTurns": 1,
                    "environmentInventory": False,
                    "llmKwargs": {"api_mode": api_mode, "reasoning_effort": "xhigh", "num_retries": 0}})
    messages = [Message(role="system", content=[TextContent(text="system")]),
                Message(role="user", content=[TextContent(text="test")])]
    for llm in llms:
        call = llm.responses if llm.uses_responses_api() else llm.completion
        with pytest.raises(Captured):
            call(messages)
    assert len(requests) == 2
    for request_url, authorization, body in requests:
        assert request_url == url
        assert authorization == "Bearer provider-key"
        assert body["model"] == name
        for key, value in expected.items():
            assert body[key] == value

def test_send_reasoning_content_flag_enables_replay(monkeypatch):
    """--ak send_reasoning_content=true replays reasoning for a model the
    SDK's list and REASONING_REPLAY_MODELS don't cover."""
    from openhands.sdk.llm.utils import model_features
    from agent_harness import runner

    class Captured(BaseException):
        pass

    llms = []
    def capture_agent(**kwargs):
        llms.append(kwargs["llm"])
        raise Captured

    monkeypatch.setattr(model_features, "SEND_REASONING_CONTENT_MODELS", [])
    monkeypatch.setattr(runner, "Agent", capture_agent)
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    with pytest.raises(Captured):
        runner.run({"model": "openai/acme/new-model-1", "instruction": "test", "maxTurns": 1,
                    "environmentInventory": False,
                    "llmKwargs": {"send_reasoning_content": True}})
    assert llms[0]._model_features().send_reasoning_content
    assert not model_features.get_features("openai/acme/other-model").send_reasoning_content
