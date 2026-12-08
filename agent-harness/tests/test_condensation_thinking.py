import os

import pytest

os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")

from openhands.sdk.context.view import View  # noqa: E402
from openhands.sdk.event import (  # noqa: E402
    ActionEvent,
    AgentErrorEvent,
    Condensation,
    MessageEvent,
)
from openhands.sdk.event.base import LLMConvertibleEvent  # noqa: E402
from openhands.sdk.llm import Message, MessageToolCall, TextContent  # noqa: E402
from openhands.sdk.llm.message import ThinkingBlock  # noqa: E402

from agent_harness import openhands_patches  # noqa: E402


def _action(i: int) -> ActionEvent:
    return ActionEvent(
        id=f"a{i}",
        thought=[TextContent(text=f"step {i}")],
        thinking_blocks=[ThinkingBlock(thinking="", signature=f"sig-{i}")],
        tool_name="terminal",
        tool_call_id=f"call{i}",
        tool_call=MessageToolCall(id=f"call{i}", name="terminal", arguments="{}", origin="completion"),
        llm_response_id=f"resp{i}",
    )


def _result(i: int) -> AgentErrorEvent:
    return AgentErrorEvent(id=f"o{i}", tool_name="terminal", tool_call_id=f"call{i}", error=f"out {i}")


def _events() -> list:
    task = MessageEvent(id="u0", source="user",
                        llm_message=Message(role="user", content=[TextContent(text="task")]))
    note = MessageEvent(id="m2", source="agent", llm_message=Message(
        role="assistant", content=[TextContent(text="note")],
        thinking_blocks=[ThinkingBlock(thinking="", signature="sig-m2")]))
    condensation = Condensation(id="c1", forgotten_event_ids={"a1", "o1"}, summary="summary",
                                summary_offset=1, llm_response_id="resp-c")
    return [task, _action(1), _result(1), _action(2), _result(2), note, condensation,
            _action(3), _result(3)]


def _thinking(view: View) -> dict[str, int]:
    return {e.id: len(e.thinking_blocks) for e in view.events
            if isinstance(e, (ActionEvent, MessageEvent))}


@pytest.fixture
def strip(monkeypatch):
    monkeypatch.setattr(View, "append_event", View.append_event)
    monkeypatch.setattr(openhands_patches, "_condensation_thinking_strip_installed", False)
    openhands_patches.install_condensation_thinking_strip()
    openhands_patches.install_condensation_thinking_strip()


def test_unpatched_view_replays_thinking_after_condensation(monkeypatch):
    monkeypatch.setattr(View, "append_event", View.append_event)
    assert _thinking(View.from_events(_events())) == {"u0": 0, "a2": 1, "m2": 1, "a3": 1}


def test_condensation_strips_thinking_from_kept_events(strip):
    events = _events()
    rebuilt = View.from_events(events)
    incremental = View()
    for event in events:
        incremental.append_event(event)

    expected = {"u0": 0, "a2": 0, "m2": 0, "a3": 1}
    assert [e.id for e in rebuilt.events] == ["u0", "c1-summary", "a2", "o2", "m2", "a3", "o3"]
    assert _thinking(rebuilt) == expected
    assert _thinking(incremental) == expected
    assert len(events[3].thinking_blocks) == len(events[5].thinking_blocks) == 1

    messages = LLMConvertibleEvent.events_to_messages(rebuilt.events)
    assert [len(m.thinking_blocks) for m in messages if m.role == "assistant"] == [0, 0, 1]


def test_view_without_condensation_is_unchanged(strip):
    events = [e for e in _events() if not isinstance(e, Condensation)]
    assert all(n == 1 for i, n in _thinking(View.from_events(events)).items() if i != "u0")


@pytest.mark.parametrize("model, installed", [
    ("anthropic/claude-fable-5-2", True),
    ("claude-opus-5-5", True),
    ("openai/gpt-6-sol", False),
    ("gemini/gemini-3.8-flash", False),
])
def test_runner_installs_strip_for_native_claude_only(monkeypatch, model, installed):
    import openhands.sdk.utils.command as command_mod

    from agent_harness import runner

    class Captured(BaseException):
        pass

    def capture_agent(**kwargs):
        raise Captured

    calls = []
    monkeypatch.setattr(command_mod, "_SENSITIVE_ENV_VARS", command_mod._SENSITIVE_ENV_VARS)
    monkeypatch.setattr(runner, "install_condensation_thinking_strip", lambda: calls.append(model))
    monkeypatch.setattr(runner, "Agent", capture_agent)
    for var in ("ANTHROPIC_API_KEY", "OPENAI_API_KEY", "GEMINI_API_KEY"):
        monkeypatch.setenv(var, "test-key")
    with pytest.raises(Captured):
        runner.run({"model": model, "instruction": "test", "maxTurns": 1})
    assert bool(calls) is installed
