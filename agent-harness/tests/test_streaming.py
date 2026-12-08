"""Gemini streaming defaults, through the pinned SDK with LiteLLM stubbed (offline)."""

import os

os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")
os.environ.setdefault("OPENHANDS_SUPPRESS_BANNER", "1")

import litellm  # noqa: E402
import openhands.sdk.llm.llm as llm_module  # noqa: E402
import pytest  # noqa: E402
from litellm.types.utils import ModelResponseStream  # noqa: E402
from openhands.sdk import Agent  # noqa: E402
from openhands.sdk.llm import Message, TextContent, llm_profile_store  # noqa: E402

from agent_harness import runner  # noqa: E402

USAGE = {
    "prompt_tokens": 20,
    "completion_tokens": 40000,
    "total_tokens": 40020,
    "completion_tokens_details": {"reasoning_tokens": 10000},
}


def _run(monkeypatch, tmp_path, model, **options):
    """One turn; returns (trajectory, LiteLLM requests, [agent LLM, condenser LLM])."""
    requests, llms = [], []

    def no_tools(**kwargs):
        kwargs["tools"] = []
        llms.extend([kwargs["llm"], kwargs["condenser"].llm])
        return Agent(**kwargs)

    def complete(**kwargs):
        requests.append(kwargs)
        base = {"id": f"response-{len(requests)}", "model": model}
        if kwargs.get("stream"):
            return iter([
                ModelResponseStream(**base, choices=[{
                    "index": 0, "delta": {"role": "assistant", "content": "streamed "},
                    "finish_reason": None,
                }]),
                ModelResponseStream(**base, choices=[{
                    "index": 0, "delta": {"content": "answer"}, "finish_reason": "stop",
                }], usage=USAGE),
            ])
        return litellm.ModelResponse(**base, choices=[{
            "index": 0, "message": {"role": "assistant", "content": "whole answer"},
            "finish_reason": "stop",
        }], usage=USAGE)

    monkeypatch.setattr(runner, "Agent", no_tools)
    monkeypatch.setattr(runner, "STATE_DIR", str(tmp_path / "state"))
    monkeypatch.setattr(llm_profile_store, "_DEFAULT_PROFILE_DIR", tmp_path / "profiles")
    monkeypatch.setattr(llm_module, "litellm_completion", complete)
    for var in ("GEMINI_API_KEY", "OPENAI_API_KEY"):
        monkeypatch.setenv(var, "offline-test-key")
    doc = runner.run({
        "model": model,
        "instruction": "Reply with a short answer.",
        "workspaceDir": str(tmp_path),
        "maxTurns": 2,
        "llmKwargs": {"api_mode": "chat", "max_output_tokens": 65536, "num_retries": 0, **options},
    })
    return doc, requests, llms


@pytest.mark.parametrize(("stream", "streamed"), [(None, True), (True, True), (False, False)])
def test_native_gemini_streams_by_default(monkeypatch, tmp_path, stream, streamed):
    options = {"reasoning_effort": "high"} | ({} if stream is None else {"stream": stream})
    doc, requests, llms = _run(monkeypatch, tmp_path, "google/gemini-4-carbon", **options)

    assert len(requests) == 1
    request = requests[0]
    assert bool(request.get("stream")) is streamed
    assert request["max_completion_tokens"] == 65536
    thinking = request["extra_body"]["generationConfig"]["thinkingConfig"]
    assert thinking == {"includeThoughts": True, "thinkingLevel": "high"}
    if streamed:
        assert request["stream_options"]["include_usage"] is True
    assert doc["extra"]["reasoning_config"]["stream"] is streamed
    assert doc["extra"]["final_output"] == ("streamed answer" if streamed else "whole answer")
    assert doc["extra"]["stopped_reason"] == "end_turn"
    assert doc["extra"]["error_message"] is None
    assert doc["final_metrics"]["total_completion_tokens"] == 40000
    call = doc["extra"]["llm_calls"]["response-1"]
    assert call["reasoning_tokens"] == 10000
    assert call["finish_reason"] == "stop"

    assert llms[1].stream is False
    llms[1].completion([Message(role="user", content=[TextContent(text="Summarize.")])])
    assert len(requests) == 2
    assert not requests[1].get("stream")


def test_other_routes_do_not_stream_by_default(monkeypatch, tmp_path):
    doc, requests, _ = _run(monkeypatch, tmp_path, "openai/gpt-5")

    assert len(requests) == 1
    assert not requests[0].get("stream")
    assert doc["extra"]["reasoning_config"]["stream"] is False
    assert doc["extra"]["final_output"] == "whole answer"

