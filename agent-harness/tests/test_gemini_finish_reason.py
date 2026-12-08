"""Gemini finish reasons through the pinned SDK and LiteLLM (HTTP stubbed)."""

import json
import os

os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")
os.environ.setdefault("OPENHANDS_SUPPRESS_BANNER", "1")

import httpx  # noqa: E402
import pytest  # noqa: E402
from openhands.sdk import LLM  # noqa: E402
from openhands.sdk.llm import Message, TextContent  # noqa: E402

from agent_harness import runner  # noqa: E402
from agent_harness.openhands_patches import (  # noqa: E402
    install_gemini_truncation_finish_reason,
)


@pytest.mark.parametrize(("finish_reason", "expected"), [
    ("CONTINUATION", "length"),
    ("MAX_TOKENS", "length"),
    ("STOP", "tool_calls"),
])
@pytest.mark.parametrize("layout", ["contentless", "empty_text", "inline_tool", "non_streaming"])
def test_tool_call_truncation_reaches_completion_log(monkeypatch, finish_reason, expected, layout):
    install_gemini_truncation_finish_reason()
    install_gemini_truncation_finish_reason()
    streaming = layout != "non_streaming"
    tool_content = {"role": "model", "parts": [{
        "functionCall": {"name": "example_tool", "args": {"value": "kept"}},
        "thoughtSignature": "fixture-signature",
    }]}
    final_candidate = {"index": 0, "finishReason": finish_reason}
    chunks = []
    if layout in ("inline_tool", "non_streaming"):
        final_candidate["content"] = tool_content
    else:
        chunks.append({"candidates": [{"index": 0, "content": tool_content}]})
        if layout == "empty_text":
            final_candidate["content"] = {"role": "model", "parts": [{"text": ""}]}
    chunks.append({
        "candidates": [final_candidate],
        "usageMetadata": {"promptTokenCount": 20, "candidatesTokenCount": 30, "totalTokenCount": 50},
    })
    chunks = [{"responseId": "finish-reason-fixture", **chunk} for chunk in chunks]

    def send(client, request, **kwargs):
        endpoint = ":streamGenerateContent" if streaming else ":generateContent"
        assert request.url.path.endswith(endpoint)
        if streaming:
            sse = "".join(f"data: {json.dumps(chunk)}\n\n" for chunk in chunks)
            return httpx.Response(200, request=request, content=sse,
                                  headers={"content-type": "text/event-stream"})
        return httpx.Response(200, request=request, json=chunks[0])

    monkeypatch.setattr(httpx.Client, "send", send)
    llm = LLM(model="gemini/gemini-4-carbon", api_mode="chat", stream=streaming,
              api_key="offline-test-key", base_url="https://gemini.test/v1beta",
              max_output_tokens=65536, num_retries=0)
    calls = {}
    runner._capture_completions(llm, calls)
    response = llm.completion(
        [Message(role="user", content=[TextContent(text="Use the tool.")])],
        on_token=runner._discard_token if streaming else None,
    )

    assert calls[response.id]["finish_reason"] == expected
    assert response.raw_response.choices[0].finish_reason == expected
    tool_calls = response.message.tool_calls
    assert tool_calls is not None and len(tool_calls) == 1
    assert tool_calls[0].name == "example_tool"
    assert json.loads(tool_calls[0].arguments) == {"value": "kept"}
    assert "fixture-signature" in tool_calls[0].id
