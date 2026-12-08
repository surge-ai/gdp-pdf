"""Mistral's list-of-chunks replies and reasoning replay on the Chat route."""

import os

import pytest

os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")

from litellm.llms.openai.openai import OpenAIChatCompletion  # noqa: E402
from openai.types.chat import ChatCompletion, ChatCompletionMessage  # noqa: E402
from openai.types.chat.chat_completion import Choice  # noqa: E402

from agent_harness import openhands_patches  # noqa: E402
from agent_harness.openhands_patches import (  # noqa: E402
    is_mistral_model,
    mistral_history,
    mistral_message,
)

THINKING = {"type": "thinking", "thinking": [{"type": "text", "text": "Check the ledger."}]}


def _reply(content):
    # Constructed without validation, as the OpenAI client does: the declared
    # type is str, but Mistral sends a list.
    message = ChatCompletionMessage.model_construct(role="assistant", content=content)
    return ChatCompletion.model_construct(
        choices=[Choice.model_construct(index=0, finish_reason="stop", message=message)]
    )


@pytest.fixture
def chat_request(monkeypatch):
    sent = []

    def original(self, openai_client, data, timeout, logging_obj):
        sent.append(data)
        return {}, _reply([THINKING, {"type": "text", "text": "Done."}])

    monkeypatch.setattr(openhands_patches, "_mistral_chat_installed", False)
    monkeypatch.setattr(OpenAIChatCompletion, "make_sync_openai_chat_completion_request", original)
    openhands_patches.install_mistral_chat()
    request = OpenAIChatCompletion.make_sync_openai_chat_completion_request
    openhands_patches.install_mistral_chat()
    assert OpenAIChatCompletion.make_sync_openai_chat_completion_request is request

    def call(data):
        return request(None, None, data, None, None)[1], sent[-1]

    return call


@pytest.mark.parametrize("model,expected", [
    ("openai/mistral-large-4", True),
    ("mistralai/mistral-large-4", True),
    ("openai/gpt-6-astra", False),
])
def test_is_mistral_model(model, expected):
    assert is_mistral_model(model) is expected


def test_reply_chunks_become_content_and_reasoning(chat_request):
    response, _ = chat_request({"model": "mistral-large-4", "messages": []})
    message = response.choices[0].message
    assert message.content == "Done."
    assert message.reasoning_content == "Check the ledger."


def test_reasoning_is_replayed_as_a_thinking_chunk(chat_request):
    history = [
        {"role": "user", "content": "Reconcile."},
        {"role": "assistant", "content": "Looking.", "reasoning_content": "Check the ledger.",
         "tool_calls": [{"id": "call_1", "type": "function"}]},
        {"role": "assistant", "content": None, "reasoning_content": "Then the bank."},
    ]
    _, sent = chat_request({"model": "mistral-large-4", "messages": history})
    assert sent["messages"] == [
        {"role": "user", "content": "Reconcile."},
        {"role": "assistant", "tool_calls": [{"id": "call_1", "type": "function"}], "content": [
            {**THINKING, "closed": True}, {"type": "text", "text": "Looking."}]},
        {"role": "assistant", "content": [
            {"type": "thinking", "thinking": [{"type": "text", "text": "Then the bank."}], "closed": True}]},
    ]
    assert "reasoning_content" in history[1]


def test_other_models_pass_through(chat_request):
    history = [{"role": "assistant", "content": "Looking.", "reasoning_content": "Check."}]
    response, sent = chat_request({"model": "gpt-6-astra", "messages": history})
    assert sent["messages"] is history
    assert isinstance(response.choices[0].message.content, list)


def test_streaming_is_refused(chat_request):
    with pytest.raises(ValueError, match="non-streaming"):
        chat_request({"model": "mistral-large-4", "messages": [], "stream": True})


def test_unknown_chunks_fail_loudly():
    with pytest.raises(ValueError, match="Unsupported Mistral content chunk"):
        mistral_message(_reply([{"type": "image_url", "image_url": "x"}]).choices[0].message)


def test_responses_route_is_refused(monkeypatch):
    import openhands.sdk.utils.command as command_mod
    from agent_harness import runner

    # run() installs process-wide patches; restore the ones it would leak.
    monkeypatch.setattr(command_mod, "_SENSITIVE_ENV_VARS", command_mod._SENSITIVE_ENV_VARS)
    monkeypatch.setattr(openhands_patches, "_mistral_chat_installed", False)
    monkeypatch.setattr(OpenAIChatCompletion, "make_sync_openai_chat_completion_request",
                        OpenAIChatCompletion.make_sync_openai_chat_completion_request)
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    with pytest.raises(ValueError, match="requires Chat Completions"):
        runner.run({"model": "openai/mistral-large-4", "instruction": "test", "maxTurns": 1,
                    "llmKwargs": {"api_mode": "responses", "num_retries": 0}})
