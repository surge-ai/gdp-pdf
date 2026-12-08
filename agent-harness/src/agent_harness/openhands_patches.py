"""Compatibility patches for the pinned OpenHands SDK.

These patches depend on SDK internals. Run ``test_responses_history`` and
``test_condenser_transport`` when updating the SDK version in ``pyproject.toml``.
"""

from __future__ import annotations

import copy
import os
from typing import Any

import litellm
from litellm.llms.anthropic.chat.transformation import AnthropicConfig
import litellm.llms.vertex_ai.gemini.transformation as _gemini_transform
from litellm.llms.vertex_ai.gemini.vertex_and_google_ai_studio_gemini import (
    ModelResponseIterator,
    VertexGeminiConfig,
)
import openhands.sdk.llm.message as _message
import openhands.sdk.llm.utils.image_resize as _image_resize
import openhands.sdk.llm.utils.responses_serialization as ser_mod
import openhands.sdk.utils.command as _command
import openhands.sdk.utils.truncate as _truncate
from openhands.sdk.context.view import View
from openhands.sdk.event import ActionEvent, Condensation, MessageEvent
from openhands.sdk.event.base import Event, LLMConvertibleEvent
from openhands.sdk.llm.message import Message, ReasoningItemModel
from openhands.sdk.llm.utils import model_features as _model_features
from pydantic.fields import FieldInfo

from agent_harness import LLM_CREDENTIAL_ENV_VARS

_anthropic_thinking_fix_installed = False
_condensation_thinking_strip_installed = False
_gemini_thinking_fix_installed = False
_gemini_truncation_finish_reason_installed = False
_responses_replay_installed = False
_responses_tool_output_fix_installed = False
_mistral_chat_installed = False

# Additional reasoning-replay models, matched as substrings of model IDs.
# Remove entries as the pinned SDK adds support.
REASONING_REPLAY_MODELS = (
    "mistral-",
    "qwen/qwen3.8-max",
    "tencent/hy3",
    "z-ai/glm",
    "meta/muse-glimmer-30b",
    "thinkingmachines/inkling",
    "meta/muse-spark-1.2",
    "meta/muse-spark-1.3",
    "nvidia/nemotron-3-ultra-550b-a55b",
    "tencent/hy4-preview",
    "kimi-k2.7",
    "reflection/beam-1.0",
    # Replay plaintext reasoning on the OpenAI-compatible route. The pinned
    # SDK drops encrypted thought signatures, so those cannot be replayed.
    "google/gemini-3.8-flash",
)

# Model metadata missing from the pinned LiteLLM registry.
# Remove these overrides when the pinned registry includes them.
_GEMINI_37_FLASH_INFO = {
    "litellm_provider": "gemini",
    "mode": "chat",
    "supports_reasoning": True,
    "supports_function_calling": True,
    "supports_vision": True,
    "supports_prompt_caching": True,
}
MISSING_LITELLM_MODELS = {
    "gemini/gemini-3.7-flash": _GEMINI_37_FLASH_INFO,
    "gemini-3.7-flash": _GEMINI_37_FLASH_INFO,
}


def install_model_capabilities() -> None:
    """Fix model-capability gaps in the pinned SDK/litellm. Idempotent."""
    allowlist = _model_features.SEND_REASONING_CONTENT_MODELS
    for pattern in REASONING_REPLAY_MODELS:
        if pattern not in allowlist:
            allowlist.append(pattern)
    litellm.register_model(MISSING_LITELLM_MODELS)

def allow_reasoning_replay(model: str) -> None:
    """Replay reasoning_content for one more model, the run's own
    (``--ak send_reasoning_content=true``). Idempotent."""
    allowlist = _model_features.SEND_REASONING_CONTENT_MODELS
    if model not in allowlist:
        allowlist.append(model)


def install_anthropic_thinking_fix() -> None:
    """LiteLLM 1.93 forwards extra_body literally on native Anthropic requests."""
    global _anthropic_thinking_fix_installed
    if _anthropic_thinking_fix_installed:
        return
    original = AnthropicConfig.transform_request

    def transform(*args: Any, **kwargs: Any) -> dict:
        body = original(*args, **kwargs)
        extra = dict(body.get("extra_body") or {})
        if "thinking" in extra:
            thinking = extra.pop("thinking") or {}
            current = body.get("thinking") or {}
            # Merge onto litellm's block (adaptive or budgeted, per model). A
            # display-only option with no thinking block is dropped rather
            # than sent as an incomplete block.
            if current or "type" in thinking:
                body["thinking"] = {**current, **thinking}
            if extra:
                body["extra_body"] = extra
            else:
                body.pop("extra_body", None)
        return body

    AnthropicConfig.transform_request = transform
    _anthropic_thinking_fix_installed = True


def install_gemini_thinking_fix() -> None:
    """LiteLLM 1.93 merges ``extra_body.generationConfig`` one level deep, so a
    ``thinkingConfig`` there replaces the block litellm derived from
    ``reasoning_effort``. Deep-merge that one key, extra_body winning."""
    global _gemini_thinking_fix_installed
    if _gemini_thinking_fix_installed:
        return
    original = _gemini_transform._pop_and_merge_extra_body

    def merge(data: Any, optional_params: dict) -> None:
        extra = optional_params.get("extra_body") or {}
        current = (data.get("generationConfig") or {}).get("thinkingConfig") or {}
        incoming = (extra.get("generationConfig") or {}).get("thinkingConfig")
        if current and isinstance(incoming, dict):
            optional_params["extra_body"] = {
                **extra,
                "generationConfig": {
                    **extra["generationConfig"], "thinkingConfig": {**current, **incoming},
                },
            }
        original(data, optional_params)

    _gemini_transform._pop_and_merge_extra_body = merge
    _gemini_thinking_fix_installed = True


def install_gemini_truncation_finish_reason() -> None:
    """Preserve Gemini truncation reasons, including replies with tool calls."""
    global _gemini_truncation_finish_reason_installed
    if _gemini_truncation_finish_reason_installed:
        return
    original_check = VertexGeminiConfig._check_finish_reason
    original_stream_candidates = ModelResponseIterator._apply_stream_candidates
    truncation_reasons = ("CONTINUATION", "MAX_TOKENS")

    def check_finish_reason(chat_completion_message: Any, finish_reason: str | None) -> str:
        if finish_reason in truncation_reasons:
            return "length"
        return original_check(chat_completion_message, finish_reason)

    def stream_candidates(self: Any, _candidates: list[dict], model_response: Any) -> Any:
        metadata = original_stream_candidates(self, _candidates, model_response)
        # LiteLLM bypasses _check_finish_reason for contentless final chunks
        # after a tool call, replacing every finish reason with tool_calls.
        truncated_indices = {
            candidate.get("index", index)
            for index, candidate in enumerate(_candidates)
            if candidate.get("finishReason") in truncation_reasons
        }
        for choice in model_response.choices:
            if choice.index in truncated_indices:
                choice.finish_reason = "length"
        return metadata

    VertexGeminiConfig._check_finish_reason = staticmethod(check_finish_reason)
    ModelResponseIterator._apply_stream_candidates = stream_candidates
    _gemini_truncation_finish_reason_installed = True


def _without_thinking(event: LLMConvertibleEvent) -> LLMConvertibleEvent:
    if isinstance(event, ActionEvent) and event.thinking_blocks:
        return event.model_copy(update={"thinking_blocks": []})
    if isinstance(event, MessageEvent) and event.llm_message.thinking_blocks:
        message = event.llm_message.model_copy(update={"thinking_blocks": []})
        return event.model_copy(update={"llm_message": message})
    return event


def install_condensation_thinking_strip() -> None:
    global _condensation_thinking_strip_installed
    if _condensation_thinking_strip_installed:
        return
    original = View.append_event

    def append_event(self: View, event: Event) -> None:
        original(self, event)
        if isinstance(event, Condensation):
            self.events = [_without_thinking(e) for e in self.events]

    View.append_event = append_event
    _condensation_thinking_strip_installed = True


# The API's per-image limit in requests with more than 20 images.
ANTHROPIC_IMAGE_MAX_DIMENSION = 3000


def install_anthropic_image_cap() -> None:
    """Send Anthropic images at one fixed cap from the first request.

    The SDK drops from 8000 px to 2000 px at the 21st image, re-encoding
    earlier images, which breaks the thinking signatures bound to them.
    """
    _image_resize.ANTHROPIC_STANDARD_IMAGE_MAX_DIMENSION = ANTHROPIC_IMAGE_MAX_DIMENSION
    _image_resize.ANTHROPIC_MANY_IMAGE_MAX_DIMENSION = ANTHROPIC_IMAGE_MAX_DIMENSION


def is_mistral_model(model: str) -> bool:
    return model.removeprefix("openai/").startswith(("mistral-", "mistralai/"))


def mistral_history(messages: list[dict]) -> list[dict]:
    """Replay thinking in Mistral's native assistant chunks, preserving tool calls."""
    messages = copy.deepcopy(messages)
    for message in messages:
        reasoning = message.pop("reasoning_content", None)
        if message.get("role") == "assistant" and reasoning:
            content = message.get("content") or []
            if isinstance(content, str):
                content = [{"type": "text", "text": content}]
            message["content"] = [{"type": "thinking", "thinking": [
                {"type": "text", "text": reasoning}], "closed": True}, *content]
    return messages


def mistral_message(message: Any) -> Any:
    """Normalize native response chunks before the pinned LiteLLM validates them."""
    if not isinstance(message.content, list):
        return message
    text, thinking = [], []
    for part in message.content:
        if part.get("type") == "text" and isinstance(part.get("text"), str):
            text.append(part["text"])
        elif part.get("type") == "thinking" and isinstance(part.get("thinking"), list):
            for item in part["thinking"]:
                if item.get("type") != "text" or not isinstance(item.get("text"), str):
                    raise ValueError("Unsupported Mistral thinking chunk")
                thinking.append(item["text"])
        else:
            raise ValueError("Unsupported Mistral content chunk")
    return message.model_copy(update={"content": "".join(text),
                                      "reasoning_content": "".join(thinking)})


def install_mistral_chat() -> None:
    """Mistral replies carry ``content`` as a list of thinking/text chunks,
    which LiteLLM 1.93's OpenAI route rejects ("Invalid response object").
    Adapt the synchronous Chat Completions path used by the pinned SDK:
    flatten replies, and replay reasoning as native thinking chunks."""
    global _mistral_chat_installed
    if _mistral_chat_installed:
        return
    from functools import wraps
    from litellm.llms.openai.openai import OpenAIChatCompletion

    original = OpenAIChatCompletion.make_sync_openai_chat_completion_request

    @wraps(original)
    def request(self, openai_client, data, timeout, logging_obj):
        mistral = data.get("model", "").startswith(("mistral-", "mistralai/"))
        if mistral:
            if data.get("stream"):
                raise ValueError("Mistral compatibility requires non-streaming requests")
            data = {**data, "messages": mistral_history(data["messages"])}
        headers, response = original(self, openai_client, data, timeout, logging_obj)
        if mistral:
            response = response.model_copy(update={"choices": [
                choice.model_copy(update={"message": mistral_message(choice.message)})
                for choice in response.choices]})
        return headers, response

    OpenAIChatCompletion.make_sync_openai_chat_completion_request = request
    _mistral_chat_installed = True


def hide_credentials_from_tools() -> None:
    """Add the forwarded LLM credentials, and any other ``*_API_KEY`` the host
    set (keys for providers the list doesn't name), to the SDK's
    ``sanitized_env()`` denylist, which every SDK-spawned subprocess builds its
    environment from.

    WARNING: this does not work if tmux is installed in the image. The SDK
    then picks the tmux terminal backend, which bypasses ``sanitized_env()``
    (libtmux ignores ``Server(environment=...)``, so every pane inherits the
    runner's full process environment). Our images do not install tmux.
    """
    _command._SENSITIVE_ENV_VARS = (
        _command._SENSITIVE_ENV_VARS
        | frozenset(LLM_CREDENTIAL_ENV_VARS)
        | frozenset(name for name in os.environ if name.endswith("_API_KEY"))
    )


def install_responses_replay() -> None:
    """Patch the SDK so Responses API history survives round-trips.

    The SDK retains only the last reasoning item when converting a response
    to a Message. Store the full output on that item and replay it in order.
    Safe to call more than once; install before starting the agent loop.
    """
    global _responses_replay_installed
    if _responses_replay_installed:
        return

    # Add a field that survives conversation persistence.
    if "responses_output_items" not in ReasoningItemModel.__pydantic_fields__:
        ReasoningItemModel.__pydantic_fields__["responses_output_items"] = FieldInfo(
            annotation=list[dict[str, Any]] | None, default=None, repr=False
        )
        ReasoningItemModel.model_rebuild(force=True)

        # Nested schemas were compiled against the old shape; recompile every
        # model that can carry a ReasoningItemModel through persistence.
        Message.model_rebuild(force=True)
        _rebuild_subclass_tree(Event)

    # Capture the full output before the SDK discards reasoning items.
    original_from_output = Message.from_llm_responses_output.__func__

    def from_output_with_capture(cls: type, output: Any) -> Any:
        items = list(output or [])
        message = original_from_output(cls, items)
        carrier = message.responses_reasoning_item
        if carrier is not None:
            carrier.responses_output_items = [
                copy.deepcopy(item)
                if isinstance(item, dict)
                else item.model_dump(mode="json", exclude_none=True)
                for item in items
            ]
        return message

    Message.from_llm_responses_output = classmethod(from_output_with_capture)

    # Replay the captured output when serializing assistant messages.
    original_assistant = ser_mod._assistant_to_responses_items

    def assistant_with_replay(message: Any) -> list[dict[str, Any]]:
        """Replay the original items verbatim on serialization."""
        carrier = getattr(message, "responses_reasoning_item", None)
        items = getattr(carrier, "responses_output_items", None)
        if items is not None:
            return copy.deepcopy(items)
        return original_assistant(message)

    ser_mod._assistant_to_responses_items = assistant_with_replay

    _responses_replay_installed = True


def install_responses_tool_output_fix() -> None:
    """Emit exactly one ``function_call_output`` per tool call. Idempotent.

    The SDK serializes a tool message as one ``function_call_output`` per
    content block. An error-flagged tool observation (e.g. the terminal tool
    rejecting a chained command) carries two ``TextContent`` blocks, so two
    outputs share a ``call_id`` and the Responses API rejects the request
    (400 ``Duplicate function_call_output``). Join the text blocks instead;
    keep a content list only when an image is present.
    """
    global _responses_tool_output_fix_installed
    if _responses_tool_output_fix_installed:
        return

    def tool_to_responses_items(
        message: Any, *, vision_enabled: bool
    ) -> list[dict[str, Any]]:
        if message.tool_call_id is None:
            return []
        parts: list[dict[str, Any]] = []
        for content in message.content:
            if isinstance(content, _message.TextContent):
                parts.append(
                    {
                        "type": "input_text",
                        "text": message._maybe_truncate_tool_text(content.text),
                    }
                )
            elif isinstance(content, _message.ImageContent) and vision_enabled:
                parts.extend(
                    {"type": "input_image", "image_url": url, "detail": "auto"}
                    for url in content.image_urls
                )
        output: str | list[dict[str, Any]] = (
            "\n".join(part["text"] for part in parts)
            if all(part["type"] == "input_text" for part in parts)
            else parts
        )
        return [
            {
                "type": "function_call_output",
                "call_id": message.tool_call_id,
                "output": output,
            }
        ]

    ser_mod._tool_to_responses_items = tool_to_responses_items

    _responses_tool_output_fix_installed = True


def _rebuild_subclass_tree(cls: type) -> None:
    """Rebuild the Pydantic model tree for all subclasses of the given class."""
    cls.model_rebuild(force=True)  # type: ignore[attr-defined]
    for subclass in cls.__subclasses__():
        _rebuild_subclass_tree(subclass)


def persist_large_tool_outputs(save_dir: str) -> None:
    """Save complete tool output when the SDK clips it for the LLM."""

    def truncate(_: _message.Message, text: str) -> str:
        return _truncate.maybe_truncate(
            text,
            truncate_after=_message.DEFAULT_TEXT_CONTENT_LIMIT,
            save_dir=save_dir,
            tool_prefix="tool",
        )

    _message.Message._maybe_truncate_tool_text = truncate


def configure_condenser_transport(llm: Any) -> None:
    """Route condenser calls through the Responses API when the model uses it.

    The SDK's ``LLMSummarizingCondenser`` hard-codes the Chat Completions
    transport (``completion``/``acompletion``) even when its model is a
    Responses-API model, so a trial that triggers compaction sends
    Responses-specific request configuration to the wrong endpoint and
    fails. Rebind the condenser LLM's transports to
    ``responses``/``aresponses``; condenser calls are tool-free, so drop
    ``tool_choice`` from the prepared request.
    """
    if not llm.uses_responses_api():
        return

    finalize = llm._finalize_responses_params

    def finalize_condenser_params(*args: Any, **kwargs: Any) -> Any:
        # (instructions, input_items, resp_tools, call_kwargs, telemetry_ctx)
        prepared = finalize(*args, **kwargs)
        prepared[3].pop("tool_choice", None)
        telemetry_kwargs = prepared[4].get("kwargs")
        if isinstance(telemetry_kwargs, dict):
            telemetry_kwargs.pop("tool_choice", None)
        return prepared

    # LLM is a frozen pydantic model; bypass its setattr guard.
    object.__setattr__(llm, "_finalize_responses_params", finalize_condenser_params)
    object.__setattr__(llm, "completion", llm.responses)
    object.__setattr__(llm, "acompletion", llm.aresponses)
