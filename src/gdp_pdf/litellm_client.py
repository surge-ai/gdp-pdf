from __future__ import annotations

import base64
import mimetypes
from pathlib import Path
from typing import Any

import litellm

from gdp_pdf import transcript
from gdp_pdf.config import RunVariant
from gdp_pdf.schema import AttemptRecord, AttemptStatus, Task

_DEFAULT_MIME = "application/octet-stream"


def generate_attempt(
    task: Task,
    variant: RunVariant,
    attempt_index: int,
    output_dir: Path,
) -> AttemptRecord:
    """Call a model through LiteLLM with the task prompt and its attachments."""
    record = AttemptRecord(
        task_id=task.id,
        variant=variant.name,
        model=variant.model,
        attempt_index=attempt_index,
        status=AttemptStatus.COMPLETED,
    )

    cache = _supports_prompt_caching(variant.model)
    content = build_message_content(task.prompt, task.attachments, cache=cache)
    kwargs: dict[str, Any] = {
        "model": variant.model,
        "messages": [{"role": "user", "content": content}],
        # LiteLLM retries transient errors (429/5xx) with exponential backoff;
        # important when running many tasks in parallel.
        "num_retries": 4,
    }
    if variant.max_output_tokens is not None:
        kwargs["max_tokens"] = variant.max_output_tokens
    if variant.reasoning_effort is not None:
        kwargs["reasoning_effort"] = variant.reasoning_effort
    kwargs.update(variant.extra)

    raw_response: Any = None
    try:
        response = litellm.completion(**kwargs)
        raw_response = response
        record.response_text = response.choices[0].message.content or ""
        record.usage = _usage_dict(response)
        record.cost = _cost_dict(response)
    except Exception as exc:  # noqa: BLE001 - persist the failure, keep the run going
        record.status = AttemptStatus.ERRORED
        record.error = f"{type(exc).__name__}: {exc}"

    transcript.write(
        output_dir,
        "attempts",
        f"{task.id}.{variant.name}#{attempt_index}",
        {
            "request": {
                "model": variant.model,
                "variant": variant.name,
                "attempt_index": attempt_index,
                "prompt": task.prompt,
                "attachments": [transcript.attachment_digest(Path(p)) for p in task.attachments],
                "prompt_caching": cache,
                "completion_kwargs": {k: v for k, v in kwargs.items() if k != "messages"},
            },
            "status": record.status.value,
            "response_text": record.response_text,
            "usage": record.usage,
            "cost": record.cost,
            "error": record.error,
            "raw_response": transcript.dump_response(raw_response),
        },
    )
    return record


def build_message_content(
    prompt: str, attachments: list[Path], cache: bool = False
) -> list[dict[str, Any]]:
    """Build multimodal message content from a prompt and inline attachments.

    When `cache` is set (Anthropic only), a `cache_control` breakpoint is placed
    on the final block so the whole prompt prefix — including the large inlined
    PDF — is written to Anthropic's prompt cache and reused on retries / repeated
    attempts / subsequent runs within the cache TTL.
    """
    content: list[dict[str, Any]] = [{"type": "text", "text": prompt}]
    for path in attachments:
        content.append(_encode_attachment(Path(path)))
    if cache and content:
        content[-1] = {**content[-1], "cache_control": {"type": "ephemeral"}}
    return content


def _supports_prompt_caching(model: str) -> bool:
    """True for Anthropic (incl. Claude on Bedrock/Vertex), which uses cache_control.

    OpenAI caches automatically and Gemini uses a different mechanism, so the
    explicit cache_control breakpoint must not be sent to them.
    """
    if "claude" in model.lower():
        return True
    try:
        _, provider, *_ = litellm.get_llm_provider(model=model)
        return provider in {"anthropic", "bedrock", "vertex_ai"}
    except Exception:  # noqa: BLE001 - detection is best-effort; default off
        return False


def _encode_attachment(path: Path) -> dict[str, Any]:
    mime = mimetypes.guess_type(path.name)[0] or _DEFAULT_MIME
    data = base64.b64encode(path.read_bytes()).decode("ascii")
    data_url = f"data:{mime};base64,{data}"

    if mime.startswith("image/"):
        return {"type": "image_url", "image_url": {"url": data_url}}
    return {"type": "file", "file": {"filename": path.name, "file_data": data_url}}


def _usage_dict(response: Any) -> dict[str, Any]:
    usage = getattr(response, "usage", None)
    if usage is None:
        return {}
    if hasattr(usage, "model_dump"):
        return usage.model_dump()
    return dict(usage)


def _cost_dict(response: Any) -> dict[str, Any]:
    try:
        return {"total_usd": litellm.completion_cost(completion_response=response)}
    except Exception:  # noqa: BLE001 - cost is best-effort metadata
        return {}
