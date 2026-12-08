import base64
import io
import os

import pytest
from PIL import Image

os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")

import openhands.sdk.llm.utils.image_resize as image_resize  # noqa: E402
from openhands.sdk.llm import ImageContent, Message, TextContent  # noqa: E402

from agent_harness import openhands_patches  # noqa: E402


def _png(size: tuple[int, int]) -> str:
    buffer = io.BytesIO()
    Image.new("RGB", size, "white").save(buffer, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()


def _size(url: str) -> tuple[int, int]:
    return Image.open(io.BytesIO(base64.b64decode(url.split(",", 1)[1]))).size


LARGE = _png((2400, 960))
HUGE = _png((3630, 2805))
SMALL = _png((64, 64))


def _sent_first_image(first: str, later_images: int, provider: str = "anthropic") -> str:
    messages = [Message(role="user", content=[TextContent(text="task"), ImageContent(image_urls=[first])])]
    messages += [Message(role="user", content=[ImageContent(image_urls=[SMALL])])
                 for _ in range(later_images)]
    sent = image_resize.maybe_resize_messages_for_provider(
        messages, provider=provider, vision_enabled=True)
    return sent[0].content[1].image_urls[0]


@pytest.fixture
def sdk_default(monkeypatch):
    monkeypatch.setattr(image_resize, "ANTHROPIC_STANDARD_IMAGE_MAX_DIMENSION", 8000)
    monkeypatch.setattr(image_resize, "ANTHROPIC_MANY_IMAGE_MAX_DIMENSION", 2000)


def test_unpatched_sdk_reencodes_an_earlier_image_at_the_21st(sdk_default):
    assert _sent_first_image(LARGE, 19) == LARGE
    assert _size(_sent_first_image(LARGE, 20)) == (2000, 800)


@pytest.mark.parametrize("first, size", [(LARGE, (2400, 960)), (HUGE, (3000, 2318))])
def test_cap_sends_identical_bytes_before_and_after_the_21st(sdk_default, first, size):
    openhands_patches.install_anthropic_image_cap()
    openhands_patches.install_anthropic_image_cap()
    sent = {_sent_first_image(first, n) for n in (0, 19, 20, 40)}
    assert len(sent) == 1
    assert _size(sent.pop()) == size


def test_cap_leaves_other_providers_unchanged(sdk_default):
    openhands_patches.install_anthropic_image_cap()
    assert _sent_first_image(HUGE, 20, provider="openai") == HUGE


def test_runner_installs_cap(monkeypatch):
    import openhands.sdk.utils.command as command_mod

    from agent_harness import runner

    class Captured(BaseException):
        pass

    def capture_agent(**kwargs):
        raise Captured

    calls = []
    monkeypatch.setattr(command_mod, "_SENSITIVE_ENV_VARS", command_mod._SENSITIVE_ENV_VARS)
    monkeypatch.setattr(runner, "install_anthropic_image_cap", lambda: calls.append(True))
    monkeypatch.setattr(runner, "install_condensation_thinking_strip", lambda: None)
    monkeypatch.setattr(runner, "Agent", capture_agent)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    with pytest.raises(Captured):
        runner.run({"model": "anthropic/claude-fable-5-2", "instruction": "test", "maxTurns": 1})
    assert calls == [True]
