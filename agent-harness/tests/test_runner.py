"""Tests for the runner's pure helpers (no SDK objects exercised)."""

import json
import os
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from agent_harness.runner import (
    DEFAULT_REASONING_SUMMARY,
    _configure_reasoning,
    _mcp_config,
    _resolve_llm_kwargs,
    _usage,
    main,
)


@pytest.mark.parametrize("model,responses,effort,expected,native", [
    # OpenAI-compatible Chat routes get a top-level reasoning_effort.
    ("openai/test", False, "max", {"reasoning_effort": "max"}, None),
    ("openai/test", True, "max", {"reasoning": {"effort": "max", "summary": "auto"}}, "high"),
    ("anthropic/test", False, "max", {}, "max"),
    ("gemini/test", False, "high", {}, "high"),
    ("openai/test", False, "none", {}, None),
    ("openai/test", False, None, {}, "high"),
    # Mistral takes "none" explicitly instead of dropping the param.
    ("openai/mistral-large-4", False, "high", {"reasoning_effort": "high"}, None),
    ("openai/mistral-large-4", False, "none", {"reasoning_effort": "none"}, None),
])
def test_reasoning_transport(model, responses, effort, expected, native):
    llm = SimpleNamespace(uses_responses_api=lambda: responses,
                          reasoning_effort="high", litellm_extra_body={"other": 1})
    _configure_reasoning(llm, model, effort, "auto")
    assert llm.litellm_extra_body == {"other": 1, **expected}
    assert llm.reasoning_effort == native


class TestResolveLlmKwargs:
    @pytest.mark.parametrize("value", ["1", "2", "0", "invalid"])
    def test_request_attempt_override(self, monkeypatch, value):
        monkeypatch.setenv("SURGE_LLM_REQUEST_ATTEMPTS", value)
        if value in ("0", "invalid"):
            with pytest.raises(ValueError):
                _resolve_llm_kwargs({})
        else:
            kwargs, _, _ = _resolve_llm_kwargs({})
            assert kwargs["num_retries"] == int(value)

    def test_empty_config(self):
        assert _resolve_llm_kwargs({}) == ({}, None, DEFAULT_REASONING_SUMMARY)

    def test_passes_through_plain_kwargs(self):
        kwargs, effort, _ = _resolve_llm_kwargs({"llmKwargs": {"temperature": 0}})
        assert kwargs == {"temperature": 0}
        assert effort is None

    def test_extracts_and_normalizes_reasoning_effort(self):
        kwargs, effort, _ = _resolve_llm_kwargs(
            {"llmKwargs": {"reasoning_effort": "  MAX  ", "temperature": 0}}
        )
        assert effort == "max"
        assert kwargs == {"temperature": 0}

    def test_blank_reasoning_effort_becomes_none(self):
        _, effort, _ = _resolve_llm_kwargs({"llmKwargs": {"reasoning_effort": "   "}})
        assert effort is None

    def test_reasoning_summary_defaults_to_auto_and_can_be_disabled(self):
        _, _, summary = _resolve_llm_kwargs({})
        assert summary == DEFAULT_REASONING_SUMMARY
        _, _, disabled = _resolve_llm_kwargs(
            {"llmKwargs": {"reasoning_summary": "none"}}
        )
        assert disabled is None

    def test_routes_thought_display_through_litellm_extra_body(self):
        kwargs, _, _ = _resolve_llm_kwargs({"llmKwargs": {"thought_display": "full"}})
        assert kwargs == {"litellm_extra_body": {"thought_display": "full"}}

    def test_thought_display_merges_with_existing_extra_body(self):
        kwargs, _, _ = _resolve_llm_kwargs(
            {
                "llmKwargs": {
                    "thought_display": "full",
                    "litellm_extra_body": {"other": 1},
                }
            }
        )
        assert kwargs == {
            "litellm_extra_body": {"other": 1, "thought_display": "full"}
        }


def _llm(cost=None, prompt=None, completion=None, reasoning=None, cache=None, metrics=True):
    if not metrics:
        return SimpleNamespace(metrics=None)
    token_usage = SimpleNamespace(
        prompt_tokens=prompt,
        completion_tokens=completion,
        reasoning_tokens=reasoning,
        cache_read_tokens=cache,
    )
    return SimpleNamespace(
        metrics=SimpleNamespace(accumulated_cost=cost, accumulated_token_usage=token_usage)
    )


class TestUsage:
    def test_no_llms_yields_all_none(self):
        assert _usage() == {
            "input_tokens": None,
            "output_tokens": None,
            "reasoning_tokens": None,
            "cache_tokens": None,
            "cost_usd": None,
        }

    def test_sums_across_agent_and_condenser(self):
        # reasoning_tokens ride alongside output_tokens (the SDK reports them
        # separately) — summing must not double-count them into output.
        agent = _llm(cost=1.5, prompt=100, completion=20, reasoning=30, cache=10)
        condenser = _llm(cost=0.5, prompt=50, completion=5, reasoning=4, cache=0)
        assert _usage(agent, condenser) == {
            "input_tokens": 150,
            "output_tokens": 25,
            "reasoning_tokens": 34,
            "cache_tokens": 10,
            "cost_usd": 2.0,
        }

    def test_tolerates_missing_metrics(self):
        usage = _usage(_llm(metrics=False), _llm(cost=1.0, prompt=10))
        assert usage["input_tokens"] == 10
        assert usage["cost_usd"] == 1.0

    def test_zero_cost_reports_unknown(self):
        # litellm reports 0.0 when it has no pricing for the model; the
        # trajectory reports None so downstream falls back to dashboards.
        assert _usage(_llm(cost=0.0, prompt=10))["cost_usd"] is None

    def test_non_numeric_values_are_ignored(self):
        broken = SimpleNamespace(
            metrics=SimpleNamespace(
                accumulated_cost="n/a",
                accumulated_token_usage=SimpleNamespace(
                    prompt_tokens="many",
                    completion_tokens=None,
                    reasoning_tokens=None,
                    cache_read_tokens=None,
                ),
            )
        )
        assert _usage(broken) == {
            "input_tokens": None,
            "output_tokens": None,
            "reasoning_tokens": None,
            "cache_tokens": None,
            "cost_usd": None,
        }


class TestMcpConfig:
    def test_no_proxy_yields_empty_config(self):
        assert _mcp_config(None) == {}
        assert _mcp_config("") == {}

    def test_server_is_keyed_by_name_without_wrapper(self):
        cfg = _mcp_config("http://localhost:8000/mcp")
        # SDK >= 1.43 rejects the old {"mcpServers": {...}} wrapper shape.
        assert "mcpServers" not in cfg
        assert cfg["gdp_pdf"]["url"] == "http://localhost:8000/mcp"
        assert cfg["gdp_pdf"]["timeout"] > 0


class TestMain:
    def _config(self, tmp_path, **overrides):
        config = {"model": "openai/gpt-5", "instruction": "do it", **overrides}
        path = tmp_path / "config.json"
        path.write_text(json.dumps(config))
        return path

    def test_wrong_argv_exits_2(self):
        with patch("sys.argv", ["runner.py"]):
            with pytest.raises(SystemExit) as excinfo:
                main()
        assert excinfo.value.code == 2

    def test_writes_run_result_to_output_path(self, tmp_path):
        config_path = self._config(tmp_path)
        out_path = tmp_path / "nested" / "trajectory.json"
        result = {"agent_id": "openhands_sdk", "stopped_reason": "end_turn"}
        with (
            patch("sys.argv", ["runner.py", str(config_path), str(out_path)]),
            patch("agent_harness.runner.run", return_value=result) as run,
        ):
            main()
        # Creates missing parent directories and round-trips the result.
        assert json.loads(out_path.read_text()) == result
        assert run.call_args.args[0]["instruction"] == "do it"

    def test_run_crash_still_writes_error_trajectory(self, tmp_path):
        config_path = self._config(tmp_path)
        out_path = tmp_path / "trajectory.json"
        with (
            patch("sys.argv", ["runner.py", str(config_path), str(out_path)]),
            patch(
                "agent_harness.runner.run",
                side_effect=RuntimeError("proxy exploded"),
            ),
        ):
            main()  # must not raise: the host reads the trajectory instead
        result = json.loads(out_path.read_text())
        # The error document is still an ATIF trajectory with the verdict
        # under ``extra`` and the model recorded in the agent block.
        assert result["schema_version"].startswith("ATIF-")
        assert result["steps"] == []
        assert result["agent"]["model_name"] == "openai/gpt-5"
        extras = result["extra"]
        assert extras["stopped_reason"] == "error"
        assert "proxy exploded" in extras["error_message"]
        assert extras["final_output"] == ""


@pytest.mark.parametrize("tokens", [None, 0, 12])
@pytest.mark.parametrize("responses", [False, True])
@pytest.mark.parametrize("raw_logs", [False, True])
def test_completion_metadata_preserves_unknown_usage_and_raw_logging(tmp_path, tokens, responses, raw_logs):
    from litellm import ModelResponse, ResponsesAPIResponse
    from openhands.sdk import LLM
    from agent_harness.runner import _capture_completions

    llm = LLM(model="openai/gpt-5.6-sol", usage_id="agent", log_completions=raw_logs,
              log_completions_folder=str(tmp_path))
    calls = {}
    _capture_completions(llm, calls)
    detail = {"reasoning_tokens": tokens} if tokens is not None else None
    if responses:
        response = ResponsesAPIResponse(id="resp_1", created_at=1, model="gpt-5.6-sol",
            output=[], status="incomplete", incomplete_details={"reason": "max_output_tokens"},
            usage={"input_tokens": 2, "output_tokens": 3, "total_tokens": 5,
                   "output_tokens_details": detail or {}})
    else:
        response = ModelResponse(id="resp_1", choices=[{"index": 0, "finish_reason": "stop",
            "message": {"role": "assistant", "content": "Done."}}],
            usage={"prompt_tokens": 2, "completion_tokens": 3, "total_tokens": 5,
                   "completion_tokens_details": detail})
    llm.telemetry.log_llm_call(response, 0)
    assert calls["resp_1"]["reasoning_tokens"] == tokens
    assert calls["resp_1"]["usage_id"] == "agent"
    if responses:
        assert calls["resp_1"]["status"] == "incomplete"
        assert calls["resp_1"]["incomplete_details"] == {"reason": "max_output_tokens"}
    else:
        assert calls["resp_1"]["finish_reason"] == "stop"
    files = list(tmp_path.glob("*.json"))
    assert len(files) == int(raw_logs)
    if files:
        assert json.loads(files[0].read_text())["response"]["id"] == "resp_1"


@pytest.mark.parametrize("thinking,expected", [
    ({"type": "adaptive"}, {"type": "adaptive", "display": "summarized"}),
    ({"type": "enabled", "budget_tokens": 4096},
     {"type": "enabled", "budget_tokens": 4096, "display": "summarized"}),
    (None, None),
])
def test_anthropic_summary_reaches_native_request_without_changing_effort(thinking, expected):
    from litellm.llms.anthropic.chat.transformation import AnthropicConfig
    from agent_harness.openhands_patches import install_anthropic_thinking_fix

    install_anthropic_thinking_fix()
    original = AnthropicConfig.transform_request
    install_anthropic_thinking_fix()
    assert AnthropicConfig.transform_request is original
    optional_params = {"output_config": {"effort": "low"},
                       "extra_body": {"thinking": {"display": "summarized"}}}
    if thinking is not None:
        optional_params["thinking"] = thinking
    body = AnthropicConfig().transform_request(
        model="claude-opus-5-5", messages=[{"role": "user", "content": "Hello"}],
        optional_params=optional_params, litellm_params={}, headers={},
    )
    assert body.get("thinking") == expected
    assert body["output_config"] == {"effort": "low"}
    assert "extra_body" not in body


def test_gemini_thinking_config_deep_merges_onto_litellm_mapping():
    import litellm.llms.vertex_ai.gemini.transformation as gemini
    from agent_harness.openhands_patches import install_gemini_thinking_fix

    install_gemini_thinking_fix()
    merge = gemini._pop_and_merge_extra_body
    install_gemini_thinking_fix()
    assert gemini._pop_and_merge_extra_body is merge
    extra = {"generationConfig": {"thinkingConfig": {"includeThoughts": False}}}
    data = {"generationConfig": {"temperature": 0.2, "thinkingConfig": {"thinkingLevel": "high", "includeThoughts": True}}}
    merge(data, {"extra_body": extra})
    assert data["generationConfig"] == {
        "temperature": 0.2, "thinkingConfig": {"thinkingLevel": "high", "includeThoughts": False},
    }
    # The caller's extra_body is not mutated; a plain replacement still happens without a litellm block.
    assert extra == {"generationConfig": {"thinkingConfig": {"includeThoughts": False}}}
    data = {"generationConfig": {"temperature": 0.2}}
    merge(data, {"extra_body": extra})
    assert data["generationConfig"] == {"temperature": 0.2, "thinkingConfig": {"includeThoughts": False}}


def test_runner_pins_the_bundled_litellm_registry():
    """Importing the runner pins LiteLLM to its bundled registry before
    litellm loads, so capabilities do not depend on network access."""
    env = {k: v for k, v in os.environ.items() if k != "LITELLM_LOCAL_MODEL_COST_MAP"}
    env["OPENHANDS_SUPPRESS_BANNER"] = "1"
    code = (
        "import agent_harness.runner\n"
        "from litellm.litellm_core_utils.get_model_cost_map import get_model_cost_map_source_info\n"
        "print(get_model_cost_map_source_info()['is_env_forced'])\n"
    )
    out = subprocess.run(
        [sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True
    )
    assert out.stdout.strip().splitlines()[-1] == "True"
