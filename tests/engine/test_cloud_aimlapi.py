"""Tests for AI/ML API cloud-provider support.

AI/ML API is an OpenAI-compatible aggregator at https://api.aimlapi.com/v1.
Its own model IDs are already "vendor/model", so the ``aimlapi/`` routing
prefix is what keeps e.g. ``aimlapi/anthropic/claude-sonnet-4.6`` away from
the Anthropic SDK and ``aimlapi/minimax/minimax-m3`` away from MiniMax direct.

These tests pin that an ``aimlapi/``-prefixed ID always reaches the AI/ML API
client (built against the fixed base URL), with the prefix stripped, and that
nothing changes for installs without ``AIMLAPI_API_KEY``.
"""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from unittest import mock

import pytest

from tests.engine.conftest import CLOUD_KEY_ENV_VARS
from ultron.core.registry import EngineRegistry
from ultron.core.types import Message, Role
from ultron.engine._base import EngineConnectionError
from ultron.engine.cloud import (
    _AIMLAPI_POPULAR,
    PRICING,
    CloudEngine,
    _is_aimlapi_model,
    _is_anthropic_model,
    _is_atlascloud_model,
    _is_deepseek_model,
    _is_google_model,
    _is_minimax_model,
    _is_openai_model,
    estimate_cost,
)
from ultron.intelligence.model_catalog import BUILTIN_MODELS
from ultron.server import cloud_router

_DEFAULT_MODEL = "aimlapi/openai/gpt-4.1-mini"


def _make_cloud_engine(monkeypatch: pytest.MonkeyPatch) -> CloudEngine:
    for name in CLOUD_KEY_ENV_VARS:
        monkeypatch.delenv(name, raising=False)
    if not EngineRegistry.contains("cloud"):
        EngineRegistry.register_value("cloud", CloudEngine)
    return CloudEngine()


def _fake_response(content: str = "Hello from AI/ML API!") -> SimpleNamespace:
    usage = SimpleNamespace(prompt_tokens=10, completion_tokens=5, total_tokens=15)
    message = SimpleNamespace(content=content, tool_calls=None)
    choice = SimpleNamespace(message=message, finish_reason="stop")
    return SimpleNamespace(choices=[choice], usage=usage, model="openai/gpt-4.1-mini")


class TestAimlapiRouting:
    def test_is_aimlapi_model(self) -> None:
        assert _is_aimlapi_model(_DEFAULT_MODEL) is True
        assert _is_aimlapi_model("openai/gpt-4.1-mini") is False
        assert _is_aimlapi_model("atlascloud/openai/gpt-4.1-mini") is False
        assert _is_aimlapi_model("gpt-4o") is False

    def test_vendor_predicates_do_not_claim_aimlapi_ids(self) -> None:
        assert _is_anthropic_model("aimlapi/anthropic/claude-sonnet-4.6") is False
        assert _is_google_model("aimlapi/google/gemini-2.5-flash") is False
        assert _is_minimax_model("aimlapi/minimax/minimax-m3") is False
        assert _is_deepseek_model("aimlapi/deepseek/deepseek-chat") is False
        assert _is_atlascloud_model(_DEFAULT_MODEL) is False
        assert _is_openai_model(_DEFAULT_MODEL) is False

    def test_popular_models_are_prefixed_and_priced(self) -> None:
        assert _AIMLAPI_POPULAR[0] == _DEFAULT_MODEL
        for model in _AIMLAPI_POPULAR:
            assert model.startswith("aimlapi/"), model
            assert model in PRICING, model
        assert estimate_cost(_DEFAULT_MODEL, 1_000_000, 1_000_000) == pytest.approx(2.0)

    def test_catalog_lists_every_popular_model(self) -> None:
        specs = {s.model_id: s for s in BUILTIN_MODELS if s.provider == "aimlapi"}
        assert set(_AIMLAPI_POPULAR) == set(specs)
        for spec in specs.values():
            assert spec.requires_api_key is True
            assert spec.supported_engines == ("cloud",)

    def test_cloud_router_detects_aimlapi(self) -> None:
        assert cloud_router.get_provider(_DEFAULT_MODEL) == "aimlapi"
        assert cloud_router.get_provider("aimlapi/anthropic/claude-sonnet-4.6") == (
            "aimlapi"
        )
        assert cloud_router.is_cloud_model(_DEFAULT_MODEL) is True
        # Unprefixed "vendor/model" IDs keep going to OpenRouter.
        assert cloud_router.get_provider("openai/gpt-4.1-mini") == "openrouter"


class TestAimlapiInit:
    def test_client_uses_the_fixed_base_url(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        for name in CLOUD_KEY_ENV_VARS:
            monkeypatch.delenv(name, raising=False)
        monkeypatch.setenv("AIMLAPI_API_KEY", "aiml-test")
        fake_openai = mock.MagicMock()
        with mock.patch.dict("sys.modules", {"openai": fake_openai}):
            if not EngineRegistry.contains("cloud"):
                EngineRegistry.register_value("cloud", CloudEngine)
            engine = CloudEngine()
        assert engine._aimlapi_client is not None
        fake_openai.OpenAI.assert_called_once_with(
            base_url="https://api.aimlapi.com/v1", api_key="aiml-test"
        )
        assert engine.health() is True
        assert set(_AIMLAPI_POPULAR).issubset(set(engine.list_models()))

    def test_without_key_nothing_changes(self, monkeypatch: pytest.MonkeyPatch) -> None:
        engine = _make_cloud_engine(monkeypatch)
        assert engine._aimlapi_client is None
        assert not set(_AIMLAPI_POPULAR) & set(engine.list_models())
        assert engine.can_serve(_DEFAULT_MODEL) is False

    def test_other_provider_keys_do_not_serve_aimlapi_ids(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        engine = _make_cloud_engine(monkeypatch)
        engine._openai_client = mock.MagicMock()
        engine._openrouter_client = mock.MagicMock()
        engine._atlascloud_client = mock.MagicMock()
        assert engine.can_serve(_DEFAULT_MODEL) is False
        engine._aimlapi_client = mock.MagicMock()
        assert engine.can_serve(_DEFAULT_MODEL) is True

    def test_close_releases_the_client(self, monkeypatch: pytest.MonkeyPatch) -> None:
        engine = _make_cloud_engine(monkeypatch)
        client = mock.MagicMock()
        engine._aimlapi_client = client
        engine.close()
        client.close.assert_called_once()
        assert engine._aimlapi_client is None


class TestAimlapiGenerate:
    @pytest.mark.parametrize("model", _AIMLAPI_POPULAR)
    def test_every_listed_model_routes_to_the_aimlapi_client(
        self, monkeypatch: pytest.MonkeyPatch, model: str
    ) -> None:
        engine = _make_cloud_engine(monkeypatch)
        client = mock.MagicMock()
        client.chat.completions.create.return_value = _fake_response()
        engine._aimlapi_client = client
        # Clients that must never see an aimlapi/ ID.
        for attr in (
            "_openai_client",
            "_anthropic_client",
            "_openrouter_client",
            "_atlascloud_client",
            "_minimax_client",
            "_deepseek_client",
        ):
            setattr(engine, attr, mock.MagicMock())
        result = engine.generate(
            [Message(role=Role.USER, content="Hi")], model=model, max_tokens=8
        )
        kwargs = client.chat.completions.create.call_args.kwargs
        assert kwargs["model"] == model.removeprefix("aimlapi/")
        assert result["content"] == "Hello from AI/ML API!"
        assert result["cost_usd"] == estimate_cost(model, 10, 5)
        for attr in ("_openai_client", "_openrouter_client", "_atlascloud_client"):
            getattr(engine, attr).chat.completions.create.assert_not_called()

    def test_tools_pass_through(self, monkeypatch: pytest.MonkeyPatch) -> None:
        engine = _make_cloud_engine(monkeypatch)
        client = mock.MagicMock()
        client.chat.completions.create.return_value = _fake_response()
        engine._aimlapi_client = client
        tools = [{"type": "function", "function": {"name": "f", "parameters": {}}}]
        engine.generate(
            [Message(role=Role.USER, content="Hi")],
            model=_DEFAULT_MODEL,
            tools=tools,
            tool_choice="auto",
        )
        kwargs = client.chat.completions.create.call_args.kwargs
        assert kwargs["tools"] == tools
        assert kwargs["tool_choice"] == "auto"

    def test_stream_routes_to_the_aimlapi_client(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        engine = _make_cloud_engine(monkeypatch)
        chunk = SimpleNamespace(
            choices=[SimpleNamespace(delta=SimpleNamespace(content="tok"))]
        )
        client = mock.MagicMock()
        client.chat.completions.create.return_value = iter([chunk, chunk])
        engine._aimlapi_client = client

        async def collect() -> list[str]:
            return [
                t
                async for t in engine.stream(
                    [Message(role=Role.USER, content="Hi")], model=_DEFAULT_MODEL
                )
            ]

        assert asyncio.run(collect()) == ["tok", "tok"]
        kwargs = client.chat.completions.create.call_args.kwargs
        assert kwargs["model"] == "openai/gpt-4.1-mini"
        assert kwargs["stream"] is True

    def test_missing_client_names_the_key(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        engine = _make_cloud_engine(monkeypatch)
        with pytest.raises(EngineConnectionError, match="AIMLAPI_API_KEY"):
            engine.generate(
                [Message(role=Role.USER, content="Hi")], model=_DEFAULT_MODEL
            )
