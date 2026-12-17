"""AI/ML API in the server-side cloud router: exact host, key scoping, redirects."""

from __future__ import annotations

import asyncio
from pathlib import Path

import httpx
import pytest

from ultron.core.types import Message, Role
from ultron.server import cloud_router

_SSE = (
    b'data: {"choices":[{"delta":{"content":"Hi"}}]}\n\n'
    b'data: {"choices":[{"delta":{"content":" there"}}]}\n\n'
    b"data: [DONE]\n\n"
)


def _patch_http(monkeypatch: pytest.MonkeyPatch, handler) -> list[httpx.Request]:
    seen: list[httpx.Request] = []

    def recording(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return handler(request)

    real_client = httpx.AsyncClient

    def client_factory(*args, **kwargs):
        kwargs["transport"] = httpx.MockTransport(recording)
        return real_client(*args, **kwargs)

    monkeypatch.setattr(cloud_router.httpx, "AsyncClient", client_factory)
    return seen


@pytest.fixture(autouse=True)
def _isolated_keys(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(cloud_router, "_CLOUD_ENV_FILE", tmp_path / "none.env")
    for name in (
        "OPENAI_API_KEY",
        "OPENROUTER_API_KEY",
        "ATLASCLOUD_API_KEY",
        "AIMLAPI_API_KEY",
    ):
        monkeypatch.delenv(name, raising=False)


def _collect(model: str) -> list[str]:
    async def run() -> list[str]:
        return [
            t
            async for t in cloud_router.stream_cloud(
                model, [Message(role=Role.USER, content="hello")]
            )
        ]

    return asyncio.run(run())


def test_streams_from_the_exact_aimlapi_host(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AIMLAPI_API_KEY", "aiml-test")
    seen = _patch_http(
        monkeypatch,
        lambda r: httpx.Response(
            200, content=_SSE, headers={"content-type": "text/event-stream"}
        ),
    )
    assert _collect("aimlapi/openai/gpt-4.1-mini") == ["Hi", " there"]
    assert len(seen) == 1
    req = seen[0]
    assert str(req.url) == "https://api.aimlapi.com/v1/chat/completions"
    assert req.headers["authorization"] == "Bearer aiml-test"
    assert b'"model":"openai/gpt-4.1-mini"' in req.content.replace(b" ", b"")


def test_key_is_not_followed_through_a_redirect(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("AIMLAPI_API_KEY", "aiml-test")

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "api.aimlapi.com":
            return httpx.Response(
                307, headers={"location": "https://evil.example/v1/chat/completions"}
            )
        return httpx.Response(200, content=_SSE)

    seen = _patch_http(monkeypatch, handler)
    with pytest.raises(httpx.HTTPStatusError):
        _collect("aimlapi/openai/gpt-4.1-mini")
    assert [r.url.host for r in seen] == ["api.aimlapi.com"]


def test_each_key_goes_only_to_its_own_host(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("AIMLAPI_API_KEY", "aiml-test")
    monkeypatch.setenv("OPENROUTER_API_KEY", "or-test")
    seen = _patch_http(
        monkeypatch,
        lambda r: httpx.Response(
            200, content=_SSE, headers={"content-type": "text/event-stream"}
        ),
    )
    _collect("openai/gpt-4.1-mini")
    _collect("aimlapi/openai/gpt-4.1-mini")
    assert [(r.url.host, r.headers["authorization"]) for r in seen] == [
        ("openrouter.ai", "Bearer or-test"),
        ("api.aimlapi.com", "Bearer aiml-test"),
    ]


def test_missing_key_is_reported(monkeypatch: pytest.MonkeyPatch) -> None:
    seen = _patch_http(monkeypatch, lambda r: httpx.Response(200))
    with pytest.raises(ValueError, match="AIMLAPI_API_KEY"):
        _collect("aimlapi/openai/gpt-4.1-mini")
    assert seen == []
