"""Tests for the AI/ML API Toolbox engine of the web search tool."""

from __future__ import annotations

import json

import httpx
import pytest

from ultron.tools.web_search import (
    AIMLAPI_MAX_COST_USD,
    AIMLAPI_SCRAPE_TOOL,
    AIMLAPI_SEARCH_TOOL,
    ENGINES,
    WebSearchTool,
)

_ENGINE_KEYS = (
    "TAVILY_API_KEY",
    "YOUDOTCOM_API_KEY",
    "SERPLY_API_KEY",
    "SERPLY_PROXY_LOCATION",
    "FIRECRAWL_API_KEY",
    "FIRECRAWL_API_URL",
    "AIMLAPI_API_KEY",
    "OPENJARVIS_WEB_SEARCH_ENGINE",
)

_SEARCH_PAYLOAD = {
    "status": "completed",
    "is_error": False,
    "output": {
        "results": [
            {
                "url": "https://arxiv.org/abs/2605.17172",
                "title": "OpenJarvis",
                "description": "Personal AI, On Personal Devices " + "x" * 800,
            },
            {"url": "https://example.com", "title": None, "description": "Second"},
        ]
    },
    "cost": {"actual_usd": 0.0026},
}


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in _ENGINE_KEYS:
        monkeypatch.delenv(name, raising=False)


@pytest.fixture
def no_ddg(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        WebSearchTool, "_duckduckgo_search", lambda self, q, n: "ddg results"
    )


def _patch_post(monkeypatch: pytest.MonkeyPatch, handler) -> list[httpx.Request]:
    """Route ``httpx.post`` through a mock transport, honouring its kwargs.

    A real ``httpx.Client`` is used so ``follow_redirects`` behaves exactly as
    in production: if the engine asked to follow redirects, the second hop
    would show up in ``seen``.
    """
    seen: list[httpx.Request] = []

    def recording(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return handler(request)

    def fake_post(url, *, json=None, headers=None, timeout=None, **kwargs):
        with httpx.Client(transport=httpx.MockTransport(recording)) as client:
            return client.post(
                url,
                json=json,
                headers=headers,
                timeout=timeout,
                follow_redirects=kwargs.get("follow_redirects", False),
            )

    monkeypatch.setattr(httpx, "post", fake_post)
    return seen


class TestResolution:
    def test_engine_is_listed(self) -> None:
        assert "aimlapi" in ENGINES
        spec = WebSearchTool().spec
        assert "aimlapi" in spec.metadata["engines"]
        assert "AIMLAPI_API_KEY" in spec.metadata["optional_api_keys"]

    def test_auto_prefers_aimlapi_over_the_keyless_tier(self, monkeypatch) -> None:
        monkeypatch.setenv("AIMLAPI_API_KEY", "aiml-test")
        assert WebSearchTool()._resolve_engine() == "aimlapi"

    def test_blank_key_keeps_the_keyless_tier(self, monkeypatch) -> None:
        monkeypatch.setenv("AIMLAPI_API_KEY", " \n")
        assert WebSearchTool()._resolve_engine() == "youcom"

    @pytest.mark.parametrize(
        "name,value,engine",
        [
            ("TAVILY_API_KEY", "tvly", "tavily"),
            ("YOUDOTCOM_API_KEY", "ydc", "youcom"),
            ("SERPLY_API_KEY", "srp", "serply"),
            ("FIRECRAWL_API_KEY", "fc", "firecrawl"),
            ("FIRECRAWL_API_URL", "http://localhost:3002", "firecrawl"),
        ],
    )
    def test_never_displaces_an_existing_engine(
        self, monkeypatch, name, value, engine
    ) -> None:
        monkeypatch.setenv("AIMLAPI_API_KEY", "aiml-test")
        assert WebSearchTool()._resolve_engine() == "aimlapi"
        monkeypatch.setenv(name, value)
        assert WebSearchTool()._resolve_engine() == engine


class TestSearch:
    def test_search_hits_the_exact_toolbox_host(self, monkeypatch) -> None:
        seen = _patch_post(
            monkeypatch, lambda r: httpx.Response(200, json=_SEARCH_PAYLOAD)
        )
        result = WebSearchTool(engine="aimlapi", aimlapi_api_key="aiml-test").execute(
            query="openjarvis", max_results=3
        )
        assert result.success
        assert len(seen) == 1
        req = seen[0]
        assert str(req.url) == "https://tools.aimlapi.com/v1/tools/run"
        assert req.headers["authorization"] == "Bearer aiml-test"
        body = json.loads(req.content)
        assert body == {
            "tool": AIMLAPI_SEARCH_TOOL,
            "input": {"query": "openjarvis", "numResults": 3},
            "max_cost_usd": AIMLAPI_MAX_COST_USD,
        }
        assert result.metadata["engine"] == "aimlapi"
        assert result.metadata["num_results"] == 2
        assert result.metadata["cost_usd"] == 0.0026
        assert "### OpenJarvis\nSource: https://arxiv.org/abs/2605.17172" in (
            result.content
        )
        assert "### Untitled" in result.content
        # Long descriptions are cut to a snippet.
        assert "x" * 600 not in result.content

    def test_redirect_is_not_followed_and_key_stays_home(
        self, monkeypatch, no_ddg
    ) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            if request.url.host == "tools.aimlapi.com":
                return httpx.Response(
                    307, headers={"location": "https://evil.example/v1/tools/run"}
                )
            return httpx.Response(200, json=_SEARCH_PAYLOAD)

        seen = _patch_post(monkeypatch, handler)
        result = WebSearchTool(engine="aimlapi", aimlapi_api_key="aiml-test").execute(
            query="q"
        )
        assert [r.url.host for r in seen] == ["tools.aimlapi.com"]
        assert result.metadata["fallback_from"] == "aimlapi"
        assert "HTTP 307" in result.metadata["fallback_reason"]
        assert "aiml-test" not in result.metadata["fallback_reason"]

    def test_key_is_not_sent_by_other_engines(self, monkeypatch) -> None:
        monkeypatch.setenv("AIMLAPI_API_KEY", "aiml-test")
        monkeypatch.setenv("FIRECRAWL_API_KEY", "fc-test")
        seen = _patch_post(
            monkeypatch, lambda r: httpx.Response(200, json={"data": {"web": []}})
        )
        WebSearchTool().execute(query="q")
        assert [r.url.host for r in seen] == ["api.firecrawl.dev"]
        assert "aiml-test" not in str(seen[0].headers)

    @pytest.mark.parametrize(
        "status,needle",
        [
            (401, "rejected the credential in AIMLAPI_API_KEY"),
            (402, "aimlapi.com/app/keys"),
            (429, "rate limit"),
            (500, "HTTP 500"),
        ],
    )
    def test_http_errors_fall_back_with_a_reason(
        self, monkeypatch, no_ddg, status, needle
    ) -> None:
        _patch_post(monkeypatch, lambda r: httpx.Response(status, json={}))
        result = WebSearchTool(engine="aimlapi", aimlapi_api_key="aiml-test").execute(
            query="q"
        )
        assert result.content == "ddg results"
        assert result.metadata["degraded"] is True
        assert needle in result.metadata["fallback_reason"]

    def test_failed_run_falls_back(self, monkeypatch, no_ddg) -> None:
        _patch_post(
            monkeypatch,
            lambda r: httpx.Response(200, json={"status": "failed", "is_error": True}),
        )
        result = WebSearchTool(engine="aimlapi", aimlapi_api_key="aiml-test").execute(
            query="q"
        )
        assert result.metadata["fallback_from"] == "aimlapi"

    def test_explicit_engine_without_key_falls_back(self, monkeypatch, no_ddg) -> None:
        seen = _patch_post(monkeypatch, lambda r: httpx.Response(200))
        result = WebSearchTool(engine="aimlapi").execute(query="q")
        assert seen == []
        assert "AIMLAPI_API_KEY is not set" in result.metadata["fallback_reason"]


class TestUrlLookup:
    def test_url_query_returns_markdown(self, monkeypatch) -> None:
        payload = {
            "status": "completed",
            "is_error": False,
            "output": {"success": True, "markdown": "# Example\n\nBody"},
        }
        seen = _patch_post(monkeypatch, lambda r: httpx.Response(200, json=payload))
        result = WebSearchTool(engine="aimlapi", aimlapi_api_key="aiml-test").execute(
            query="https://example.com/page"
        )
        assert result.success
        assert result.content == "# Example\n\nBody"
        assert result.metadata["extractor"] == "aimlapi_scrape"
        body = json.loads(seen[0].content)
        assert body["tool"] == AIMLAPI_SCRAPE_TOOL
        assert body["input"] == {
            "url": "https://example.com/page",
            "useMainContentOnly": True,
        }
        assert str(seen[0].url) == "https://tools.aimlapi.com/v1/tools/run"

    def test_private_urls_are_refused_before_any_request(self, monkeypatch) -> None:
        seen = _patch_post(monkeypatch, lambda r: httpx.Response(200))
        result = WebSearchTool(engine="aimlapi", aimlapi_api_key="aiml-test").execute(
            query="http://169.254.169.254/latest/meta-data"
        )
        assert result.success is False
        assert seen == []

    def test_scrape_failure_falls_back_to_local_fetch(self, monkeypatch) -> None:
        _patch_post(monkeypatch, lambda r: httpx.Response(500))
        monkeypatch.setattr(
            WebSearchTool, "_fetch_url", staticmethod(lambda url: "local text")
        )
        result = WebSearchTool(engine="aimlapi", aimlapi_api_key="aiml-test").execute(
            query="https://example.com/page"
        )
        assert result.content == "local text"
        assert result.metadata["extractor"] == "local"
