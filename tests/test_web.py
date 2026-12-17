from __future__ import annotations

import json

import httpx
import pytest

from agent.web import check_public_url, fetch_page, html_to_text, web_search, web_tools

PUBLIC = lambda host: ["93.184.216.34"]  # noqa: E731 — a public address for any host

PAGE = """<html><head><title>Example Docs</title><style>body{color:red}</style>
<script>alert('x')</script></head>
<body><svg><title>icon</title></svg><h1>Install</h1><p>Run pip install example.</p>
<p>Then &amp; configure it.</p></body></html>"""


def client(handler) -> httpx.Client:
    return httpx.Client(transport=httpx.MockTransport(handler))


# ---- search ------------------------------------------------------------------

def test_search_formats_results(monkeypatch):
    monkeypatch.setenv("AGENT_LAB_SEARXNG_URL", "http://search.local")
    seen = {}

    def handler(request):
        seen["url"] = str(request.url)
        return httpx.Response(200, json={"results": [
            {"title": "Docs", "url": "https://docs.example", "content": "The  manual\n here"},
            {"title": "Blog", "url": "https://blog.example", "content": "News"},
        ]})

    out = web_search("example docs", max_results=1, client=client(handler))

    assert "format=json" in seen["url"] and "q=example+docs" in seen["url"]
    assert out.startswith("[1] Docs\nhttps://docs.example\nThe manual here")
    assert "blog.example" not in out


def test_search_reports_errors_and_missing_config(monkeypatch):
    monkeypatch.delenv("AGENT_LAB_SEARXNG_URL", raising=False)
    assert "not configured" in web_search("x")

    monkeypatch.setenv("AGENT_LAB_SEARXNG_URL", "http://search.local")
    failing = client(lambda request: httpx.Response(500))
    assert json.loads(web_search("x", client=failing))["error"].startswith("Web search failed")
    empty = client(lambda request: httpx.Response(200, json={"results": []}))
    assert web_search("x", client=empty) == "No web results found."


def test_tools_only_registered_when_configured(monkeypatch):
    monkeypatch.delenv("AGENT_LAB_SEARXNG_URL", raising=False)
    assert web_tools() == []
    monkeypatch.setenv("AGENT_LAB_SEARXNG_URL", "http://search.local")
    tools = web_tools()
    assert [t.name for t in tools] == ["web_search", "fetch_page"]
    assert all(t.untrusted_output for t in tools)


# ---- page extraction -----------------------------------------------------------

def test_html_to_text_keeps_content_and_first_title():
    title, text = html_to_text(PAGE)

    assert title == "Example Docs"
    assert "Run pip install example." in text and "Then & configure it." in text
    assert "alert" not in text and "color:red" not in text and "icon" not in text


def test_fetch_returns_title_and_truncated_text():
    page = client(lambda request: httpx.Response(200, html=PAGE + "<p>" + "word " * 500 + "</p>"))

    out = fetch_page("https://docs.example/", max_chars=500, client=page, resolver=PUBLIC)

    assert out.startswith("URL: https://docs.example/\nTitle: Example Docs\n\n")
    assert out.endswith("...[truncated]")


def test_fetch_rejects_non_text_and_http_errors():
    image = client(lambda request: httpx.Response(200, content=b"\x89PNG", headers={"content-type": "image/png"}))
    missing = client(lambda request: httpx.Response(404, text="nope"))

    assert "not a text page" in fetch_page("https://x.example/a.png", client=image, resolver=PUBLIC)
    assert "HTTP 404" in fetch_page("https://x.example/missing", client=missing, resolver=PUBLIC)


# ---- SSRF protection -----------------------------------------------------------

@pytest.mark.parametrize("address", [
    "127.0.0.1", "10.1.2.3", "192.168.1.10", "172.16.0.5", "169.254.169.254", "::1", "fd00::1",
])
def test_private_addresses_are_refused(address):
    reason = check_public_url("http://internal.example/", resolver=lambda host: [address])
    assert reason and "non-public" in reason


def test_scheme_and_resolution_checks():
    assert "only http and https" in check_public_url("file:///etc/passwd", resolver=PUBLIC)
    assert "only http and https" in check_public_url("ftp://x.example/", resolver=PUBLIC)

    def unresolvable(host):
        raise OSError("no such host")

    assert "could not resolve" in check_public_url("https://nowhere.example/", resolver=unresolvable)
    assert check_public_url("https://docs.example/", resolver=PUBLIC) is None


def test_redirect_to_internal_address_is_refused():
    requests = []

    def handler(request):
        requests.append(str(request.url))
        return httpx.Response(302, headers={"location": "http://metadata.internal/latest"})

    def resolver(host):
        return ["169.254.169.254"] if host == "metadata.internal" else ["93.184.216.34"]

    out = fetch_page("https://public.example/start", client=client(handler), resolver=resolver)

    assert "Refused to fetch http://metadata.internal/latest" in out
    assert requests == ["https://public.example/start"]


def test_redirect_loops_stop():
    loop = client(lambda request: httpx.Response(302, headers={"location": "/again"}))
    assert "Too many redirects" in fetch_page("https://loop.example/", client=loop, resolver=PUBLIC)
