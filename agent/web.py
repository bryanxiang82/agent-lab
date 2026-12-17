"""Web tools: search through a self-hosted SearXNG, and fetch pages as text.

Enabled when AGENT_LAB_SEARXNG_URL is set (e.g. http://localhost:8888).

fetch_page only connects to public internet addresses. Without that check,
a page (or a prompt injection inside one) could make the agent request
internal services: this API, intranet hosts, or cloud metadata endpoints
(server-side request forgery). Every redirect is checked the same way.
"""

from __future__ import annotations

import ipaddress
import json
import os
import re
import socket
import ssl
from html.parser import HTMLParser
from typing import Callable
from urllib.parse import urljoin, urlparse

import httpx

from .tools import ToolDef, ToolParam

SEARCH_TIMEOUT = 15.0
FETCH_TIMEOUT = 10.0
MAX_REDIRECTS = 5
MAX_DOWNLOAD_BYTES = 2_000_000
DEFAULT_MAX_CHARS = 6000

Resolver = Callable[[str], list[str]]


def searxng_url() -> str:
    return os.environ.get("AGENT_LAB_SEARXNG_URL", "").rstrip("/")


# ---- search ------------------------------------------------------------------

def web_search(query: str, max_results: int = 5, client: httpx.Client | None = None) -> str:
    """Search the web through SearXNG and format the top results."""
    base = searxng_url()
    if not base:
        return json.dumps({"error": "Web search is not configured (AGENT_LAB_SEARXNG_URL)."})
    client = client or httpx.Client(timeout=SEARCH_TIMEOUT, trust_env=False)
    try:
        response = client.get(f"{base}/search", params={"q": query, "format": "json"})
        response.raise_for_status()
        results = response.json().get("results", [])
    except (httpx.HTTPError, ValueError) as exc:
        return json.dumps({"error": f"Web search failed: {exc}"})

    results = results[: max(1, min(int(max_results), 10))]
    if not results:
        return "No web results found."
    lines = []
    for n, r in enumerate(results, 1):
        snippet = re.sub(r"\s+", " ", r.get("content") or "").strip()
        lines.append(f"[{n}] {r.get('title', '').strip()}\n{r.get('url', '')}\n{snippet}")
    return "\n\n".join(lines) + "\n\nUse fetch_page to read a result in full. Cite the URLs you use."


# ---- fetch -------------------------------------------------------------------

def _tls_verify():
    """Verify HTTPS against the operating system's certificate store.

    Corporate networks often inspect HTTPS with their own root certificate,
    which the OS trusts but Python's bundled certificate list does not.
    """
    try:
        import truststore

        return truststore.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    except ImportError:
        return True


def internet_client(timeout: float) -> httpx.Client:
    """An HTTP client for public internet APIs: AGENT_LAB_WEB_PROXY and the OS certificates."""
    proxy = os.environ.get("AGENT_LAB_WEB_PROXY") or None
    return httpx.Client(timeout=timeout, trust_env=False, proxy=proxy, verify=_tls_verify())


def _resolve(host: str) -> list[str]:
    return sorted({info[4][0] for info in socket.getaddrinfo(host, None)})


def check_public_url(url: str, resolver: Resolver = _resolve) -> str | None:
    """Return a reason the URL must not be fetched, or None if it is public."""
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https"):
        return "only http and https URLs can be fetched"
    host = parsed.hostname
    if not host:
        return "the URL has no host"
    try:
        addresses = resolver(host)
    except (OSError, UnicodeError):
        return f"could not resolve {host}"
    if not addresses:
        return f"could not resolve {host}"
    for address in addresses:
        ip = ipaddress.ip_address(address.split("%")[0])
        if not ip.is_global:
            return f"{host} resolves to a non-public address ({ip})"
    return None


class _TextExtractor(HTMLParser):
    """Collects a page's title and visible text, skipping scripts and styles."""

    _SKIP = {"script", "style", "noscript", "svg", "template", "head"}
    _BLOCK = {"p", "div", "br", "li", "tr", "h1", "h2", "h3", "h4", "h5", "h6", "section", "article"}

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.title = ""
        self.parts: list[str] = []
        self._skip_depth = 0
        self._in_title = False
        self._title_done = False

    def handle_starttag(self, tag, attrs):
        # Only the document's first <title>; SVG icons carry their own titles.
        if tag == "title" and not self._title_done:
            self._in_title = True
        elif tag in self._SKIP:
            self._skip_depth += 1
        elif tag in self._BLOCK:
            self.parts.append("\n")

    def handle_endtag(self, tag):
        if tag == "title" and self._in_title:
            self._in_title = False
            self._title_done = True
        elif tag in self._SKIP and self._skip_depth:
            self._skip_depth -= 1

    def handle_data(self, data):
        if self._in_title:
            self.title += data
        elif not self._skip_depth:
            self.parts.append(data)


def html_to_text(html: str) -> tuple[str, str]:
    """Return (title, readable text) for an HTML document."""
    parser = _TextExtractor()
    parser.feed(html)
    text = "".join(parser.parts)
    text = re.sub(r"[ \t\r\f\v]+", " ", text)
    text = re.sub(r"\n\s*\n+", "\n\n", text)
    return parser.title.strip(), text.strip()


def fetch_page(
    url: str,
    max_chars: int = DEFAULT_MAX_CHARS,
    client: httpx.Client | None = None,
    resolver: Resolver = _resolve,
) -> str:
    """Download a public web page and return its title and text."""
    client = client or internet_client(FETCH_TIMEOUT)
    headers = {"User-Agent": "agent-lab/0.2 (+https://github.com/bryanxiang82/agent-lab)"}

    current = url
    for _ in range(MAX_REDIRECTS + 1):
        reason = check_public_url(current, resolver)
        if reason:
            return json.dumps({"error": f"Refused to fetch {current}: {reason}."})
        try:
            with client.stream("GET", current, headers=headers, follow_redirects=False) as response:
                if response.is_redirect:
                    current = urljoin(current, response.headers.get("location", ""))
                    continue
                if response.status_code >= 400:
                    return json.dumps({"error": f"{current} returned HTTP {response.status_code}."})
                content_type = response.headers.get("content-type", "").lower()
                if not any(t in content_type for t in ("text/html", "text/plain", "application/xhtml")):
                    return json.dumps({"error": f"{current} is not a text page ({content_type or 'unknown type'})."})
                body = b""
                for chunk in response.iter_bytes():
                    body += chunk
                    if len(body) > MAX_DOWNLOAD_BYTES:
                        break
                text = body.decode(response.encoding or "utf-8", errors="replace")
        except httpx.HTTPError as exc:
            return json.dumps({"error": f"Could not fetch {current}: {exc}"})

        if "html" in content_type:
            title, text = html_to_text(text)
        else:
            title = ""
        limit = max(500, min(int(max_chars), 20_000))
        truncated = len(text) > limit
        header = f"URL: {current}\nTitle: {title}\n\n" if title else f"URL: {current}\n\n"
        return header + text[:limit] + ("\n...[truncated]" if truncated else "")

    return json.dumps({"error": f"Too many redirects starting from {url}."})


# ---- tool definitions --------------------------------------------------------

WEB_SEARCH_GUIDANCE = (
    "You have internet access through web_search. For anything that changes over time, "
    "such as news, prices, weather, results, or the latest version of something, search "
    "instead of answering from memory, and never say you cannot access current "
    "information. Search results can be outdated: mention the date or source of the "
    "figures you report."
)

def web_tools() -> list[ToolDef]:
    """The web tools, if SearXNG is configured; their output is untrusted."""
    if not searxng_url():
        return []
    return [
        ToolDef(
            name="web_search",
            description=(
                "Search the internet for current information or topics not in the knowledge "
                "base. Returns titles, URLs and snippets. For this project's own documents, "
                "use search_knowledge_base instead."
            ),
            params=[
                ToolParam(name="query", description="What to search for"),
                ToolParam(name="max_results", json_type="integer",
                          description="Number of results, 1-10 (default 5)", required=False),
            ],
            func=lambda query, max_results=5: web_search(query, max_results),
            untrusted_output=True,
            guidance=WEB_SEARCH_GUIDANCE,
        ),
        ToolDef(
            name="fetch_page",
            description="Read the text of a public web page, e.g. a URL from web_search results.",
            params=[ToolParam(name="url", description="The full http(s) URL")],
            func=lambda url: fetch_page(url),
            untrusted_output=True,
        ),
    ]
