"""Minimal client for the hosted Firecrawl MCP server (streamable HTTP, JSON-RPC 2.0).

The Firecrawl Scout + Alexandria MCP setup hands the agent Firecrawl's hosted MCP tools instead of a single
web_search function: web search, Developer Index search, page scrape (in search_and_fetch mode only), and the
Alexandria data library (free catalogue browsing and typed provider reads). The agent picks which tool to call;
the harness enforces its own search and fetch budgets and bills each call from exact reported credits at
Firecrawl's Standard annual credit rate. Only the standard library is used so every harness can vendor this file.
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
import re
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any

DEFAULT_URL = "https://mcp.firecrawl.dev/v2/mcp"
# Lean coding/API-docs tool set: web search, Developer Index search (repos, issues, PRs, curated API docs),
# and page scrape (exposed in search_and_fetch mode only).
DEFAULT_TOOLS = (
    "firecrawl_search",
    "firecrawl_developer_search",
    "firecrawl_scrape",
)
# Catalogue browsing returns contracts, not data, and is free; it is not charged against the search budget.
FREE_TOOLS = ("alexandria_library_search",)
FETCH_TOOLS = ("firecrawl_scrape",)
# Hosted keyless sessions only list these 3 tools; missing authenticated tools on HTTP 200 means a bad/unauthorized key.
KEYLESS_TOOLS = frozenset({"firecrawl_search", "firecrawl_scrape", "firecrawl_parse"})
AUTH_REQUIRED_TOOLS = frozenset({
    "firecrawl_developer_search",
    "alexandria_library_search",
    "alexandria_library_read",
    "people_company_search",
    "people_company_enrich",
})
PROTOCOL_VERSION = "2025-03-26"
MAX_TOOL_DESCRIPTION = 1024  # OpenAI function-tool description limit

# Thread-safe cache of initialized MCP specs, instructions, hashes, and optional session ID keyed by
# (url, api_key_digest, tools) so repeated questions reuse specs/sessions without repeating 3 handshake RPCs.
_SPEC_CACHE_LOCK = threading.Lock()
_SPEC_CACHE: dict[tuple[str, str, tuple[str, ...]], dict[str, Any]] = {}


class McpAuthError(RuntimeError):
    """Raised when the MCP server refuses auth or falls back to a keyless tool list without authenticated tools."""


def clear_mcp_cache() -> None:
    """Clear the process-level MCP spec/session cache (useful in tests)."""
    with _SPEC_CACHE_LOCK:
        _SPEC_CACHE.clear()


def mcp_url_from_env() -> str:
    return os.environ.get("FIRECRAWL_MCP_URL") or DEFAULT_URL


def _cache_key(url: str, api_key: str, tools: tuple[str, ...]) -> tuple[str, str, tuple[str, ...]]:
    key_hash = hashlib.sha256(api_key.encode("utf-8")).hexdigest()[:16]
    return (url, key_hash, tuple(tools))


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _sha256_json(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()


def parse_sse_messages(raw: str) -> list[dict[str, Any]]:
    """Parse JSON-RPC objects from an SSE body.

    Splits strictly on LF after CRLF/CR normalization (never str.splitlines(), which splits on U+2028/U+2029
    inside JSON strings) and skips non-JSON keepalive/sentinel lines such as `data: [DONE]`.
    """
    messages: list[dict[str, Any]] = []
    for line in raw.replace("\r\n", "\n").replace("\r", "\n").split("\n"):
        if not line.startswith("data:"):
            continue
        payload = line[5:].strip()
        if not payload or payload == "[DONE]":
            continue
        try:
            parsed = json.loads(payload)
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, list):
            messages.extend(item for item in parsed if isinstance(item, dict))
        elif isinstance(parsed, dict):
            messages.append(parsed)
    return messages


def _normalize_description(spec: dict[str, Any]) -> str:
    return " ".join((spec.get("description") or "").split())


def _split_description(description: str) -> tuple[str, str]:
    """Keep the function-tool description within OpenAI's 1,024-char limit without losing its tail."""
    if len(description) <= MAX_TOOL_DESCRIPTION:
        return description, ""
    head = description[: MAX_TOOL_DESCRIPTION - 1]
    cut = head.rsplit(" ", 1)[0] if " " in head else head
    tail = description[len(cut):].lstrip()
    return cut + "…", tail


def _sanitize_parameters(tool_name: str, input_schema: dict[str, Any] | None) -> dict[str, Any]:
    """Prepare an MCP inputSchema for OpenAI function tools.

    Strips `$schema` and removes `scrapeOptions` from `firecrawl_search` so `search_only` never scrapes pages
    and `search_and_fetch` routes every page fetch through `firecrawl_scrape` under `max_fetches`.
    """
    parameters = copy.deepcopy(input_schema) if isinstance(input_schema, dict) else {"type": "object", "properties": {}}
    parameters.pop("$schema", None)
    if tool_name == "firecrawl_search":
        props = parameters.get("properties")
        if isinstance(props, dict) and "scrapeOptions" in props:
            props.pop("scrapeOptions", None)
        req = parameters.get("required")
        if isinstance(req, list) and "scrapeOptions" in req:
            parameters["required"] = [field for field in req if field != "scrapeOptions"]
    return parameters


def _looks_like_session_expired(status: int, reply: dict[str, Any]) -> bool:
    if status == 404:
        return True
    err = reply.get("error")
    msg = (err.get("message") if isinstance(err, dict) else str(err or "")).lower()
    return "session" in msg and any(w in msg for w in ("expired", "not found", "invalid", "unknown"))


@dataclass
class McpCall:
    name: str
    arguments: dict[str, Any]
    text: str
    is_error: bool
    http_status: int
    elapsed_ms: int
    error: str | None = None
    raw: Any = None


@dataclass
class FirecrawlMcp:
    api_key: str
    url: str = DEFAULT_URL
    tools: tuple[str, ...] = DEFAULT_TOOLS
    timeout: float = 120.0
    session_id: str | None = None
    # The server's own guidance for the model, from the initialize reply. The MCP spec says a client may add it to
    # its system prompt; it is what tells the agent when to use Developer Index or an Alexandria data provider.
    instructions: str = ""
    connect_ms: int = 0
    instructions_sha256: str | None = None
    tools_sha256: str | None = None
    _specs: list[dict[str, Any]] = field(default_factory=list)
    _next_id: int = 0
    _last_post_ms: int | None = None
    _from_cache: bool = False

    @classmethod
    def from_env(cls, tools: tuple[str, ...] | list[str] | None = None, **kwargs: Any) -> "FirecrawlMcp":
        key = os.environ.get("FIRECRAWL_API_KEY") or ""
        if not key:
            raise RuntimeError("FIRECRAWL_API_KEY is not set")
        url = os.environ.get("FIRECRAWL_MCP_URL") or DEFAULT_URL
        return cls(api_key=key, url=url, tools=tuple(tools or DEFAULT_TOOLS), **kwargs)

    # ---- transport -------------------------------------------------------------------------------------------
    def _post(self, body: dict[str, Any]) -> tuple[int, list[dict[str, Any]]]:
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json, text/event-stream",
            "Authorization": f"Bearer {self.api_key}",
            "MCP-Protocol-Version": PROTOCOL_VERSION,
        }
        if self.session_id:
            headers["Mcp-Session-Id"] = self.session_id
        req = urllib.request.Request(self.url, data=json.dumps(body).encode(), headers=headers, method="POST")
        started = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                status = resp.status
                sid = resp.headers.get("Mcp-Session-Id")
                if sid:
                    self.session_id = sid
                raw = resp.read().decode("utf-8", errors="replace")
        except urllib.error.HTTPError as exc:
            self._last_post_ms = int((time.perf_counter() - started) * 1000)
            raw = exc.read().decode("utf-8", errors="replace")
            return exc.code, [{"error": {"message": raw[:800]}}]
        self._last_post_ms = int((time.perf_counter() - started) * 1000)
        messages = parse_sse_messages(raw)
        if not messages and raw.strip():
            try:
                parsed = json.loads(raw)
                messages = parsed if isinstance(parsed, list) else [parsed]
            except json.JSONDecodeError:
                messages = []
        return status, messages

    def _rpc(self, method: str, params: dict[str, Any] | None = None) -> tuple[int, dict[str, Any]]:
        self._next_id += 1
        status, messages = self._post({"jsonrpc": "2.0", "id": self._next_id, "method": method, "params": params or {}})
        for message in messages:
            if message.get("id") == self._next_id or "result" in message or "error" in message:
                return status, message
        return status, {"error": {"message": "no JSON-RPC reply"}}

    def _post_timed(self, fn: Any) -> Any:
        self._last_post_ms = None
        started = time.perf_counter()
        out = fn()
        ms = self._last_post_ms if self._last_post_ms is not None else int((time.perf_counter() - started) * 1000)
        self.connect_ms += max(0, int(ms))
        return out

    def connect(self, *, force: bool = False) -> None:
        if self._specs and not force:
            return
        ck = _cache_key(self.url, self.api_key, self.tools)
        if not force:
            with _SPEC_CACHE_LOCK:
                cached = _SPEC_CACHE.get(ck)
            if cached is not None:
                self.instructions = cached["instructions"]
                self._specs = copy.deepcopy(cached["specs"])
                self.session_id = cached["session_id"]
                self.instructions_sha256 = cached["instructions_sha256"]
                self.tools_sha256 = cached["tools_sha256"]
                self._from_cache = True
                return
        self.session_id = None
        self._from_cache = False
        status, reply = self._post_timed(lambda: self._rpc("initialize", {
            "protocolVersion": PROTOCOL_VERSION, "capabilities": {},
            "clientInfo": {"name": "openbenchmarks-harness", "version": "1"},
        }))
        if "result" not in reply:
            err = reply.get("error")
            if status in (401, 403):
                raise McpAuthError(f"MCP initialize unauthorized (HTTP {status}): {err}")
            raise RuntimeError(f"MCP initialize failed (HTTP {status}): {err}")
        self.instructions = str(reply["result"].get("instructions") or "")
        self._post_timed(lambda: self._post({"jsonrpc": "2.0", "method": "notifications/initialized"}))
        status, reply = self._post_timed(lambda: self._rpc("tools/list"))
        if "result" not in reply:
            err = reply.get("error")
            if status in (401, 403):
                raise McpAuthError(f"MCP tools/list unauthorized (HTTP {status}): {err}")
            raise RuntimeError(f"MCP tools/list failed (HTTP {status}): {err}")
        listed = {tool["name"]: tool for tool in reply["result"].get("tools", []) if isinstance(tool, dict) and "name" in tool}
        missing = [name for name in self.tools if name not in listed]
        if missing:
            # Hosted MCP falls back to the 3-tool keyless profile on HTTP 200 when an API key is invalid or lacks
            # authenticated access. Only check authenticated-only tools actually requested in self.tools
            # (e.g. firecrawl_developer_search or any requested alexandria_* tool); do not require alexandria_*.
            missing_auth = [
                name for name in missing
                if name in AUTH_REQUIRED_TOOLS or name.startswith("alexandria_")
            ]
            if missing_auth or set(listed).issubset(KEYLESS_TOOLS):
                raise McpAuthError(
                    f"MCP server did not list requested authenticated tools {missing_auth or missing} "
                    f"(HTTP {status}; verify FIRECRAWL_API_KEY); listed: {sorted(listed)}"
                )
            raise RuntimeError(f"MCP server does not list {missing}; listed: {sorted(listed)}")
        self._specs = [listed[name] for name in self.tools]
        self.instructions_sha256 = _sha256_text(self.instructions)
        self.tools_sha256 = _sha256_json(self._specs)
        with _SPEC_CACHE_LOCK:
            _SPEC_CACHE[ck] = {
                "instructions": self.instructions,
                "specs": copy.deepcopy(self._specs),
                "session_id": self.session_id,
                "instructions_sha256": self.instructions_sha256,
                "tools_sha256": self.tools_sha256,
            }

    def fingerprint(self) -> dict[str, str | None]:
        """SHA-256 hashes of the remote MCP server's instructions and exposed tools/list schemas."""
        if self._specs and self.tools_sha256 is None:
            self.tools_sha256 = _sha256_json(self._specs)
        if (self.instructions or self._specs) and self.instructions_sha256 is None:
            self.instructions_sha256 = _sha256_text(self.instructions)
        return {
            "mcp_instructions_sha256": self.instructions_sha256,
            "mcp_tools_sha256": self.tools_sha256,
        }

    # ---- what the model sees ---------------------------------------------------------------------------------
    def tool_specs(self, *, allow_fetch: bool = True) -> list[dict[str, Any]]:
        """OpenAI Responses function tools built from the server's own tool names, descriptions and input schemas."""
        self.connect()
        out = []
        for spec in self._specs:
            if spec["name"] in FETCH_TOOLS and not allow_fetch:
                continue
            description, _ = _split_description(_normalize_description(spec))
            parameters = _sanitize_parameters(spec["name"], spec.get("inputSchema"))
            out.append({"type": "function", "name": spec["name"], "description": description,
                        "parameters": parameters, "strict": False})
        return out

    def system_instructions(self, *, allow_fetch: bool = True) -> str:
        """Any server tool-description text clipped by OpenAI's 1,024-char tool-description limit, plus the
        server's own `initialize` instructions when opted in via `FIRECRAWL_MCP_INSTRUCTIONS=1` (defaults to
        `"0"` so generic catalogue instructions do not steer coding-docs turns)."""
        self.connect()
        parts: list[str] = []
        if os.environ.get("FIRECRAWL_MCP_INSTRUCTIONS", "0") == "1" and self.instructions:
            parts.append(self.instructions)
        overflow: list[str] = []
        for spec in self._specs:
            if spec["name"] in FETCH_TOOLS and not allow_fetch:
                continue
            _, tail = _split_description(_normalize_description(spec))
            if tail:
                overflow.append(f"- {spec['name']} (continued): {tail}")
        if overflow:
            parts.append("Additional MCP tool descriptions:\n" + "\n".join(overflow))
        return "\n\n".join(parts)

    def is_free(self, name: str) -> bool:
        return name in FREE_TOOLS

    def is_fetch(self, name: str) -> bool:
        return name in FETCH_TOOLS

    # ---- calls -----------------------------------------------------------------------------------------------
    def call(self, name: str, arguments: dict[str, Any]) -> McpCall:
        self.connect()
        if name not in self.tools:
            return McpCall(name, arguments, "", True, 0, 0, error=f"unknown tool {name}")
        clean_args = dict(arguments)
        if name == "firecrawl_search" and "scrapeOptions" in clean_args:
            clean_args.pop("scrapeOptions", None)
        started = time.perf_counter()
        status, reply = self._rpc("tools/call", {"name": name, "arguments": clean_args})
        # If a cached MCP session expired, transparently reconnect once and retry the call.
        if "result" not in reply and self._from_cache and self.session_id and _looks_like_session_expired(status, reply):
            with _SPEC_CACHE_LOCK:
                _SPEC_CACHE.pop(_cache_key(self.url, self.api_key, self.tools), None)
            self.connect(force=True)
            status, reply = self._rpc("tools/call", {"name": name, "arguments": clean_args})
        elapsed = int((time.perf_counter() - started) * 1000)
        if "result" not in reply:
            message = (reply.get("error") or {}).get("message") or str(reply)[:800]
            return McpCall(name, clean_args, "", True, status, elapsed, error=f"MCP error (HTTP {status}): {message}")
        result = reply["result"]
        parts = [c.get("text", "") for c in result.get("content", []) if c.get("type") == "text"]
        text = "\n".join(part for part in parts if part)
        if not text and result.get("structuredContent") is not None:
            text = json.dumps(result["structuredContent"], ensure_ascii=False)
        is_error = bool(result.get("isError"))
        return McpCall(name, clean_args, text, is_error, status, elapsed, error=text[:800] if is_error else None, raw=result)


def urls_in(text: str) -> list[str]:
    """Deduplicated http(s) URLs found in a tool reply, in order of appearance."""
    return list(dict.fromkeys(m.rstrip(').,"\'>]') for m in re.findall(r"https?://[^\s\"'<>)\]]+", text)))
