"""Agent loop with web search and fetch tools."""

from __future__ import annotations

import json
import math
import time
import warnings
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from .firecrawl_mcp import McpAuthError, urls_in
from .search import (
    DEFAULT_MAX_FETCH_CHARS,
    QUERY_PARAMETER,
    SEARCH_PREVIEW_BUDGET_CHARS,
    UNSCORED_FAILURES,
    VENDOR_FAULTS,
    SearchBackend,
    classify_failure,
    fit_search_budget,
    get_backend,
)

WEB_SEARCH_TOOL = {
    "type": "function",
    "name": "web_search",
    "description": (
        "Search the web. Required before you return an answer or file. "
        "Call it to find current docs. You may call it more than once "
        "with a new query. If you are unsure, search again rather than "
        "returning a wrong file."
    ),
    "parameters": {
        "type": "object",
        "properties": {"query": QUERY_PARAMETER},
        "required": ["query"],
        "additionalProperties": False,
    },
    "strict": True,
}

WEB_FETCH_TOOL = {
    "type": "function",
    "name": "web_fetch",
    "description": (
        "Fetch a specific URL through this vendor's native extract/scrape API. "
        "Use after search when snippets are not enough."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "url": {"type": "string", "description": "https URL to fetch."},
            "objective": {
                "type": "string",
                "description": "What you need from the page. Empty string for the full page.",
            },
        },
        "required": ["url", "objective"],
        "additionalProperties": False,
    },
    "strict": True,
}


@dataclass
class SearchCall:
    query: str
    error: str | None
    latency_ms: int
    n_hits: int
    http_status: int | None
    hit_urls: list[str]
    # Queries the request carried: each one is one of the max_searches when the request returns a result.
    n_queries: int
    failure_class: str | None
    request_attempted: bool
    notices: list[dict[str, Any]]
    # The vendor showed results but did not charge for them.
    unbilled: bool = False
    # Exact per-call cost in USD when the backend bills by reported credits (e.g. Firecrawl MCP).
    cost_usd: float | None = None


@dataclass
class FetchCall:
    url: str
    error: str | None
    latency_ms: int
    http_status: int | None
    failure_class: str | None
    request_attempted: bool
    cost_usd: float | None = None


@dataclass
class LlmTurn:
    latency_ms: int
    prompt_tokens: int
    completion_tokens: int
    tool_names: list[str] = field(default_factory=list)


@dataclass
class AgentRun:
    answer: str = ""
    searches: list[SearchCall] = field(default_factory=list)
    fetches: list[FetchCall] = field(default_factory=list)
    llm_turns: list[LlmTurn] = field(default_factory=list)
    llm_ms: int = 0
    llm_prompt_tokens: int = 0
    llm_cached_prompt_tokens: int = 0
    llm_cache_write_30m_tokens: int = 0
    llm_cache_write_12h_tokens: int = 0
    llm_completion_tokens: int = 0
    error: str | None = None
    transcript: list[dict[str, Any]] = field(default_factory=list)
    mcp_connect_ms: int = 0
    mcp_fingerprint: dict[str, str | None] = field(default_factory=dict)


def run_agent(
    question: str,
    *,
    client: Any,
    backend_name: str,
    model: str,
    reasoning_effort: str,
    max_turns: int,
    max_searches: int,
    max_fetches: int,
    max_results: int,
    system: str,
    allow_search: bool,
    allow_fetch: bool,
    text_format: dict[str, Any],
    search_fn: Callable[[str], list[dict[str, str]]] | None = None,
    fetch_fn: Callable[[str, str], dict[str, str]] | None = None,
) -> AgentRun:
    backend = get_backend(backend_name) if allow_search and not search_fn else None
    run = AgentRun()
    conversation: list[dict[str, Any]] = [
        {"role": "system", "content": system},
        {"role": "user", "content": question},
    ]
    run.transcript = conversation
    tools = []
    # An MCP lane (a backend with `mcp_tools`) gives the model the vendor's own tools under their own names in place of
    # web_search and web_fetch; `tool_kind` says what each call is charged as (search, fetch or catalogue).
    mcp_tools = getattr(backend, "mcp_tools", None)
    if mcp_tools:
        before = getattr(backend, "last_meta", None)
        started = time.perf_counter()
        try:
            tools += mcp_tools(allow_fetch)
            instructions = backend.mcp_instructions(allow_fetch=allow_fetch) if hasattr(backend, "mcp_instructions") else ""
        except Exception as exc:  # noqa: BLE001
            error = f"{type(exc).__name__}: {exc}"
            meta = _failed_call_meta(backend, before)
            run.mcp_connect_ms += int(getattr(backend, "connect_ms", 0) or 0)
            is_auth = isinstance(exc, McpAuthError)
            failure_class = "auth_configuration" if is_auth else classify_failure(meta, error)
            http_status = 401 if is_auth else meta.get("http_status")
            run.searches.append(SearchCall(
                query=json.dumps({"tool": "mcp_connect", "arguments": {}}),
                error=error,
                latency_ms=_latency_ms(meta, started),
                n_hits=0,
                http_status=http_status,
                hit_urls=[],
                n_queries=0,
                failure_class=failure_class,
                request_attempted=bool(meta.get("request")) or is_auth,
                notices=[],
                unbilled=True,
                cost_usd=0.0,
            ))
            run.error = error
            return run
        run.mcp_connect_ms += int(getattr(backend, "connect_ms", 0) or 0)
        if hasattr(backend, "mcp_fingerprint"):
            run.mcp_fingerprint = backend.mcp_fingerprint()
        extra_system: list[dict[str, Any]] = []
        if instructions:
            extra_system.append({"role": "system", "content": instructions})
        budget_note = _mcp_budget_note(tools, backend)
        if budget_note:
            extra_system.append({"role": "system", "content": budget_note})
        if extra_system:
            conversation[1:1] = extra_system
    else:
        if allow_search:
            tools.append(_search_tool(backend))
        if allow_fetch:
            tools.append(WEB_FETCH_TOOL)
    mcp_names = {tool["name"] for tool in tools} if mcp_tools else set()
    # Every lane: each search call takes a turn, including separate calls in one model response, so empty or failed
    # searches, which do not use one of the max_searches, are still capped by max_turns. When the turns run out with the
    # model still calling tools, it gets one more turn with tools off to give its answer.
    def ask(tools_off: bool) -> Any:
        llm_started = time.perf_counter()
        request = {
            "model": model, "reasoning": {"effort": reasoning_effort}, "include": ["reasoning.encrypted_content"],
            "tools": tools, "input": conversation, "max_output_tokens": 4000, "store": False,
            "text": {"format": text_format}, **({"tool_choice": "none"} if tools_off else {}),
        }
        try:
            response = client.responses.create(**request)
        except Exception as exc:  # noqa: BLE001
            llm_ms = int((time.perf_counter() - llm_started) * 1000)
            run.llm_ms += llm_ms
            run.error = f"{type(exc).__name__}: {exc}"
            run.llm_turns.append(LlmTurn(latency_ms=llm_ms, prompt_tokens=0, completion_tokens=0))
            return None
        llm_ms = int((time.perf_counter() - llm_started) * 1000)
        prompt_tokens, completion_tokens, cached_tokens, write_30m, write_12h = _usage(response)
        run.llm_ms += llm_ms
        run.llm_prompt_tokens += prompt_tokens
        run.llm_cached_prompt_tokens += cached_tokens
        run.llm_cache_write_30m_tokens += write_30m
        run.llm_cache_write_12h_tokens += write_12h
        run.llm_completion_tokens += completion_tokens
        run.llm_turns.append(
            LlmTurn(
                latency_ms=llm_ms,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                tool_names=[_call_name(call) for call in _function_calls(response)],
            )
        )
        if getattr(response, "status", None) == "incomplete":
            # A reply cut at max_output_tokens is our limit, not the vendor's miss: no score, and the answer is asked again.
            details = getattr(response, "incomplete_details", None)
            run.error = f"model reply incomplete: {getattr(details, 'reason', None) or details}"
            _append_model_output(conversation, response)
            return None
        return response

    extra_search_turns = 0
    for model_turn in range(max_turns):
        turn = model_turn + extra_search_turns
        if turn >= max_turns:
            break
        response = ask(tools_off=False)
        if response is None:
            return run
        calls = _function_calls(response)
        if not calls:
            _append_model_output(conversation, response)
            run.answer = (getattr(response, "output_text", None) or "").strip()
            return run
        _append_model_output(conversation, response)
        search_calls_this_response = 0
        for call in calls:
            name = _call_name(call)
            kind = backend.tool_kind(name) if name in mcp_names else None
            if name == "web_search" or kind == "search":
                if not allow_search:
                    conversation.append(_tool_output(call, {"error": "web_search is not available"}))
                    continue
                if search_calls_this_response:
                    if turn + 1 >= max_turns:
                        conversation.append(_tool_output(call, {"error": "turn budget exhausted; answer now"}))
                        continue
                    turn += 1
                    extra_search_turns += 1
                search_calls_this_response += 1
                if kind:
                    _run_mcp(
                        call,
                        run=run,
                        conversation=conversation,
                        backend=backend,
                        kind=kind,
                        max_searches=max_searches,
                        max_fetches=max_fetches,
                        max_results=max_results,
                    )
                    continue
                _run_search(
                    call,
                    run=run,
                    conversation=conversation,
                    backend=backend,
                    max_searches=max_searches,
                    max_results=max_results,
                    search_fn=search_fn,
                    client_model=model,
                )
            elif kind in ("fetch", "catalogue"):
                _run_mcp(
                    call,
                    run=run,
                    conversation=conversation,
                    backend=backend,
                    kind=kind,
                    max_searches=max_searches,
                    max_fetches=max_fetches,
                    max_results=max_results,
                )
            elif name == "web_fetch":
                if not allow_fetch:
                    conversation.append(_tool_output(call, {"error": "web_fetch is not available; search again"}))
                    continue
                _run_fetch(
                    call,
                    run=run,
                    conversation=conversation,
                    backend=backend,
                    max_fetches=max_fetches,
                    fetch_fn=fetch_fn,
                )
            else:
                conversation.append(_tool_output(call, {"error": f"unknown tool {name}"}))
            if run.error:
                return run
    conversation.append({"role": "user", "content": TURNS_SPENT})
    response = ask(tools_off=True)
    if response is not None:
        _append_model_output(conversation, response)
        run.answer = (getattr(response, "output_text", None) or "").strip()
    return run


def _vendor_meta(backend: SearchBackend | None) -> dict[str, Any]:
    return dict(getattr(backend, "last_meta", None) or {})


def _failed_call_meta(backend: SearchBackend | None, before: Any) -> dict[str, Any]:
    """Meta of the vendor HTTP call made by the tool call that just failed.

    vendor_call replaces backend.last_meta on every HTTP call, so an unchanged
    object means the failure came before any request: record nothing rather than
    an earlier call's endpoint and status.
    """
    after = getattr(backend, "last_meta", None)
    return dict(after) if after is not None and after is not before else {}


MULTI_QUERY_NOTE = "Each query in the list counts as one of your searches."
TURNS_SPENT = "No turns are left for tools. Answer now with the request the ticket needs."


def _search_tool(backend: SearchBackend | None) -> dict[str, Any]:
    """web_search as every lane sees it; a lane with its vendor's documented parameters (`tool_parameters`) gets those
    parameters under the same name and description, and a lane whose call carries several queries (`queries_field`) is
    told that each query uses one search."""
    parameters = getattr(backend, "tool_parameters", None)
    if not parameters:
        return WEB_SEARCH_TOOL
    note = f" {MULTI_QUERY_NOTE}" if getattr(backend, "queries_field", None) else ""
    return {**WEB_SEARCH_TOOL, "description": WEB_SEARCH_TOOL["description"] + note, "parameters": parameters}


def _run_search(
    call: Any,
    *,
    run: AgentRun,
    conversation: list[dict[str, Any]],
    backend: SearchBackend | None,
    max_searches: int,
    max_results: int,
    search_fn: Callable[[str], list[dict[str, str]]] | None,
    client_model: str = "",
) -> None:
    # One rule for every lane: each query is one search, so a request carrying N queries uses N of the max_searches
    # (the lane's tool text says so); a search with no results, or one that failed, does not use any; the turn it took
    # still counts. Billing is separate: one billed API request is one price, whatever it carries.
    args = _call_args(call)
    # A lane with its own tool parameters sends the model's fields; `query` records them as JSON.
    tool_lane = bool(getattr(backend, "tool_parameters", None)) and not search_fn
    request = backend.tool_request(args) if tool_lane else None
    if tool_lane:
        query = json.dumps(request, ensure_ascii=False) if request else ""
    else:
        query = str(args.get("query") or "").strip()
    if not query:
        fields = backend.tool_parameters["required"] if tool_lane else ["query"]
        conversation.append(_tool_output(call, {"error": f"{' and '.join(fields)} required"}))
        return
    queries_field = getattr(backend, "queries_field", None) if tool_lane else None
    left = max_searches - sum(done.n_queries for done in run.searches if done.n_hits > 0)
    if left <= 0:
        conversation.append(_tool_output(call, {"error": "search budget exhausted; answer now"}))
        return
    if queries_field and len(request[queries_field]) > left:
        request[queries_field] = request[queries_field][:left]
        query = json.dumps(request, ensure_ascii=False)
    n_queries = len(request[queries_field]) if queries_field else 1
    search_started = time.perf_counter()
    meta: dict[str, Any] = {}
    before = getattr(backend, "last_meta", None)
    try:
        if search_fn:
            hits = search_fn(query)
        elif tool_lane:
            hits = backend.search_tool(request, max_results=max_results, client_model=client_model)
        else:
            hits = backend.search(query, max_results=max_results)
        if not search_fn:
            meta = _vendor_meta(backend)
        error = None
    except Exception as exc:  # noqa: BLE001
        hits = []
        error = f"{type(exc).__name__}: {exc}"
        meta = _failed_call_meta(backend, before)
    latency_ms = _latency_ms(meta, search_started)
    hits = fit_search_budget(hits)
    hop = SearchCall(
        query=query,
        error=error,
        latency_ms=latency_ms,
        n_hits=len(hits),
        http_status=meta.get("http_status"),
        hit_urls=[str(hit.get("url") or "") for hit in hits if hit.get("url")],
        n_queries=n_queries,
        failure_class=classify_failure(meta, error),
        request_attempted=bool(meta.get("request")),
        notices=meta.get("notices", []),
        unbilled=bool(meta.get("unbilled")),
    )
    run.searches.append(hop)
    # Exa's own tool output leads with the notices, then the results: exa_py/tools.py:32-37. No lane is shown how many
    # searches it has left, so no setup knows more about its remaining searches than another.
    tool_result: dict[str, Any] = {**(request if tool_lane else {"query": query}),
                                   **({"notices": hop.notices} if hop.notices else {}),
                                   "hits": hits}
    if error:
        # The vendor's own error text, the same for every vendor, so the model can act on it.
        vendor_text = str(meta.get("error_body") or "")[:500]
        tool_result["error"] = f"search failed ({hop.failure_class}, HTTP {hop.http_status})" + (
            f": {vendor_text}" if vendor_text else "")
        if hop.failure_class in UNSCORED_FAILURES:
            run.error = error
    conversation.append(_tool_output(call, tool_result))


def _latency_ms(meta: dict[str, Any], started: float) -> int:
    """Vendor latency is the HTTP call alone (`http_ms`), falling back to wall time when no HTTP call ran."""
    return int(meta["http_ms"] if meta.get("http_ms") is not None else (time.perf_counter() - started) * 1000)


def _run_fetch(
    call: Any,
    *,
    run: AgentRun,
    conversation: list[dict[str, Any]],
    backend: SearchBackend | None,
    max_fetches: int,
    fetch_fn: Callable[[str, str], dict[str, str]] | None,
) -> None:
    if len(run.fetches) >= max_fetches:
        conversation.append(_tool_output(call, {"error": "fetch budget exhausted; answer now"}))
        return
    args = _call_args(call)
    url = str(args.get("url") or "").strip()
    objective = str(args.get("objective") or "").strip()
    if not url.startswith(("http://", "https://")):
        conversation.append(_tool_output(call, {"error": "url must be http(s)"}))
        return
    fetch_started = time.perf_counter()
    before = getattr(backend, "last_meta", None)
    try:
        page = fetch_fn(url, objective) if fetch_fn else backend.fetch(url, objective=objective)
        meta = {} if fetch_fn else _vendor_meta(backend)
        error = None
    except Exception as exc:  # noqa: BLE001
        page = {"url": url, "title": "", "content": ""}
        error = f"{type(exc).__name__}: {exc}"
        meta = _failed_call_meta(backend, before)
    hop = FetchCall(
        url=str(page.get("url") or url),
        error=error,
        latency_ms=_latency_ms(meta, fetch_started),
        http_status=meta.get("http_status"),
        failure_class=classify_failure(meta, error),
        request_attempted=bool(meta.get("request")),
    )
    run.fetches.append(hop)
    fetch_result: dict[str, Any] = {
        "url": page.get("url") or url,
        "title": page.get("title") or "",
        "content": page.get("content") or "",
    }
    if error:
        fetch_result["error"] = f"fetch failed ({hop.failure_class}, HTTP {hop.http_status})"
        # One page the fetch API could not serve is like any other page it could not read: the model sees the error
        # and goes on. Only a search outage stops the attempt and, on the last one, counts as the vendor's miss.
        if hop.failure_class in UNSCORED_FAILURES - VENDOR_FAULTS:
            run.error = error
    conversation.append(_tool_output(call, fetch_result))


_MCP_BILLING_PHRASES = (
    "insufficient credits",
    "out of credits",
    "credits ran out",
    "payment required",
)
_MCP_AUTH_PHRASES = (
    "api key is invalid",
    "invalid api key",
    "revoked",
    "unauthorized",
)
_MCP_CREDIT_KEYS = ("creditsCost", "creditsUsed", "credits_used", "credits")
_MCP_VARIABLE_PAID_TOOLS = frozenset({
    "alexandria_library_read",
    "people_company_search",
    "people_company_enrich",
})
_MCP_FALLBACK_CREDITS = {
    "firecrawl_search": 2.0,
    "firecrawl_developer_search": 2.0,
    "firecrawl_scrape": 1.0,
    "people_company_search": 0.0,
    "people_company_enrich": 0.0,
    "alexandria_library_search": 0.0,
    "alexandria_library_read": 0.0,
}


def _mcp_budget_note(tools: list[dict[str, Any]], backend: Any) -> str:
    """Clarify which MCP tools map to searches/fetches and that free catalogue lookups can batch in the same turn."""
    free_names = [t["name"] for t in tools if backend.tool_kind(t["name"]) == "catalogue"]
    paid_names = [t["name"] for t in tools if backend.tool_kind(t["name"]) == "search"]
    fetch_names = [t["name"] for t in tools if backend.tool_kind(t["name"]) == "fetch"]
    parts: list[str] = []
    if paid_names and fetch_names:
        parts.append(
            f"Your search tools are {', '.join(paid_names)} (each counts as one search), "
            f"and your fetch tool is {', '.join(fetch_names)} (each counts as one fetch)."
        )
    elif paid_names:
        parts.append(f"Your search tools are {', '.join(paid_names)} (each counts as one search).")
    if "alexandria_library_read" in paid_names:
        parts.append("Each capability entry in alexandria_library_read's calls list counts as one search.")
    if free_names:
        parts.append(
            f"Catalogue lookups ({', '.join(free_names)}) are free, do not consume the search budget, "
            f"and can run in the same turn alongside search calls."
        )
    return " ".join(parts)


def _mcp_account_failure(error: str | None) -> str | None:
    """Detect auth or credit exhaustion reported inside an HTTP 200 MCP isError reply."""
    if not error:
        return None
    low = error.lower()
    if any(phrase in low for phrase in _MCP_BILLING_PHRASES):
        return "account_billing"
    if any(phrase in low for phrase in _MCP_AUTH_PHRASES):
        return "auth_configuration"
    return None


def _read_credit_key(container: Any) -> float | None:
    if not isinstance(container, dict):
        return None
    for key in _MCP_CREDIT_KEYS:
        val = container.get(key)
        if not isinstance(val, bool) and isinstance(val, (int, float)) and val >= 0:
            return float(val)
    return None


def _extract_credits_from_obj(parsed: Any) -> float | None:
    if not isinstance(parsed, dict):
        return None
    data = parsed.get("data") if isinstance(parsed.get("data"), dict) else None
    meta = parsed.get("metadata") if isinstance(parsed.get("metadata"), dict) else None
    data_meta = data.get("metadata") if isinstance(data, dict) and isinstance(data.get("metadata"), dict) else None
    for container in (parsed, meta, data, data_meta):
        val = _read_credit_key(container)
        if val is not None:
            return val
    if isinstance(data, dict) and isinstance(data.get("alexandria"), list):
        total = 0.0
        found = False
        for item in data["alexandria"]:
            if not isinstance(item, dict):
                continue
            val = _read_credit_key(item)
            if val is None and isinstance(item.get("metadata"), dict):
                val = _read_credit_key(item["metadata"])
            if val is not None:
                total += val
                found = True
        if found:
            return total
    providers = parsed.get("providers")
    if isinstance(providers, list):
        total = 0.0
        found = False
        for item in providers:
            if not isinstance(item, dict):
                continue
            val = _read_credit_key(item)
            if val is not None:
                total += val
                found = True
        if found:
            return total
    return None


def _mcp_credits_detail(
    text: str,
    tool_name: str,
    *,
    arguments: dict[str, Any] | None = None,
    raw: Any = None,
    n_hits: int = 1,
) -> tuple[float, bool]:
    """Return (credits, missing_credits).

    Reads exact Firecrawl credits reported in an MCP reply (root, metadata, data, data.metadata,
    data.alexandria[], providers[], or raw.structuredContent), falling back to documented list rates
    for fixed-rate tools. For paid variable tools (e.g. alexandria_library_read) that returned data
    without reporting credits, sets missing_credits=True so callers can warn and flag incomplete cost
    instead of silently treating the call as verified $0.00.
    """
    candidates: list[Any] = []
    try:
        candidates.append(json.loads(text))
    except (TypeError, json.JSONDecodeError):
        pass
    if isinstance(raw, dict) and isinstance(raw.get("structuredContent"), dict):
        candidates.append(raw["structuredContent"])
    for parsed in candidates:
        found = _extract_credits_from_obj(parsed)
        if found is not None:
            return found, False
    if n_hits == 0 and tool_name != "firecrawl_scrape":
        return 0.0, False
    if tool_name == "firecrawl_developer_search":
        k = arguments.get("k") if isinstance(arguments, dict) else None
        k_val = int(k) if not isinstance(k, bool) and isinstance(k, (int, float)) and k >= 1 else 10
        return float(math.ceil(min(k_val, 100) / 10) * 2), False
    if tool_name == "firecrawl_search":
        limit = arguments.get("limit") if isinstance(arguments, dict) else None
        limit_val = int(limit) if not isinstance(limit, bool) and isinstance(limit, (int, float)) and limit >= 1 else 10
        return float(math.ceil(min(limit_val, 100) / 10) * 2), False
    if tool_name in _MCP_VARIABLE_PAID_TOOLS and n_hits > 0:
        return 0.0, True
    return _MCP_FALLBACK_CREDITS.get(tool_name, 0.0), False


def _mcp_credits(
    text: str,
    tool_name: str,
    *,
    arguments: dict[str, Any] | None = None,
    raw: Any = None,
    n_hits: int = 1,
) -> float:
    """Read exact Firecrawl credits reported in an MCP tool reply, falling back to documented list rates."""
    credits, _ = _mcp_credits_detail(text, tool_name, arguments=arguments, raw=raw, n_hits=n_hits)
    return credits


def _clamp_mcp_limit(args: dict[str, Any], name: str, max_results: int) -> dict[str, Any]:
    """Ensure firecrawl_search.limit and firecrawl_developer_search.k default to and never exceed max_results."""
    out = dict(args)
    if name == "firecrawl_search":
        raw = out.get("limit")
        val = int(raw) if not isinstance(raw, bool) and isinstance(raw, (int, float)) and raw >= 1 else max_results
        out["limit"] = max(1, min(val, max_results))
    elif name == "firecrawl_developer_search":
        raw = out.get("k")
        val = int(raw) if not isinstance(raw, bool) and isinstance(raw, (int, float)) and raw >= 1 else max_results
        out["k"] = max(1, min(val, max_results))
    return out


def _mcp_op_count(name: str, args: dict[str, Any], kind: str) -> int:
    """How many search slots a paid MCP call consumes (`len(calls)` for alexandria_library_read, 1 otherwise)."""
    if kind != "search":
        return 0
    if name == "alexandria_library_read":
        calls = args.get("calls")
        if isinstance(calls, list) and len(calls) > 0:
            return len(calls)
    return 1


def _mcp_hit_count(tool_name: str, text: str, raw: Any = None) -> int:
    """Count returned hits for an MCP data call so empty replies do not consume a search slot or bill credits."""
    stripped = (text or "").strip()
    if not stripped:
        return 0
    structured = raw.get("structuredContent") if isinstance(raw, dict) and isinstance(raw.get("structuredContent"), dict) else None
    if tool_name == "firecrawl_developer_search":
        if structured is not None and isinstance(structured.get("results"), list):
            return len(structured["results"])
        if stripped == "(no results)":
            return 0
        return len(urls_in(stripped)) or 1
    parsed: Any = None
    try:
        parsed = json.loads(stripped)
    except (TypeError, json.JSONDecodeError):
        parsed = structured
    if isinstance(parsed, dict):
        data = parsed.get("data")
        if tool_name == "firecrawl_search" and isinstance(data, dict):
            buckets = [v for k, v in data.items()
                       if k in ("web", "results", "news", "images", "additionalResults", "alexandria", "tools", "papers")
                       and isinstance(v, list)]
            if buckets:
                return sum(len(bucket) for bucket in buckets)
        if tool_name == "alexandria_library_read":
            if parsed.get("success") is False:
                return 0
            if isinstance(data, dict) and isinstance(data.get("alexandria"), list):
                items = data["alexandria"]
                if not items:
                    return 0
                ok_items = [item for item in items if isinstance(item, dict) and not item.get("error")]
                return len(ok_items)
    return len(urls_in(stripped)) or 1


def _run_mcp(
    call: Any,
    *,
    run: AgentRun,
    conversation: list[dict[str, Any]],
    backend: Any,
    kind: str,
    max_searches: int,
    max_fetches: int,
    max_results: int = 8,
) -> None:
    """One call of an MCP lane's tool, charged by its kind under the lane's own rules: a data call (`search`) uses
    1 search (or `len(calls)` for `alexandria_library_read`), a page (`fetch`) uses 1 of `max_fetches`, and catalogue
    browsing (`catalogue`, free) uses nothing, capped at `max_searches` calls so a loop cannot run away. Search result
    counts (`limit` on `firecrawl_search`, `k` on `firecrawl_developer_search`) default to and are clamped to
    `max_results`. The reply goes to the model cut to the search preview budget, or the fetched page cap for a scrape,
    with no remaining-budget hint (matching every other lane). A tool-level error (isError, HTTP 200) is shown to the
    model unless it reports an invalid/revoked key or credit exhaustion, which stops the attempt as
    auth_configuration or account_billing."""
    name, raw_args = _call_name(call), _call_args(call)
    left = max_searches - sum(done.n_queries for done in run.searches if done.n_hits > 0)
    # A catalogue call carries no query (n_queries 0), which is also how its cap counts them.
    exhausted = {
        "search": left <= 0,
        "fetch": len(run.fetches) >= max_fetches,
        "catalogue": sum(1 for done in run.searches if done.n_queries == 0) >= max_searches,
    }
    if exhausted[kind]:
        conversation.append(_tool_output(call, {"tool": name, "error": f"{kind} budget exhausted; answer now"}))
        return
    n_ops = _mcp_op_count(name, raw_args, kind)
    if kind == "search" and n_ops > left:
        conversation.append(_tool_output(call, {
            "tool": name,
            "error": (
                f"not run: {name} requested {n_ops} capability calls, which exceeds your remaining search budget; "
                f"send fewer calls or answer now"
            ),
        }))
        return
    args = _clamp_mcp_limit(raw_args, name, max_results)
    url = str(args.get("url") or "").strip()
    if kind == "fetch" and not url.startswith(("http://", "https://")):
        conversation.append(_tool_output(call, {"tool": name, "error": "url must be http(s)"}))
        return
    started = time.perf_counter()
    before = getattr(backend, "last_meta", None)
    connect_before = int(getattr(backend, "connect_ms", 0) or 0)
    try:
        reply = backend.call_tool(name, args)
        meta = _vendor_meta(backend)
        text, error = ("", reply.error) if reply.is_error else (reply.text, None)
    except Exception as exc:  # noqa: BLE001
        text, error = "", f"{type(exc).__name__}: {exc}"
        meta = _failed_call_meta(backend, before)
        reply = None
    connect_delta = max(0, int(getattr(backend, "connect_ms", 0) or 0) - connect_before)
    if connect_delta:
        run.mcp_connect_ms += connect_delta
    account_failure = _mcp_account_failure(error) if reply and reply.is_error else None
    failure_class = account_failure or classify_failure(meta, error)
    timing = {
        "latency_ms": _latency_ms(meta, started),
        "http_status": meta.get("http_status"),
        "failure_class": failure_class,
        "request_attempted": bool(meta.get("request")),
    }
    credit_usd = float(getattr(backend, "usd_per_credit", 0.00083))
    raw_reply = reply.raw if reply is not None else None
    if kind == "fetch":
        credits, _ = (0.0, False) if error else _mcp_credits_detail(text, name, arguments=args, raw=raw_reply, n_hits=1)
        run.fetches.append(FetchCall(url=url, error=error, cost_usd=round(credits * credit_usd, 6), **timing))
        if failure_class in UNSCORED_FAILURES - VENDOR_FAULTS:
            run.error = error
        result: dict[str, Any] = {"tool": name, "result": text[:DEFAULT_MAX_FETCH_CHARS]}
    else:
        urls = urls_in(text)
        data = kind == "search"
        n_hits = _mcp_hit_count(name, text, raw_reply) if (data and not error) else 0
        if error or not data:
            credits, missing_credits = 0.0, False
        else:
            credits, missing_credits = _mcp_credits_detail(text, name, arguments=args, raw=raw_reply, n_hits=n_hits)
        notices: list[dict[str, Any]] = []
        if missing_credits:
            msg = f"{name} returned data without reported credits; vendor_cost_usd is a lower bound"
            warnings.warn(msg, RuntimeWarning, stacklevel=2)
            notices.append({"type": "missing_credits", "tool": name, "message": msg})
        cost_usd = round(credits * credit_usd, 6)
        hop = SearchCall(
            query=json.dumps({"tool": name, "arguments": args}, ensure_ascii=False),
            error=error,
            hit_urls=urls,
            n_queries=n_ops,
            n_hits=n_hits,
            notices=notices,
            unbilled=(not data) or (not error and not missing_credits and credits == 0.0),
            cost_usd=cost_usd,
            **timing,
        )
        run.searches.append(hop)
        if failure_class in UNSCORED_FAILURES:
            run.error = error
        result = {"tool": name, "result": text[:SEARCH_PREVIEW_BUDGET_CHARS]}
    if error:
        vendor_text = str(meta.get("error_body") or "")[:500]
        shown = error if reply else f"{name} failed ({failure_class}, HTTP {timing['http_status']})" + (
            f": {vendor_text}" if vendor_text else "")
        result = {"tool": name, "error": shown}
    conversation.append(_tool_output(call, result))


def _function_calls(response: Any) -> list[Any]:
    return [item for item in (getattr(response, "output", None) or []) if _item_type(item) == "function_call"]


def _item_type(item: Any) -> str:
    if isinstance(item, dict):
        return str(item.get("type") or "")
    return str(getattr(item, "type", "") or "")


def _call_name(call: Any) -> str:
    if isinstance(call, dict):
        return str(call.get("name") or "")
    return str(getattr(call, "name", "") or "")


def _call_id(call: Any) -> str:
    if isinstance(call, dict):
        return str(call.get("call_id") or call.get("id") or "")
    return str(getattr(call, "call_id", None) or getattr(call, "id", "") or "")


def _call_args(call: Any) -> dict[str, Any]:
    raw = call.get("arguments") if isinstance(call, dict) else getattr(call, "arguments", "")
    if isinstance(raw, dict):
        return raw
    try:
        parsed = json.loads(raw or "{}")
    except json.JSONDecodeError:
        return {}
    return parsed if isinstance(parsed, dict) else {}


def _append_model_output(conversation: list[dict[str, Any]], response: Any) -> None:
    """Every output item goes back in order, the encrypted reasoning included, as a coding agent keeps its own turns
    (store is off, so the reasoning travels in the request)."""
    for item in getattr(response, "output", None) or []:
        conversation.append(_item_as_input(item))


# The fields the Responses API takes back as input, per item type; anything else a deployment adds stays out.
_INPUT_FIELDS = {
    "function_call": ("type", "id", "call_id", "name", "arguments", "status"),
    "reasoning": ("type", "id", "summary", "encrypted_content"),
    "message": ("type", "id", "role", "status", "content", "phase"),
    "summary_text": ("type", "text"),
    "output_text": ("type", "text", "annotations"),
}


def _item_as_input(item: Any) -> Any:
    if isinstance(item, list):
        return [_item_as_input(part) for part in item]
    kind = item.get("type") if isinstance(item, dict) else getattr(item, "type", None)
    names = _INPUT_FIELDS.get(str(kind))
    if names is None:
        return item.model_dump(exclude_none=True) if hasattr(item, "model_dump") else item
    get = item.get if isinstance(item, dict) else lambda name: getattr(item, name, None)
    return {name: _item_as_input(get(name)) for name in names if get(name) is not None}


def _tool_output(call: Any, payload: dict[str, Any]) -> dict[str, Any]:
    return {"type": "function_call_output", "call_id": _call_id(call), "output": json.dumps(payload, ensure_ascii=False)}


def _usage(response: Any) -> tuple[int, int, int, int, int]:
    def read(data: Any, name: str) -> Any:
        return data.get(name) if isinstance(data, dict) else getattr(data, name, None)

    usage = getattr(response, "usage", None)
    details = read(usage, "input_tokens_details")
    split = read(details, "cache_write_tokens_details")
    write_12h = int(read(split, "ttl_12h_tokens") or 0)
    write_30m = read(split, "ttl_30m_tokens")
    # With no lifetime split, writes use the default 30-minute rate.
    if write_30m is None:
        write_30m = max(0, int(read(details, "cache_write_tokens") or 0) - write_12h)
    return (int(read(usage, "input_tokens") or 0), int(read(usage, "output_tokens") or 0),
            int(read(details, "cached_tokens") or 0), int(write_30m), write_12h)
