"""Offline unit tests for the firecrawl_mcp (Scout + Alexandria) setup.

Run with:
    .venv/bin/python -B -m unittest discover -s tests
"""

from __future__ import annotations

import json
import os
import unittest
import warnings
from types import SimpleNamespace
from unittest import mock

from harness import agent, answer, latency, search
from harness.firecrawl_mcp import (
    MAX_TOOL_DESCRIPTION,
    FirecrawlMcp,
    McpAuthError,
    McpCall,
    clear_mcp_cache,
    parse_sse_messages,
)

PAGE = "# Workday docs\n" + "x" * 20_000
SEARCH_REPLY = json.dumps({
    "creditsUsed": 2,
    "data": {"web": [{"url": "https://docs.example.com/a", "title": "A", "description": "d"}]},
})
DEV_REPLY_TEXT = "## [doc:https://developer.workday.com/GetWorkers] (doc) Get Workers\nhttps://developer.workday.com/GetWorkers\n<wd:Get_Workers_Request>"
DEV_REPLY_RAW = {"structuredContent": {"results": [{"id": "doc:1", "url": "https://developer.workday.com/GetWorkers", "title": "Get Workers"}]}}


class FakeMcp:
    """Fake FirecrawlMcp with scripted replies and no network; leaves vendor meta on backend like vendor_call."""

    def __init__(self, backend, replies, *, connect_ms: int = 0):
        self.backend = backend
        self.replies = list(replies)
        self.calls: list[tuple[str, dict]] = []
        self.connect_ms = connect_ms
        self.url = "https://mcp.firecrawl.dev/v2/mcp"

    def tool_specs(self, *, allow_fetch: bool = True):
        names = [
            "firecrawl_search",
            "firecrawl_developer_search",
            "alexandria_library_search",
            "alexandria_library_read",
        ] + (["firecrawl_scrape"] if allow_fetch else [])
        return [
            {"type": "function", "name": n, "description": n, "parameters": {"type": "object", "properties": {}}, "strict": False}
            for n in names
        ]

    def system_instructions(self, *, allow_fetch: bool = True):
        return "Use firecrawl_developer_search for programming docs or alexandria_library_search for providers."

    def fingerprint(self):
        return {
            "mcp_instructions_sha256": "a" * 64,
            "mcp_tools_sha256": "b" * 64,
        }

    def is_free(self, name: str) -> bool:
        return name == "alexandria_library_search"

    def is_fetch(self, name: str) -> bool:
        return name == "firecrawl_scrape"

    def call(self, name: str, arguments: dict) -> McpCall:
        self.calls.append((name, arguments))
        reply = self.replies.pop(0)
        self.backend.last_meta = {
            "endpoint": "https://mcp.firecrawl.dev/v2/mcp",
            "http_status": reply.get("status", 200),
            "http_ms": 7,
            "request": {"method": "POST", "url": "https://mcp.firecrawl.dev/v2/mcp"},
        }
        if reply.get("raise"):
            raise RuntimeError(reply["raise"])
        text = reply.get("text", "")
        is_error = bool(reply.get("is_error"))
        return McpCall(
            name=name,
            arguments=arguments,
            text=text,
            is_error=is_error,
            http_status=reply.get("status", 200),
            elapsed_ms=7,
            error=text if is_error else None,
            raw=reply.get("raw"),
        )


class FakeLlm:
    """Fake OpenAI Responses client with scripted tool calls per turn; an empty turn returns a final JSON answer."""

    def __init__(self, turns, final_answer='{"method":"GET","path":"/api/v2/workers","operation":"","fields":[]}'):
        self.turns = list(turns)
        self.final_answer = final_answer
        self.requests: list[dict] = []
        self.responses = self

    def create(self, **request):
        self.requests.append(request)
        turn = self.turns.pop(0)
        output = [
            {"type": "function_call", "call_id": f"c{i}", "name": name, "arguments": json.dumps(args)}
            for i, (name, args) in enumerate(turn)
        ]
        return SimpleNamespace(
            output=output,
            output_text="" if turn else self.final_answer,
            usage={"input_tokens": 1000, "output_tokens": 100},
            status="completed",
        )


def run_lane(replies, turns, *, connect_ms: int = 0, max_results: int = 8, **limits):
    backend = search.FirecrawlMcpBackend()
    backend._client = FakeMcp(backend, replies, connect_ms=connect_ms)
    llm = FakeLlm(turns)
    with mock.patch.object(agent, "get_backend", return_value=backend):
        run = agent.run_agent(
            "Find Workday Get_Workers request",
            client=llm,
            backend_name="firecrawl_mcp",
            model="gpt-6-sol",
            reasoning_effort="medium",
            max_turns=12,
            max_results=max_results,
            system="You find the exact API request.",
            text_format={"type": "text"},
            **limits,
        )
    return run, llm, backend


def shown_outputs(llm: FakeLlm) -> list[dict]:
    return [
        json.loads(item["output"])
        for item in llm.requests[-1]["input"]
        if item.get("type") == "function_call_output"
    ]


class TestFirecrawlMcp(unittest.TestCase):
    def setUp(self):
        clear_mcp_cache()

    def tearDown(self):
        clear_mcp_cache()

    def test_config_exposes_tools_and_keeps_firecrawl_intact(self):
        fc = search.setup_entry("firecrawl")
        self.assertEqual(fc["mode"], ["search_only", "search_and_fetch"])
        self.assertEqual(fc["pricing"]["list_usd"], 0.00166)
        self.assertEqual(fc["pricing"]["fetch_usd"], 0.00083)

        mcp_cfg = search.setup_entry("firecrawl_mcp")
        self.assertEqual(mcp_cfg["mode"], ["search_only", "search_and_fetch"])
        self.assertEqual(
            mcp_cfg["mcp_tools"],
            [
                "firecrawl_search",
                "firecrawl_developer_search",
                "firecrawl_scrape",
            ],
        )
        self.assertEqual(
            FirecrawlMcp(api_key="k").tools,
            ("firecrawl_search", "firecrawl_developer_search", "firecrawl_scrape"),
        )
        self.assertEqual(mcp_cfg["pricing"]["usd_per_credit"], 0.00083)
        self.assertEqual(mcp_cfg["pricing"]["list_usd"], 0.00166)
        self.assertEqual(mcp_cfg["pricing"]["fetch_usd"], 0.00083)
        self.assertIn("firecrawl_mcp+search_only", answer.ARMS)
        self.assertIn("firecrawl_mcp+search_and_fetch", answer.ARMS)

    def test_tool_specs_cap_descriptions_preserve_tail_and_strip_scrape_options(self):
        tail_marker = "Authenticated search combines web results and Alexandria provider matches."
        long_desc = ("Web search guidance. " * 60) + tail_marker
        self.assertGreater(len(long_desc), MAX_TOOL_DESCRIPTION)

        mcp = FirecrawlMcp(api_key="test-key", tools=("firecrawl_search", "firecrawl_scrape"))
        mcp.instructions = "Base server instructions."
        mcp._specs = [
            {
                "name": "firecrawl_search",
                "description": long_desc,
                "inputSchema": {
                    "$schema": "https://json-schema.org/draft/2020-12/schema",
                    "type": "object",
                    "properties": {
                        "query": {"type": "string"},
                        "scrapeOptions": {"type": "object"},
                    },
                    "required": ["query"],
                },
            },
            {
                "name": "firecrawl_scrape",
                "description": ("Scrape " * 250) + "FETCH_TAIL",
                "inputSchema": {"type": "object", "properties": {"url": {"type": "string"}}},
            },
        ]

        search_only_specs = mcp.tool_specs(allow_fetch=False)
        self.assertEqual([s["name"] for s in search_only_specs], ["firecrawl_search"])
        self.assertLessEqual(len(search_only_specs[0]["description"]), MAX_TOOL_DESCRIPTION)
        self.assertNotIn(tail_marker, search_only_specs[0]["description"])
        self.assertNotIn("$schema", search_only_specs[0]["parameters"])
        self.assertNotIn("scrapeOptions", search_only_specs[0]["parameters"]["properties"])

        # scrapeOptions is also stripped in search_and_fetch so fetches go through firecrawl_scrape.
        fetch_specs = mcp.tool_specs(allow_fetch=True)
        self.assertEqual([s["name"] for s in fetch_specs], ["firecrawl_search", "firecrawl_scrape"])
        self.assertNotIn("scrapeOptions", fetch_specs[0]["parameters"]["properties"])

        # Default (FIRECRAWL_MCP_INSTRUCTIONS unset / "0"): omit server initialize instructions,
        # while STILL preserving clipped tool-description overflow tails (and excluding scrape tail in search_only).
        env_without = {k: v for k, v in os.environ.items() if k != "FIRECRAWL_MCP_INSTRUCTIONS"}
        with mock.patch.dict(os.environ, env_without, clear=True):
            instructions_so = mcp.system_instructions(allow_fetch=False)
            self.assertNotIn("Base server instructions.", instructions_so)
            self.assertIn("firecrawl_search (continued):", instructions_so)
            self.assertIn(tail_marker, instructions_so)
            self.assertNotIn("FETCH_TAIL", instructions_so)

            instructions_sf = mcp.system_instructions(allow_fetch=True)
            self.assertNotIn("Base server instructions.", instructions_sf)
            self.assertIn("FETCH_TAIL", instructions_sf)

        # Explicit opt-in (FIRECRAWL_MCP_INSTRUCTIONS=1): include server initialize instructions + overflow tails.
        with mock.patch.dict(os.environ, {"FIRECRAWL_MCP_INSTRUCTIONS": "1"}):
            opted_in = mcp.system_instructions(allow_fetch=False)
            self.assertIn("Base server instructions.", opted_in)
            self.assertIn("firecrawl_search (continued):", opted_in)
            self.assertIn(tail_marker, opted_in)
            self.assertNotIn("FETCH_TAIL", opted_in)

        # Defense-in-depth: call() strips scrapeOptions before sending JSON-RPC.
        sent_bodies: list[dict] = []
        mcp._post = lambda body: (sent_bodies.append(body) or (200, [{"id": body["id"], "result": {"content": [{"type": "text", "text": "{}"}]}}]))
        mcp.call("firecrawl_search", {"query": "workday", "scrapeOptions": {"formats": ["markdown"]}})
        self.assertNotIn("scrapeOptions", sent_bodies[0]["params"]["arguments"])

    def test_budget_mapping_same_turn_batching_empty_results_and_no_remaining_hint(self):
        replies = [
            {"text": "catalogue listing"},                                       # free catalogue (batched on Turn 1)
            {"text": DEV_REPLY_TEXT, "raw": DEV_REPLY_RAW},                      # developer search (1st paid search, 2 cr)
            {"text": "(no results)", "raw": {"structuredContent": {"results": []}}},  # empty developer search (0 hits, 0 cr)
            {"text": "provider error", "is_error": True},                        # errored read (not charged)
            {"text": json.dumps({"markdown": PAGE})},                            # scrape (1st fetch, 1 cr)
            {"text": json.dumps({"creditsCost": 5, "data": {"alexandria": [{"records": [1]}]}})},  # 2nd paid search (5 cr)
            {"text": "catalogue listing 2"},                                     # 2nd free catalogue
        ]
        turns = [
            [
                ("alexandria_library_search", {"command": "ls /library"}),
                ("firecrawl_developer_search", {"query": "Workday Get_Workers", "k": 8}),
            ],
            [("firecrawl_developer_search", {"query": "nonexistent_symbol_xyz", "k": 8})],
            [("alexandria_library_read", {"calls": [{"provider": "dev", "capability": "x"}]})],
            [("firecrawl_scrape", {"url": "https://docs.example.com/a", "formats": ["markdown"]})],
            [("alexandria_library_read", {"calls": [{"provider": "dev", "capability": "y"}]})],
            [("alexandria_library_search", {"command": "ls /library/developer"})],
            [("alexandria_library_search", {"command": "ls"})],                  # 3rd free call -> capped at max_searches=2
            [("firecrawl_search", {"query": "extra"})],                          # search budget exhausted
            [("firecrawl_scrape", {"url": "https://docs.example.com/b"})],       # fetch budget exhausted
            [],
        ]
        run, llm, backend = run_lane(replies, turns, max_searches=2, max_fetches=1, allow_search=True, allow_fetch=True)
        self.assertIsNone(run.error)
        self.assertEqual([t["name"] for t in llm.requests[0]["tools"]], [
            "firecrawl_search",
            "firecrawl_developer_search",
            "alexandria_library_search",
            "alexandria_library_read",
            "firecrawl_scrape",
        ])

        system_msgs = [m["content"] for m in llm.requests[0]["input"] if m.get("role") == "system"]
        self.assertTrue(any("same turn alongside search calls" in m for m in system_msgs))
        self.assertTrue(any("firecrawl_developer_search" in m for m in system_msgs))
        self.assertTrue(any("calls list counts as one search" in m for m in system_msgs))

        shown = shown_outputs(llm)
        for out in shown:
            self.assertNotIn("budget", out)
        self.assertEqual(shown[0], {"tool": "alexandria_library_search", "result": "catalogue listing"})
        self.assertEqual(shown[1]["tool"], "firecrawl_developer_search")
        self.assertEqual(shown[3], {"tool": "alexandria_library_read", "error": "provider error"})
        self.assertEqual(len(shown[4]["result"]), search.DEFAULT_MAX_FETCH_CHARS)
        self.assertEqual(
            [s["error"] for s in shown[7:]],
            [
                "catalogue budget exhausted; answer now",
                "search budget exhausted; answer now",
                "fetch budget exhausted; answer now",
            ],
        )

        self.assertEqual(
            [(s.n_queries, s.n_hits, s.unbilled, s.cost_usd) for s in run.searches],
            [
                (0, 0, True, 0.0),                       # free catalogue
                (1, 1, False, round(2 * 0.00083, 6)),    # developer search (k=8 -> 2 credits)
                (1, 0, True, 0.0),                       # empty developer search (0 hits, 0 credits)
                (1, 0, False, 0.0),                      # errored alexandria read
                (1, 1, False, round(5 * 0.00083, 6)),    # alexandria read (5 credits)
                (0, 0, True, 0.0),                       # 2nd free catalogue
            ],
        )
        self.assertEqual(run.searches[1].hit_urls, ["https://developer.workday.com/GetWorkers"])
        self.assertEqual(len(run.fetches), 1)
        self.assertAlmostEqual(run.fetches[0].cost_usd, 0.00083)
        self.assertEqual(len(backend._client.calls), 7)

    def test_c2_alexandria_library_read_charges_len_calls_and_refuses_over_budget(self):
        replies = [
            {"text": json.dumps({"creditsCost": 6, "data": {"alexandria": [{"records": [1]}, {"records": [2]}, {"records": [3]}]}})},
            {"text": json.dumps({"creditsCost": 2, "data": {"alexandria": [{"records": [4]}]}})},
        ]
        turns = [
            [("alexandria_library_read", {"calls": [
                {"provider": "a", "capability": "c1"},
                {"provider": "a", "capability": "c2"},
                {"provider": "a", "capability": "c3"},
            ]})],  # 3 ops of 4 -> 1 left
            [("alexandria_library_read", {"calls": [
                {"provider": "a", "capability": "c4"},
                {"provider": "a", "capability": "c5"},
            ]})],  # 2 ops > 1 left -> refused cleanly without executing
            [("alexandria_library_read", {"calls": [
                {"provider": "a", "capability": "c4"},
            ]})],  # 1 op <= 1 left -> allowed
            [("firecrawl_search", {"query": "over budget"})],  # 0 left -> exhausted
            [],
        ]
        run, llm, backend = run_lane(replies, turns, max_searches=4, max_fetches=0, allow_search=True, allow_fetch=False)
        self.assertIsNone(run.error)
        self.assertEqual(len(backend._client.calls), 2)
        self.assertEqual([(s.n_queries, s.n_hits) for s in run.searches], [(3, 3), (1, 1)])
        shown = shown_outputs(llm)
        self.assertIn("requested 2 capability calls", shown[1]["error"])
        self.assertEqual(shown[3]["error"], "search budget exhausted; answer now")

    def test_c2_limit_and_k_default_and_clamp_to_max_results(self):
        replies = [
            {"text": SEARCH_REPLY},
            {"text": SEARCH_REPLY},
            {"text": DEV_REPLY_TEXT, "raw": DEV_REPLY_RAW},
            {"text": DEV_REPLY_TEXT, "raw": DEV_REPLY_RAW},
        ]
        turns = [
            [("firecrawl_search", {"query": "omitted limit"})],
            [("firecrawl_search", {"query": "huge limit", "limit": 100})],
            [("firecrawl_developer_search", {"query": "omitted k"})],
            [("firecrawl_developer_search", {"query": "huge k", "k": 50})],
            [],
        ]
        run, _, backend = run_lane(
            replies, turns, max_searches=5, max_fetches=0, max_results=8, allow_search=True, allow_fetch=False
        )
        self.assertIsNone(run.error)
        self.assertEqual(backend._client.calls[0][1]["limit"], 8)
        self.assertEqual(backend._client.calls[1][1]["limit"], 8)
        self.assertEqual(backend._client.calls[2][1]["k"], 8)
        self.assertEqual(backend._client.calls[3][1]["k"], 8)
        # All 4 calls stay at 2 credits ($0.00166) under the clamped cap.
        for s in run.searches:
            self.assertAlmostEqual(s.cost_usd, round(2 * 0.00083, 6))

    def test_c5_spec_cache_reuse_connect_ms_and_session_expiry_reconnect(self):
        rpc_methods: list[str] = []
        session_counter = {"n": 0}
        expire_next_call = {"flag": False}

        def fake_post(self_client, body):
            method = body.get("method", "")
            rpc_methods.append(method)
            self_client._last_post_ms = 11
            if method == "initialize":
                session_counter["n"] += 1
                self_client.session_id = f"sess-{session_counter['n']}"
                return 200, [{"id": body["id"], "result": {"instructions": "Server guidance v1"}}]
            if method == "notifications/initialized":
                return 202, [{}]
            if method == "tools/list":
                return 200, [{"id": body["id"], "result": {"tools": [
                    {"name": "firecrawl_search", "description": "Search", "inputSchema": {"type": "object", "properties": {}}},
                ]}}]
            if method == "tools/call":
                if expire_next_call["flag"]:
                    expire_next_call["flag"] = False
                    return 404, [{"error": {"message": "Session expired"}}]
                return 200, [{"id": body["id"], "result": {"content": [{"type": "text", "text": SEARCH_REPLY}]}}]
            raise AssertionError(f"unexpected method {method}")

        with mock.patch.object(FirecrawlMcp, "_post", fake_post):
            c1 = FirecrawlMcp(api_key="fc-test-key", tools=("firecrawl_search",))
            c1.connect()
            self.assertEqual(rpc_methods, ["initialize", "notifications/initialized", "tools/list"])
            self.assertEqual(c1.connect_ms, 33)
            self.assertEqual(c1.session_id, "sess-1")

            # Second instance reuses cached specs & session with zero handshake RPCs.
            c2 = FirecrawlMcp(api_key="fc-test-key", tools=("firecrawl_search",))
            c2.connect()
            self.assertEqual(len(rpc_methods), 3)
            self.assertEqual(c2.connect_ms, 0)
            self.assertEqual(c2.session_id, "sess-1")

            # Expired cached session triggers one transparent reconnect and succeeds.
            expire_next_call["flag"] = True
            res = c2.call("firecrawl_search", {"query": "workday"})
            self.assertFalse(res.is_error)
            self.assertEqual(c2.session_id, "sess-2")
            self.assertEqual(c2.connect_ms, 33)
            self.assertEqual(
                rpc_methods,
                [
                    "initialize", "notifications/initialized", "tools/list",
                    "tools/call",
                    "initialize", "notifications/initialized", "tools/list",
                    "tools/call",
                ],
            )

    def test_c6_metadata_credits_extraction_and_missing_credits_warning(self):
        # Root, metadata, data.metadata, and data.alexandria[].metadata
        self.assertEqual(agent._mcp_credits(json.dumps({"metadata": {"creditsUsed": 3}}), "firecrawl_scrape"), 3.0)
        self.assertEqual(agent._mcp_credits(json.dumps({"data": {"metadata": {"creditsUsed": 4}}}), "firecrawl_scrape"), 4.0)
        self.assertEqual(
            agent._mcp_credits(
                json.dumps({"data": {"alexandria": [{"metadata": {"creditsCost": 5}}, {"creditsUsed": 2}]}}),
                "alexandria_library_read",
            ),
            7.0,
        )
        # Missing credits on paid variable tool sets missing_credits=True and warns + flags answer facts.
        credits, missing = agent._mcp_credits_detail(
            json.dumps({"data": {"alexandria": [{"records": [{"id": 1}]}]}}),
            "alexandria_library_read",
            n_hits=1,
        )
        self.assertEqual(credits, 0.0)
        self.assertTrue(missing)

        backend = search.FirecrawlMcpBackend()
        backend._client = FakeMcp(backend, [
            {"text": json.dumps({"data": {"alexandria": [{"records": [{"id": 1}]}]}})},
        ], connect_ms=42)
        llm = FakeLlm([
            [("alexandria_library_read", {"calls": [{"provider": "dev", "capability": "a"}]})],
            [],
        ])
        question_row = json.loads((answer.HERE.parent / "data" / "questions.jsonl").read_text().splitlines()[0])
        with (
            warnings.catch_warnings(record=True) as caught,
            mock.patch.object(agent, "get_backend", return_value=backend),
            mock.patch.object(answer, "make_llm_client", return_value=llm),
        ):
            warnings.simplefilter("always")
            out = answer.answer(question_row, "firecrawl_mcp+search_only", dry=False)
        self.assertTrue(any("without reported credits" in str(w.message) for w in caught))
        self.assertTrue(out["facts"].get("vendor_cost_incomplete"))
        # C5: honest connect latency included in search_ms (7ms tool call + 42ms connect = 49ms)
        self.assertEqual(out["facts"]["mcp_connect_ms"], 42)
        self.assertEqual(out["facts"]["search_ms"], 49)

    def test_c7_sse_parsing_unicode_separators_keepalives_and_keyless_auth_error(self):
        # U+2028 / U+2029 inside JSON string + CRLF + non-JSON keepalives + [DONE]
        sse = (
            ": keepalive comment\r\n"
            "event: message\r\n"
            "data: [DONE]\r\n"
            "data: not-json-heartbeat\r\n"
            'data: {"id": 1, "result": {"text": "line1\u2028line2\u2029line3"}}\r\n\r\n'
        )
        msgs = parse_sse_messages(sse)
        self.assertEqual(len(msgs), 1)
        self.assertEqual(msgs[0]["result"]["text"], "line1\u2028line2\u2029line3")

        # Keyless 3-tool response on HTTP 200 raises McpAuthError -> auth_configuration (401)
        def fake_keyless_post(self_client, body):
            method = body.get("method", "")
            self_client._last_post_ms = 5
            if method == "initialize":
                return 200, [{"id": body["id"], "result": {"instructions": "keyless"}}]
            if method == "notifications/initialized":
                return 202, [{}]
            if method == "tools/list":
                return 200, [{"id": body["id"], "result": {"tools": [
                    {"name": "firecrawl_search", "description": "s"},
                    {"name": "firecrawl_scrape", "description": "s"},
                    {"name": "firecrawl_parse", "description": "s"},
                ]}}]
            raise AssertionError(method)

        with mock.patch.object(FirecrawlMcp, "_post", fake_keyless_post):
            client = FirecrawlMcp(api_key="fc-bad-key")
            with self.assertRaises(McpAuthError):
                client.connect()

        # Authenticated tool list with firecrawl_developer_search and NO alexandria_* tools succeeds cleanly
        # when alexandria_* is not in self.tools (default lean 3-tool surface).
        def fake_lean_auth_post(self_client, body):
            method = body.get("method", "")
            self_client._last_post_ms = 5
            if method == "initialize":
                return 200, [{"id": body["id"], "result": {"instructions": "auth"}}]
            if method == "notifications/initialized":
                return 202, [{}]
            if method == "tools/list":
                return 200, [{"id": body["id"], "result": {"tools": [
                    {"name": "firecrawl_search", "description": "s"},
                    {"name": "firecrawl_developer_search", "description": "dev"},
                    {"name": "firecrawl_scrape", "description": "scrape"},
                ]}}]
            raise AssertionError(method)

        with mock.patch.object(FirecrawlMcp, "_post", fake_lean_auth_post):
            ok_client = FirecrawlMcp(api_key="fc-good-key")
            ok_client.connect()
            self.assertEqual([t["name"] for t in ok_client.tool_specs(allow_fetch=False)], [
                "firecrawl_search",
                "firecrawl_developer_search",
            ])
            self.assertEqual([t["name"] for t in ok_client.tool_specs(allow_fetch=True)], [
                "firecrawl_search",
                "firecrawl_developer_search",
                "firecrawl_scrape",
            ])

        # Requesting alexandria_* explicitly when server omits it still raises McpAuthError.
        with mock.patch.object(FirecrawlMcp, "_post", fake_lean_auth_post):
            alex_client = FirecrawlMcp(
                api_key="fc-good-key-no-alex",
                tools=("firecrawl_search", "alexandria_library_search"),
            )
            with self.assertRaises(McpAuthError):
                alex_client.connect()

        # Verify run_agent records McpAuthError as auth_configuration + HTTP 401
        backend = search.FirecrawlMcpBackend()
        bad_client = FirecrawlMcp(api_key="fc-bad-key")
        backend._client = bad_client
        with (
            mock.patch.object(FirecrawlMcp, "_post", fake_keyless_post),
            mock.patch.object(agent, "get_backend", return_value=backend),
        ):
            run = agent.run_agent(
                "q",
                client=FakeLlm([]),
                backend_name="firecrawl_mcp",
                model="gpt-6-sol",
                reasoning_effort="medium",
                max_turns=4,
                max_searches=2,
                max_fetches=0,
                max_results=8,
                system="s",
                allow_search=True,
                allow_fetch=False,
                text_format={"type": "text"},
            )
        self.assertIsNotNone(run.error)
        self.assertEqual(run.searches[0].failure_class, "auth_configuration")
        self.assertEqual(run.searches[0].http_status, 401)

    def test_c8_probe_and_answer_record_mcp_schema_and_instruction_hashes(self):
        c1 = FirecrawlMcp(api_key="fc-k1", tools=("firecrawl_search",))
        c1.instructions = "Instructions v1"
        c1._specs = [{"name": "firecrawl_search", "description": "Desc v1", "inputSchema": {"type": "object"}}]
        fp1 = c1.fingerprint()
        self.assertEqual(len(fp1["mcp_instructions_sha256"]), 64)
        self.assertEqual(len(fp1["mcp_tools_sha256"]), 64)

        c2 = FirecrawlMcp(api_key="fc-k1", tools=("firecrawl_search",))
        c2.instructions = "Instructions v2"
        c2._specs = [{"name": "firecrawl_search", "description": "Desc v2", "inputSchema": {"type": "object"}}]
        fp2 = c2.fingerprint()
        self.assertNotEqual(fp1["mcp_instructions_sha256"], fp2["mcp_instructions_sha256"])
        self.assertNotEqual(fp1["mcp_tools_sha256"], fp2["mcp_tools_sha256"])

        # Offline probe stays deterministic and lists mcp_url/mcp_tools/hash keys; live_mcp=True populates hashes.
        offline = answer.probe("firecrawl_mcp+search_only")
        self.assertEqual(offline["mcp_url"], "https://mcp.firecrawl.dev/v2/mcp")
        self.assertIn("mcp_instructions_sha256", offline)
        self.assertIn("mcp_tools_sha256", offline)
        self.assertIsNone(offline["mcp_instructions_sha256"])

        live_backend = search.FirecrawlMcpBackend()
        live_backend._client = FakeMcp(live_backend, [])
        real_get_backend = search.get_backend
        calls = {"n": 0}

        def get_backend_side_effect(name):
            calls["n"] += 1
            return live_backend if calls["n"] == 2 else real_get_backend(name)

        with mock.patch.object(search, "get_backend", side_effect=get_backend_side_effect):
            live_probed = answer.probe("firecrawl_mcp+search_only", live_mcp=True)
        self.assertEqual(live_probed["mcp_instructions_sha256"], "a" * 64)
        self.assertEqual(live_probed["mcp_tools_sha256"], "b" * 64)

    def test_search_only_omits_scrape_and_http_503_is_vendor_fault(self):
        run, llm, backend = run_lane(
            [{"raise": "503 for mcp", "status": 503}],
            [[("firecrawl_search", {"query": "workday"})], []],
            max_searches=2,
            max_fetches=0,
            allow_search=True,
            allow_fetch=False,
        )
        self.assertEqual([t["name"] for t in llm.requests[0]["tools"]], [
            "firecrawl_search",
            "firecrawl_developer_search",
            "alexandria_library_search",
            "alexandria_library_read",
        ])
        self.assertEqual(run.error, "RuntimeError: 503 for mcp")
        self.assertEqual(run.searches[0].failure_class, "vendor_server")
        self.assertEqual(
            shown_outputs(llm)[0],
            {"tool": "firecrawl_search", "error": "firecrawl_search failed (vendor_server, HTTP 503)"},
        )
        self.assertEqual(backend.tool_kind("firecrawl_scrape"), "fetch")
        self.assertEqual(backend.tool_kind("firecrawl_developer_search"), "search")
        self.assertEqual(backend.tool_kind("alexandria_library_search"), "catalogue")

    def test_http_200_revoked_key_and_out_of_credits_stop_attempt(self):
        run_auth, _, _ = run_lane(
            [{"text": "API key is invalid or revoked", "is_error": True, "status": 200}],
            [[("firecrawl_search", {"query": "workday"})], []],
            max_searches=2,
            max_fetches=0,
            allow_search=True,
            allow_fetch=False,
        )
        self.assertEqual(run_auth.error, "API key is invalid or revoked")
        self.assertEqual(run_auth.searches[0].failure_class, "auth_configuration")

        run_billing, _, _ = run_lane(
            [{"text": "Insufficient credits to perform this request", "is_error": True, "status": 200}],
            [[("firecrawl_search", {"query": "workday"})], []],
            max_searches=2,
            max_fetches=0,
            allow_search=True,
            allow_fetch=False,
        )
        self.assertEqual(run_billing.error, "Insufficient credits to perform this request")
        self.assertEqual(run_billing.searches[0].failure_class, "account_billing")

    def test_mcp_credits_extraction_and_fallbacks(self):
        self.assertEqual(agent._mcp_credits(json.dumps({"creditsUsed": 2}), "firecrawl_search"), 2.0)
        self.assertEqual(agent._mcp_credits(json.dumps({"creditsUsed": 0}), "firecrawl_search"), 0.0)
        self.assertEqual(agent._mcp_credits(json.dumps({"creditsCost": 7}), "alexandria_library_read"), 7.0)
        self.assertEqual(agent._mcp_credits(json.dumps({"credits_used": 9}), "alexandria_library_read"), 9.0)
        self.assertEqual(agent._mcp_credits(json.dumps({"credits": 12}), "people_company_search"), 12.0)
        self.assertEqual(
            agent._mcp_credits(
                json.dumps({"data": {"alexandria": [{"creditsCost": 3}, {"creditsUsed": 4}]}}),
                "alexandria_library_read",
            ),
            7.0,
        )
        self.assertEqual(
            agent._mcp_credits(
                json.dumps({"providers": [{"name": "a", "credits": 3}, {"name": "b", "credits": 4}]}),
                "people_company_search",
            ),
            7.0,
        )
        self.assertEqual(
            agent._mcp_credits("summary text", "firecrawl_search", raw={"structuredContent": {"creditsUsed": 6}}),
            6.0,
        )
        self.assertEqual(agent._mcp_credits("some markdown", "firecrawl_developer_search", arguments={"k": 8}, n_hits=3), 2.0)
        self.assertEqual(agent._mcp_credits("some markdown", "firecrawl_developer_search", arguments={"k": 20}, n_hits=12), 4.0)
        self.assertEqual(agent._mcp_credits("(no results)", "firecrawl_developer_search", arguments={"k": 10}, n_hits=0), 0.0)
        self.assertEqual(agent._mcp_credits("# Page", "firecrawl_scrape", n_hits=1), 1.0)

    def test_answer_exact_billing_probe_digest_and_latency_replay(self):
        backend = search.FirecrawlMcpBackend()
        backend._client = FakeMcp(backend, [
            {"text": "catalogue listing"},
            {"text": SEARCH_REPLY},  # 2 credits
            {"text": json.dumps({"creditsCost": 5, "data": {"alexandria": [{"records": [1]}]}})},  # 5 credits
            {"text": json.dumps({"markdown": "# Docs"})},  # 1 credit scrape
        ])
        llm = FakeLlm([
            [("alexandria_library_search", {"command": "ls /library"}), ("firecrawl_search", {"query": "Workday"})],
            [("alexandria_library_read", {"calls": [{"provider": "dev", "capability": "a"}]})],
            [("firecrawl_scrape", {"url": "https://docs.example.com/a", "formats": ["markdown"]})],
            [],
        ])
        question_row = json.loads(
            (answer.HERE.parent / "data" / "questions.jsonl").read_text().splitlines()[0]
        )
        with (
            mock.patch.object(agent, "get_backend", return_value=backend),
            mock.patch.object(answer, "make_llm_client", return_value=llm),
        ):
            out = answer.answer(question_row, "firecrawl_mcp+search_and_fetch", dry=False)
        self.assertEqual(out["status"], "ok")
        self.assertAlmostEqual(out["facts"]["vendor_cost_usd"], round(8 * 0.00083, 6))
        self.assertEqual(out["facts"]["mcp_instructions_sha256"], "a" * 64)
        self.assertEqual(out["facts"]["mcp_tools_sha256"], "b" * 64)
        self.assertNotIn("vendor_cost_incomplete", out["facts"])

        for arm in ("firecrawl_mcp+search_only", "firecrawl_mcp+search_and_fetch"):
            probed = answer.probe(arm)
            self.assertEqual(probed["mcp_tools"], list(backend.tools))
            self.assertTrue(probed["sent"])
            self.assertEqual(probed["sent"][0]["url"], "https://mcp.firecrawl.dev/v2/mcp")
            self.assertEqual(len(answer.digest(arm)), 64)

        replay_backend = search.FirecrawlMcpBackend()
        replay_backend._client = FakeMcp(replay_backend, [
            {"text": DEV_REPLY_TEXT, "raw": DEV_REPLY_RAW},
        ])
        recorded_q = json.dumps({"tool": "firecrawl_developer_search", "arguments": {"query": "Workday", "k": 8}})
        replayed = latency.timed_call(replay_backend, recorded_q)
        self.assertEqual(replayed["status"], "ok")
        self.assertEqual(replayed["n_hits"], 1)
        self.assertEqual(replayed["latency_ms"], 7)


if __name__ == "__main__":
    unittest.main()
