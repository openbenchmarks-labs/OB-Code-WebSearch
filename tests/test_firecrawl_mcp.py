"""Offline unit tests for the firecrawl_mcp (Scout + Alexandria) setup.

Run with:
    .venv/bin/python -B -m unittest discover -s tests
"""

from __future__ import annotations

import json
import os
import unittest
from types import SimpleNamespace
from unittest import mock

from harness import agent, answer, latency, search
from harness.firecrawl_mcp import MAX_TOOL_DESCRIPTION, FirecrawlMcp, McpCall

PAGE = "# Workday docs\n" + "x" * 20_000
SEARCH_REPLY = json.dumps({
    "creditsUsed": 2,
    "data": {"web": [{"url": "https://docs.example.com/a", "title": "A", "description": "d"}]},
})
DEV_REPLY_TEXT = "## [doc:https://developer.workday.com/GetWorkers] (doc) Get Workers\nhttps://developer.workday.com/GetWorkers\n<wd:Get_Workers_Request>"
DEV_REPLY_RAW = {"structuredContent": {"results": [{"id": "doc:1", "url": "https://developer.workday.com/GetWorkers", "title": "Get Workers"}]}}


class FakeMcp:
    """Fake FirecrawlMcp with scripted replies and no network; leaves vendor meta on backend like vendor_call."""

    def __init__(self, backend, replies):
        self.backend = backend
        self.replies = list(replies)
        self.calls: list[tuple[str, dict]] = []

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


def run_lane(replies, turns, **limits):
    backend = search.FirecrawlMcpBackend()
    backend._client = FakeMcp(backend, replies)
    llm = FakeLlm(turns)
    with mock.patch.object(agent, "get_backend", return_value=backend):
        run = agent.run_agent(
            "Find Workday Get_Workers request",
            client=llm,
            backend_name="firecrawl_mcp",
            model="gpt-6-sol",
            reasoning_effort="medium",
            max_turns=12,
            max_results=8,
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
                "alexandria_library_search",
                "alexandria_library_read",
            ],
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

        instructions_so = mcp.system_instructions(allow_fetch=False)
        self.assertIn("Base server instructions.", instructions_so)
        self.assertIn("firecrawl_search (continued):", instructions_so)
        self.assertIn(tail_marker, instructions_so)
        self.assertNotIn("FETCH_TAIL", instructions_so)

        instructions_sf = mcp.system_instructions(allow_fetch=True)
        self.assertIn("FETCH_TAIL", instructions_sf)

        with mock.patch.dict(os.environ, {"FIRECRAWL_MCP_INSTRUCTIONS": "0"}):
            self.assertEqual(mcp.system_instructions(allow_fetch=True), "")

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

        # Verify system messages include server instructions and same-turn batching guidance without remaining budget count.
        system_msgs = [m["content"] for m in llm.requests[0]["input"] if m.get("role") == "system"]
        self.assertTrue(any("same turn alongside search calls" in m for m in system_msgs))
        self.assertTrue(any("firecrawl_developer_search" in m for m in system_msgs))

        shown = shown_outputs(llm)
        # No remaining-budget field in any tool output (matches upstream OB-Code-WebSearch policy).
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

        # Verify search records: (n_queries, n_hits, unbilled, cost_usd)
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
        # Developer Index fallback: 2 credits per 10 results rounded up, 0 when empty
        self.assertEqual(agent._mcp_credits("some markdown", "firecrawl_developer_search", arguments={"k": 8}, n_hits=3), 2.0)
        self.assertEqual(agent._mcp_credits("some markdown", "firecrawl_developer_search", arguments={"k": 20}, n_hits=12), 4.0)
        self.assertEqual(agent._mcp_credits("(no results)", "firecrawl_developer_search", arguments={"k": 10}, n_hits=0), 0.0)
        # Scrape fallback: 1 credit
        self.assertEqual(agent._mcp_credits("# Page", "firecrawl_scrape", n_hits=1), 1.0)

    def test_answer_exact_billing_probe_digest_and_latency_replay(self):
        # 1. End-to-end answer() billing with mocked LLM and MCP backend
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
        # 0 (catalogue) + 2 (search) + 5 (alexandria_read) + 1 (scrape) = 8 credits * $0.00083 = $0.00664
        self.assertAlmostEqual(out["facts"]["vendor_cost_usd"], round(8 * 0.00083, 6))

        # 2. probe() and digest() work offline for both arms and capture mcp_tools
        for arm in ("firecrawl_mcp+search_only", "firecrawl_mcp+search_and_fetch"):
            probed = answer.probe(arm)
            self.assertEqual(probed["mcp_tools"], list(backend.tools))
            self.assertTrue(probed["sent"])
            self.assertEqual(probed["sent"][0]["url"], "https://mcp.firecrawl.dev/v2/mcp")
            self.assertEqual(len(answer.digest(arm)), 64)

        # 3. latency.timed_call replays recorded MCP JSON queries cleanly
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
