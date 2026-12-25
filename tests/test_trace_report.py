"""Offline unit tests for judge/trace_report.py."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from judge.trace_report import TURNS_SPENT_PREFIX, TraceReportError, analyze_trace, build_trace_report, main


def _write_run(
    root: Path,
    run_id: str,
    *,
    setups: dict[str, str],
    answers: list[dict],
    traces: list[dict],
    judged: list[dict],
) -> Path:
    run_dir = root / run_id
    (run_dir / "judged").mkdir(parents=True, exist_ok=True)
    meta = {"id": run_id, "set_sha256": "sha-1", "setups": {arm: {"digest": d} for arm, d in setups.items()}}
    (run_dir / "run.json").write_text(json.dumps(meta), encoding="utf-8")
    (run_dir / "answers.jsonl").write_text("".join(json.dumps(r) + "\n" for r in answers), encoding="utf-8")
    (run_dir / "traces.jsonl").write_text("".join(json.dumps(r) + "\n" for r in traces), encoding="utf-8")
    (run_dir / "judged" / "1.jsonl").write_text("".join(json.dumps(r) + "\n" for r in judged), encoding="utf-8")
    return run_dir


class TraceReportTests(unittest.TestCase):
    def test_analyze_trace_extracts_signals(self) -> None:
        trace = [
            {"role": "system", "content": "sys"},
            {"type": "function_call", "call_id": "c1", "name": "web_search", "arguments": '{"query": "Workday REST"}'},
            {"type": "function_call_output", "call_id": "c1", "output": '{"results": []}'},
            {"type": "function_call", "call_id": "c2", "name": "web_search", "arguments": '{"query": "workday  rest"}'},
            {"type": "function_call_output", "call_id": "c2", "output": '{"error": "search budget exhausted; answer now"}'},
            {"type": "function_call", "call_id": "c3", "name": "web_fetch", "arguments": '{"url": "https://example.com"}'},
            {"type": "function_call_output", "call_id": "c3", "output": '{"error": "fetch budget exhausted; answer now"}'},
            {"role": "user", "content": f"{TURNS_SPENT_PREFIX} Answer now."},
        ]
        signals = analyze_trace(trace)
        self.assertEqual(signals["search_calls"], 2)
        self.assertEqual(signals["fetch_calls"], 1)
        self.assertEqual(signals["duplicate_queries"], 1)
        self.assertEqual(signals["empty_searches"], 1)
        self.assertEqual(signals["tool_errors"], 2)
        self.assertTrue(signals["turns_spent"])
        self.assertTrue(signals["search_budget_exhausted"])
        self.assertTrue(signals["fetch_budget_exhausted"])

    def test_build_trace_report_and_cli_outputs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            answers = [
                {
                    "setup": "exa_fast",
                    "digest": "d1",
                    "question": "q1",
                    "repeat": 0,
                    "asked_at": "2026-12-12T00:00:01Z",
                    "status": "ok",
                    "cost_usd": 0.10,
                    "answer": "GET /v1/workers",
                },
                {
                    "setup": "exa_fast",
                    "digest": "d1",
                    "question": "q2",
                    "repeat": 0,
                    "asked_at": "2026-12-12T00:00:02Z",
                    "status": "ok",
                    "cost_usd": 0.20,
                    "answer": "GET /v1/wrong",
                },
                {
                    "setup": "exa_fast",
                    "digest": "d1",
                    "question": "q3",
                    "repeat": 0,
                    "asked_at": "2026-12-12T00:00:03Z",
                    "status": "infra_error",
                    "vendor_fault": False,
                    "cost_usd": 0.02,
                    "answer": "",
                },
            ]
            traces = [
                {
                    "setup": "exa_fast",
                    "question": "q1",
                    "repeat": 0,
                    "asked_at": "2026-12-12T00:00:01Z",
                    "trace": [
                        {"type": "function_call", "call_id": "1", "name": "web_search", "arguments": '{"query": "workers"}'},
                        {"type": "function_call_output", "call_id": "1", "output": '{"results": [{"url": "https://a"}]}'},
                    ],
                },
                {
                    "setup": "exa_fast",
                    "question": "q2",
                    "repeat": 0,
                    "asked_at": "2026-12-12T00:00:02Z",
                    "trace": [
                        {"type": "function_call", "call_id": "2", "name": "web_search", "arguments": '{"query": "bad"}'},
                        {"type": "function_call_output", "call_id": "2", "output": '{"results": []}'},
                        {"type": "function_call", "call_id": "3", "name": "web_search", "arguments": '{"query": "bad"}'},
                        {"type": "function_call_output", "call_id": "3", "output": '{"results": []}'},
                    ],
                },
                {
                    "setup": "exa_fast",
                    "question": "q3",
                    "repeat": 0,
                    "asked_at": "2026-12-12T00:00:03Z",
                    "trace": [],
                },
            ]
            judged = [
                {"setup": "exa_fast", "question": "q1", "repeat": 0, "passed": True},
                {"setup": "exa_fast", "question": "q2", "repeat": 0, "passed": False},
                {"setup": "exa_fast", "question": "q3", "repeat": 0, "passed": False},
            ]
            run_dir = _write_run(root, "r1", setups={"exa_fast": "d1"}, answers=answers, traces=traces, judged=judged)
            report = build_trace_report(run_dir)
            exa = report["setups"]["exa_fast"]
            self.assertEqual(exa["passed"], 1)
            self.assertEqual(exa["failed"], 2)
            self.assertEqual(exa["cost_per_pass_usd"], 0.32)
            self.assertEqual(exa["avg_searches_passed"], 1.0)
            self.assertEqual(exa["avg_searches_failed"], 1.0)
            self.assertEqual(exa["total_duplicate_queries"], 1)
            self.assertEqual(exa["empty_search_calls"], 2)
            self.assertEqual(exa["failure_reasons"], {"infra_ours": 1, "wrong_call_or_fields": 1})

            out_json = root / "out" / "trace_report.json"
            self.assertEqual(main([str(run_dir), "--json", "--out", str(out_json)]), 0)
            self.assertEqual(json.loads(out_json.read_text(encoding="utf-8"))["run_id"], "r1")

    def test_missing_traces_returns_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run_dir = _write_run(root, "r2", setups={}, answers=[], traces=[], judged=[])
            (run_dir / "traces.jsonl").unlink()
            with self.assertRaisesRegex(TraceReportError, "missing"):
                build_trace_report(run_dir)
            self.assertEqual(main([str(run_dir)]), 2)


if __name__ == "__main__":
    unittest.main()
