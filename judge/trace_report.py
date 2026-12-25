"""Analyze saved agent traces (`traces.jsonl`) alongside answers and grades offline.

Reads `run.json`, `answers.jsonl`, `traces.jsonl`, and `judged/1.jsonl` from a run
folder to summarize why setups fail or waste budget: turn/search/fetch budget
exhaustion, duplicate search queries, empty searches, tool errors, searches per
pass vs fail, and cost per passed answer. Performs no network calls.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

TURNS_SPENT_PREFIX = "No turns are left for tools."


class TraceReportError(RuntimeError):
    """Raised when a run directory or required trace artifact is missing or malformed."""


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    """Read complete JSONL rows, ignoring an incomplete trailing line."""
    if not path.is_file():
        return []
    lines = path.read_text(encoding="utf-8").split("\n")
    rows: list[dict[str, Any]] = []
    for lineno, line in enumerate(lines[:-1], start=1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise TraceReportError(f"{path}:{lineno}: malformed JSONL ({exc.msg})") from exc
        if not isinstance(row, dict):
            raise TraceReportError(f"{path}:{lineno}: expected JSON object")
        rows.append(row)
    return rows


def _extract_queries(raw_args: Any) -> list[str]:
    if isinstance(raw_args, str):
        try:
            args = json.loads(raw_args)
        except json.JSONDecodeError:
            return []
    elif isinstance(raw_args, dict):
        args = raw_args
    else:
        return []
    if not isinstance(args, dict):
        return []
    queries: list[str] = []
    if isinstance(args.get("query"), str) and args["query"].strip():
        queries.append(args["query"].strip())
    if isinstance(args.get("queries"), list):
        queries.extend(q.strip() for q in args["queries"] if isinstance(q, str) and q.strip())
    return queries


def _parse_json_obj(raw: Any) -> dict[str, Any] | None:
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str):
        try:
            val = json.loads(raw)
        except json.JSONDecodeError:
            return None
        return val if isinstance(val, dict) else None
    return None


def analyze_trace(trace: list[Any]) -> dict[str, Any]:
    """Extract tool-use, duplicate-query, and budget signals from one transcript."""
    call_names: dict[str, str] = {}
    search_calls = 0
    fetch_calls = 0
    seen_queries: set[str] = set()
    duplicate_queries = 0
    turns_spent = False
    search_budget_exhausted = False
    fetch_budget_exhausted = False
    tool_errors = 0
    empty_searches = 0

    for item in trace:
        if not isinstance(item, dict):
            continue
        if item.get("role") == "user" and str(item.get("content") or "").startswith(TURNS_SPENT_PREFIX):
            turns_spent = True
            continue
        item_type = item.get("type")
        if item_type == "function_call":
            name = str(item.get("name") or "")
            call_id = str(item.get("call_id") or "")
            if call_id:
                call_names[call_id] = name
            if name == "web_search":
                search_calls += 1
                for q in _extract_queries(item.get("arguments")):
                    norm = " ".join(q.lower().split())
                    if norm in seen_queries:
                        duplicate_queries += 1
                    else:
                        seen_queries.add(norm)
            elif name == "web_fetch":
                fetch_calls += 1
        elif item_type == "function_call_output":
            payload = _parse_json_obj(item.get("output"))
            if payload is None:
                continue
            err = payload.get("error")
            if err:
                tool_errors += 1
                err_low = str(err).lower()
                if "search budget exhausted" in err_low:
                    search_budget_exhausted = True
                elif "fetch budget exhausted" in err_low:
                    fetch_budget_exhausted = True
            elif call_names.get(str(item.get("call_id") or "")) == "web_search":
                hits = payload.get("results") if "results" in payload else payload.get("hits")
                if isinstance(hits, list) and len(hits) == 0:
                    empty_searches += 1

    return {
        "search_calls": search_calls,
        "fetch_calls": fetch_calls,
        "duplicate_queries": duplicate_queries,
        "turns_spent": turns_spent,
        "search_budget_exhausted": search_budget_exhausted,
        "fetch_budget_exhausted": fetch_budget_exhausted,
        "tool_errors": tool_errors,
        "empty_searches": empty_searches,
    }


def _classify_failure(row: dict[str, Any], signals: dict[str, Any]) -> str:
    status = row.get("status")
    if status == "infra_error":
        return "infra_vendor_fault" if row.get("vendor_fault") else "infra_ours"
    if status in ("vendor_error", "vendor_empty"):
        return str(status)
    if signals["turns_spent"]:
        return "turns_spent"
    if signals["search_budget_exhausted"]:
        return "search_budget_exhausted"
    if not str(row.get("answer") or "").strip():
        return "no_answer_text"
    return "wrong_call_or_fields"


def _avg(xs: list[int | float]) -> float | None:
    return round(sum(xs) / len(xs), 2) if xs else None


def build_trace_report(run_dir: Path) -> dict[str, Any]:
    """Summarize trace effectiveness and failure modes per setup for a run directory."""
    if not run_dir.is_dir():
        raise TraceReportError(f"run directory not found: {run_dir}")
    meta_path = run_dir / "run.json"
    traces_path = run_dir / "traces.jsonl"
    judged_path = run_dir / "judged" / "1.jsonl"
    for req in (meta_path, traces_path, judged_path):
        if not req.is_file():
            raise TraceReportError(f"missing {req}")
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise TraceReportError(f"{meta_path}: malformed JSON ({exc.msg})") from exc

    setups = meta.get("setups") or {}
    answers: dict[tuple[str, str, int], dict[str, Any]] = {}
    for row in _read_jsonl(run_dir / "answers.jsonl"):
        arm = row.get("setup")
        if arm in setups and row.get("digest") == setups[arm].get("digest"):
            answers[(arm, row["question"], int(row.get("repeat", 0)))] = row

    traces_by_asked: dict[tuple[str, str, int, str], list[Any]] = {}
    traces_latest: dict[tuple[str, str, int], list[Any]] = {}
    for row in _read_jsonl(traces_path):
        key3 = (row["setup"], row["question"], int(row.get("repeat", 0)))
        tr = row.get("trace")
        if isinstance(tr, list):
            traces_latest[key3] = tr
            if row.get("asked_at"):
                traces_by_asked[(row["setup"], row["question"], int(row.get("repeat", 0)), str(row["asked_at"]))] = tr

    grades: dict[tuple[str, str, int], bool | None] = {}
    for row in _read_jsonl(judged_path):
        key3 = (row["setup"], row["question"], int(row.get("repeat", 0)))
        grades[key3] = None if row.get("passed") is None else bool(row["passed"])

    by_arm: dict[str, list[tuple[dict[str, Any], bool | None, dict[str, Any]]]] = defaultdict(list)
    for key3, ans in sorted(answers.items()):
        arm, qid, rep = key3
        tr = traces_by_asked.get((arm, qid, rep, str(ans.get("asked_at") or ""))) or traces_latest.get(key3) or []
        by_arm[arm].append((ans, grades.get(key3), analyze_trace(tr)))

    setups_out: dict[str, Any] = {}
    for arm in sorted(by_arm):
        entries = by_arm[arm]
        passed_entries = [(a, s) for a, g, s in entries if g is True]
        failed_entries = [(a, s) for a, g, s in entries if g is False]
        ungraded = sum(1 for _, g, _ in entries if g is None)

        costs = [float(a["cost_usd"]) for a, _, _ in entries if isinstance(a.get("cost_usd"), (int, float))]
        total_cost = round(sum(costs), 4)
        n_passed = len(passed_entries)
        n_failed = len(failed_entries)
        n_graded = n_passed + n_failed

        failure_reasons = Counter(_classify_failure(a, s) for a, s in failed_entries)
        all_signals = [s for _, _, s in entries]

        setups_out[arm] = {
            "answers": len(entries),
            "passed": n_passed,
            "failed": n_failed,
            "ungraded": ungraded,
            "pass_rate": round(n_passed / n_graded, 4) if n_graded else None,
            "total_cost_usd": total_cost,
            "cost_per_pass_usd": round(total_cost / n_passed, 4) if n_passed else None,
            "avg_searches_passed": _avg([s["search_calls"] for _, s in passed_entries]),
            "avg_searches_failed": _avg([s["search_calls"] for _, s in failed_entries]),
            "avg_fetches_passed": _avg([s["fetch_calls"] for _, s in passed_entries]),
            "avg_fetches_failed": _avg([s["fetch_calls"] for _, s in failed_entries]),
            "duplicate_query_answers": sum(1 for s in all_signals if s["duplicate_queries"] > 0),
            "total_duplicate_queries": sum(s["duplicate_queries"] for s in all_signals),
            "empty_search_calls": sum(s["empty_searches"] for s in all_signals),
            "tool_error_calls": sum(s["tool_errors"] for s in all_signals),
            "turns_spent_count": sum(1 for s in all_signals if s["turns_spent"]),
            "search_budget_exhausted_count": sum(1 for s in all_signals if s["search_budget_exhausted"]),
            "fetch_budget_exhausted_count": sum(1 for s in all_signals if s["fetch_budget_exhausted"]),
            "failure_reasons": dict(sorted(failure_reasons.items())),
        }

    return {
        "run_id": meta.get("id") or run_dir.name,
        "set_sha256": meta.get("set_sha256"),
        "setups": setups_out,
    }


def format_trace_report(report: dict[str, Any]) -> str:
    lines = [
        f"Trace report: {report['run_id']}",
        f"{'Setup':<24} {'Pass':>7} {'$/Pass':>8} {'Srch(P/F)':>11} {'DupQ':>6} {'TurnsOut':>9} {'Top Failure'}",
    ]
    for arm, info in report["setups"].items():
        rate_s = "-" if info["pass_rate"] is None else f"{info['pass_rate']:.1%}"
        cpp_s = "-" if info["cost_per_pass_usd"] is None else f"${info['cost_per_pass_usd']:.3f}"
        sp = "-" if info["avg_searches_passed"] is None else f"{info['avg_searches_passed']:.1f}"
        sf = "-" if info["avg_searches_failed"] is None else f"{info['avg_searches_failed']:.1f}"
        reasons = info["failure_reasons"]
        top_fail = max(reasons.items(), key=lambda kv: kv[1])[0] if reasons else "-"
        lines.append(
            f"{arm:<24} {rate_s:>7} {cpp_s:>8} {f'{sp}/{sf}':>11} "
            f"{info['total_duplicate_queries']:>6} {info['turns_spent_count']:>9} {top_fail}"
        )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path, help="Run directory containing run.json, answers.jsonl, traces.jsonl, and judged/1.jsonl.")
    parser.add_argument("--json", action="store_true", help="Print full structured report as JSON.")
    parser.add_argument("--out", type=Path, help="Optional output file path (.json or .md).")
    args = parser.parse_args(argv)
    try:
        report = build_trace_report(args.run_dir)
    except TraceReportError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    text = json.dumps(report, indent=2) if args.json else format_trace_report(report)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        out_text = json.dumps(report, indent=2) + "\n" if args.out.suffix.lower() == ".json" else format_trace_report(report) + "\n"
        args.out.write_text(out_text, encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
