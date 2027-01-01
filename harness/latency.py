"""Latency of a times-only run, and the search API pass.

    python -B -m harness.latency report runs/<id> [runs/<id> ...] [--out DIR]
    python -B -m harness.latency replay --source runs/<id>/answers.jsonl --per-setup 300        # plan and estimate only
    python -B -m harness.latency replay --source runs/<id>/answers.jsonl --per-setup 300 --yes
    python -B -m harness.latency replay --resume runs/search-latency-<stamp> --yes

report: for each arm of the given run folders (times-only runs, `harness.run --latency N`), true medians of each
search call's HTTP time (calls that returned, connection setup left out) with its p90, each fetch call's, each model
turn's, and each finished answer's time (asked to ended) with its mean beside it; writes latency.json and latency.md.

replay: the search API pass finance runs (main-bench scripts/finance/search/latency_pass.py). Each setup resends its own
first N search calls from earlier answers (`calls.search[].query`) with no model and no judge, one call in flight across
the pass: round-robin over setups, rotating who goes first each round, a provider's sibling setups reaching a given query
N/S rounds apart, one untimed warm-up search per setup, kept-open connections with connection setup left out. Each call
is appended to calls.jsonl as it returns, so --resume continues; each call is held and settled in runs/spend.jsonl under
budget_usd. A source newer than 48 h is refused (a vendor can answer a query it saw hours earlier from its cache)
unless --allow-recent-source.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import uuid
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path

from . import answer as hook
from . import search as vendors

FINISHED = ("ok", "vendor_empty", "vendor_error")
MIN_SOURCE_AGE_H = 48


def pct(xs: list[float], q: float) -> float | None:
    xs = sorted(xs)
    return xs[min(len(xs) - 1, max(0, math.ceil(q * len(xs)) - 1))] if xs else None


def _median(xs: list[float]) -> float | None:
    return statistics.median(xs) if xs else None


def current_rows(run_dir: Path) -> list[dict]:
    """The answer each (arm, question, repeat) has now: its last row asked under the arm's digest in run.json."""
    from .run import read_rows

    setups = json.loads((run_dir / "run.json").read_text())["setups"]
    latest = {}
    for r in read_rows(run_dir / "answers.jsonl"):
        if r["setup"] in setups and r["digest"] == setups[r["setup"]]["digest"]:
            latest[(r["setup"], r["question"], r["repeat"])] = r
    return list(latest.values())


def summarize(run_dirs: list[Path]) -> list[dict]:
    by_arm: dict[str, list[dict]] = defaultdict(list)
    for d in run_dirs:
        for r in current_rows(d):
            by_arm[r["setup"]].append(r)
    out = []
    for arm, rows in by_arm.items():
        calls = [r.get("calls") or {} for r in rows]
        search = [c["ms"] for cs in calls for c in cs.get("search") or [] if c["ok"]]
        fetch = [c["ms"] for cs in calls for c in cs.get("fetch") or [] if c["ok"]]
        turns = [ms for cs in calls for ms in cs.get("turn_ms") or []]
        times = [(datetime.fromisoformat(r["ended"]) - datetime.fromisoformat(r["asked_at"])).total_seconds()
                 for r in rows if r["status"] in FINISHED]
        out.append({"setup": arm, "answers": len(rows), "finished": len(times),
                    "search_calls": len(search), "search_median_ms": _median(search), "search_p90_ms": pct(search, 0.9),
                    "fetch_calls": len(fetch), "fetch_median_ms": _median(fetch),
                    "turns": len(turns), "turn_median_ms": _median(turns),
                    "question_median_s": _median(times),
                    "question_mean_s": round(statistics.fmean(times), 2) if times else None})
    out.sort(key=lambda s: (s["question_median_s"] is None, s["question_median_s"] or 0))
    return out


def write_report(run_dirs: list[Path], out_dir: Path) -> Path:
    stats = summarize(run_dirs)
    (out_dir / "latency.json").write_text(json.dumps({"runs": [d.name for d in run_dirs], "setups": stats}, indent=1)
                                          + "\n")

    def ms(v):
        return "—" if v is None else f"{v:,.0f}"

    def s(v):
        return "—" if v is None else f"{v:.1f}"

    lines = ["# WSCA latency, one call in flight", "",
             ("Each setup ran on its own, one question at a time. True medians. A search or fetch call's time is its "
              "HTTP time on a kept-open connection, without our connection setup, for calls that returned; a model "
              "turn's is the model call; a question's is asked to ended, for answers that finished."), "",
             ("| Setup | Median per question (s) | Mean per question (s) | Median search call (ms) | p90 search call (ms) "
              "| Median fetch call (ms) | Median model turn (ms) | Search calls | Answers |"),
             "|---|---|---|---|---|---|---|---|---|"]
    for st in stats:
        lines.append(f"| {st['setup']} | {s(st['question_median_s'])} | {s(st['question_mean_s'])} | "
                     f"{ms(st['search_median_ms'])} | {ms(st['search_p90_ms'])} | {ms(st['fetch_median_ms'])} | "
                     f"{ms(st['turn_median_ms'])} | {st['search_calls']} | {st['finished']} of {st['answers']} |")
    path = out_dir / "latency.md"
    path.write_text("\n".join(lines) + "\n")
    return path


def load_own(sources: list[Path], setups: list[str] | None, n: int) -> tuple[dict[str, list[str]], str]:
    """Each setup's first n search queries in the source answer files (file order, then each answer's call order), and
    when the newest answer they come from ended."""
    from .run import read_rows

    own: dict[str, list[str]] = {}
    newest = ""
    for path in sources:
        for r in read_rows(path):
            setup = hook.ARMS[r["setup"]][0]
            if setups is not None and setup not in setups:
                continue
            queries = own.setdefault(setup, [])
            for c in (r.get("calls") or {}).get("search") or []:
                if c.get("query") and len(queries) < n:
                    queries.append(c["query"])
                    newest = max(newest, r["ended"])
    own = {s: q for s, q in own.items() if q}
    if short := {s: len(q) for s, q in own.items() if len(q) < n}:
        raise SystemExit(f"fewer than {n} search queries in the source for {short}")
    if setups and (missing := [s for s in setups if s not in own]):
        raise SystemExit(f"no search queries in the source for {', '.join(missing)}")
    return own, newest


def sibling_offsets(setups: list[str], n: int) -> dict[str, int]:
    """Query offset per setup: the k-th of a provider's S setups is shifted k*n/S queries, so a provider's setups reach
    the same query at least n/S rounds apart."""
    by_provider: dict[str, list[str]] = defaultdict(list)
    for s in setups:
        by_provider[s.split("_")[0]].append(s)
    return {s: k * n // len(group) for group in by_provider.values() for k, s in enumerate(group)}


def plan(setups: list[str], n: int) -> list[tuple[int, str, int]]:
    """(step, setup, query index): round i sends every setup one query, in a rotated order."""
    offset = sibling_offsets(setups, n)
    out = []
    for i in range(n):
        for s in setups[i % len(setups):] + setups[: i % len(setups)]:
            out.append((i, s, (i + offset[s]) % n))
    return out


def timed_call(backend, query: str) -> dict:
    """One search as the agent sends it (agent._run_search): a lane with its own tool parameters sends the stored
    request fields, the others the query text."""
    max_results = hook.CONFIG["limits"]["results_per_search"]
    before = getattr(backend, "last_meta", None)
    try:
        if getattr(backend, "tool_parameters", None):
            hits = backend.search_tool(json.loads(query), max_results=max_results, client_model=hook.CONFIG["model"])
        else:
            hits = backend.search(query, max_results=max_results)
        error = None
    except Exception as exc:  # noqa: BLE001 - a failed call is recorded, not raised
        hits, error = [], f"{type(exc).__name__}: {exc}"
    after = getattr(backend, "last_meta", None)
    meta = dict(after) if after is not None and after is not before else {}
    return {"status": "error" if error else "ok", "latency_ms": meta.get("http_ms"),
            "connect_ms": meta.get("connect_ms", 0), "http_status": meta.get("http_status"),
            "n_hits": len(hits), "error": error[:300] if error else None, "sent": bool(meta.get("request")),
            "unbilled": bool(meta.get("unbilled"))}


def summarize_calls(out_dir: Path, setups: list[str]) -> None:
    rows = [json.loads(line) for line in (out_dir / "calls.jsonl").read_text().splitlines() if line.strip()]
    stats = []
    for s in setups:
        rs = [r for r in rows if r["setup"] == s]
        ok = [r["latency_ms"] for r in rs if r["status"] == "ok" and r["latency_ms"] is not None]
        stats.append({"setup": s, "calls": len(rs), "ok": len(ok),
                      "error_rate": round(1 - len(ok) / len(rs), 4) if rs else None,
                      "median_ms": _median(ok), "p10_ms": pct(ok, 0.1), "p90_ms": pct(ok, 0.9), "p95_ms": pct(ok, 0.95),
                      "max_ms": max(ok) if ok else None,
                      "connections_opened": sum(1 for r in rs if (r.get("connect_ms") or 0) > 0),
                      "cost_usd": round(sum(r.get("cost_usd") or 0 for r in rs), 4)})
    stats.sort(key=lambda st: (st["median_ms"] is None, st["median_ms"] or 0))
    (out_dir / "summary.json").write_text(json.dumps(stats, indent=1) + "\n")
    lines = ["# WSCA search latency, one call in flight", "",
             ("Per call that returned: its HTTP time on a kept-open connection, without our connection setup. Failed "
              "calls count in Error rate only."), "",
             "| Setup | Calls | Error rate | Median ms | p10 | p90 | p95 | Max | Connections opened | Cost $ |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for st in stats:
        rate = "—" if st["error_rate"] is None else f"{st['error_rate']:.1%}"
        lines.append(f"| {st['setup']} | {st['calls']} | {rate} | {st['median_ms']} | {st['p10_ms']} | {st['p90_ms']} "
                     f"| {st['p95_ms']} | {st['max_ms']} | {st['connections_opened']} | {st['cost_usd']:.2f} |")
    (out_dir / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))




def replay(a: argparse.Namespace) -> int:
    import fcntl

    from .run import RUNS, Ledger, append_row, now, repair, read_rows, spend_check

    if a.resume:
        out_dir = Path(a.resume)
        if not out_dir.is_dir():
            raise SystemExit(f"replay folder does not exist: {out_dir}")
        m = None
    else:
        if not a.source:
            raise SystemExit("--source or --resume is required")

        sources = [Path(s) for s in a.source.split(",") if s]
        wanted = [s for s in a.setups.split(",") if s] or None
        own, newest = load_own(sources, wanted, a.per_setup)

        age_h = (
            datetime.now(UTC) - datetime.fromisoformat(newest)
        ).total_seconds() / 3600

        if age_h < MIN_SOURCE_AGE_H and not a.allow_recent_source:
            raise SystemExit(
                f"the source's newest answer is {age_h:.0f} h old; "
                f"use answers at least {MIN_SOURCE_AGE_H} h old "
                "(or --allow-recent-source)"
            )

        out_dir = RUNS / (
           f"search-latency-{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}-{uuid.uuid4().hex[:8]}"
        )

        m = {
            "setups": wanted or list(own),
            "own": own,
            "per_setup": a.per_setup,
            "sources": [str(s) for s in sources],
            "source_age_h": round(age_h, 1),
            "max_results": hook.CONFIG["limits"]["results_per_search"],
            "warm_up_query": hook.PROBE_QUERY,
            "method": (
                "one vendor call in flight; kept-open connection per host; "
                "setup left out; http_ms"
            ),
        }

    RUNS.mkdir(exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    lease_path = out_dir.parent / f".{out_dir.name}.lease"

    with lease_path.open("a+") as lease:
        try:
            fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit(f"another process holds {out_dir}") from None

        # Read the manifest only after acquiring the lease.
        manifest_path = out_dir / "manifest.json"

        if a.resume:
            if not manifest_path.is_file():
                raise SystemExit(f"missing replay manifest: {manifest_path}")
            m = json.loads(manifest_path.read_text())

        setups, own = m["setups"], m["own"]
        steps = plan(setups, m["per_setup"])

        calls_path = out_dir / "calls.jsonl"
        warmups_path = out_dir / "warmups.jsonl"

        # Repair interrupted final records before appending.
        if a.yes:
            repair(calls_path)
            repair(warmups_path)

        done = {
            (r["setup"], r["step"])
            for r in read_rows(calls_path)
        }
        todo = [
            st for st in steps
            if (st[1], st[0]) not in done
        ]

        warmed = {
            r["setup"] for r in read_rows(warmups_path)
        }
        pending_warmups = [
            s for s in setups if s not in warmed
        ]

        price = {
            s: float(hook.price(s).get("list_usd") or 0)
            for s in setups
        }

        estimate = (
            sum(price[s] for _, s, _ in todo)
            + sum(price[s] for s in pending_warmups)
        )

        print(
            f"{len(setups)} setups x {m['per_setup']} queries = "
            f"{len(steps)} calls, {len(todo)} to do; "
            f"{len(pending_warmups)} warm-ups remaining; "
            f"list-price estimate ${estimate:.2f}; "
            f"source {m['source_age_h']} h old -> {out_dir}"
        )

        if not a.yes:
            print("plan only; add --yes to send the calls")
            return 0

        hook.load_environment()

        ledger = Ledger()
        spend_check(estimate, ledger)

        # Persist the manifest before sending any paid calls.
        if not manifest_path.is_file():
            m["started"] = now()
            manifest_path.write_text(
                json.dumps(m, indent=1, ensure_ascii=False) + "\n"
            )

        # One recorded warm-up per setup per replay.
        for s in pending_warmups:
            job = (
                f"{out_dir.name}|{s}|warm-up|"
                f"{uuid.uuid4().hex[:8]}"
            )

            if not ledger.hold(job, price[s]):
                print(
                    f"budget: the warm-up would pass budget_usd "
                    f"({ledger.line()})"
                )
                return 2

            try:
                vendors.get_backend(s).search(
                    hook.PROBE_QUERY,
                    max_results=1,
                )
                cost = price[s]
            except Exception as exc:  # noqa: BLE001
                print(
                    f"warm-up {s}: {type(exc).__name__}: {exc}"[:300]
                )
                cost = 0.0

            ledger.settle(job, price[s], cost)

            append_row(
                warmups_path,
                {"setup": s, "finished_at": now()},
            )

        # Send only unfinished replay steps.
        for n, (step, s, qi) in enumerate(todo, 1):
            job = (
                f"{out_dir.name}|{s}|{step}|"
                f"{uuid.uuid4().hex[:8]}"
            )

            if not ledger.hold(job, price[s]):
                print(
                    f"budget: the next call would pass budget_usd "
                    f"({ledger.line()}); run again with --resume"
                )
                summarize_calls(out_dir, setups)
                return 2

            row = {
                "step": step,
                "setup": s,
                "query_index": qi,
                "query": own[s][qi],
                "sent_at": now(),
                **timed_call(vendors.get_backend(s), own[s][qi]),
            }

            billed = (
                row["sent"]
                and row["status"] == "ok"
                and not row["unbilled"]
                and (
                    row["n_hits"]
                    or hook.price(s).get("bills_empty")
                )
            )

            row["cost_usd"] = price[s] if billed else 0.0

            ledger.settle(job, price[s], row["cost_usd"])
            append_row(calls_path, row)

            if n % 100 == 0 or n == len(todo):
                print(
                    f"  [{n}/{len(todo)}] {s} "
                    f"{row['status']} {row['latency_ms']} ms",
                    flush=True,
                )

        summarize_calls(out_dir, setups)
        return 0

def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("report", help="latency.md and latency.json for times-only run folders")
    r.add_argument("runs", nargs="+", help="run folders under runs/")
    r.add_argument("--out", help="where to write them (default: the only run folder given)")
    s = sub.add_parser("replay", help="search API pass: each setup resends its own stored searches, one in flight")
    s.add_argument("--source", default="", help="comma-separated answers.jsonl files to take each setup's queries from")
    s.add_argument("--setups", default="", help="comma-separated setups (default: every setup in the source)")
    s.add_argument("--per-setup", type=int, default=300, help="calls per setup")
    s.add_argument("--resume", default="", help="a search-latency folder to continue")
    s.add_argument("--yes", action="store_true", help="send the calls (without it, only the plan is printed)")
    s.add_argument("--allow-recent-source", action="store_true",
                   help=f"use answers newer than {MIN_SOURCE_AGE_H} h (their queries may be in vendor caches)")
    a = p.parse_args(argv)
    if a.cmd == "report":
        dirs = [Path(d) for d in a.runs]
        if not a.out and len(dirs) > 1:
            raise SystemExit("--out is required with more than one run folder")
        out = Path(a.out) if a.out else dirs[0]
        out.mkdir(parents=True, exist_ok=True)
        print(write_report(dirs, out).read_text())
        return 0
    return replay(a)


if __name__ == "__main__":
    raise SystemExit(main())
