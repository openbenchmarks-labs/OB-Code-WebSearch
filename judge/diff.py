"""Compare two saved run folders (`runs/<old>` vs `runs/<new>`) offline.

Reads `run.json`, `answers.jsonl`, and `judged/1.jsonl` from two run directories
to report dataset/digest parity, paired per-question majority pass/fail shifts
with an exact sign test, repeat instability, status/error rates, cost, and
`ok`-only search/fetch latency deltas. Performs no network calls.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from .board import sign_test


class DiffInputError(RuntimeError):
    """Raised when a run directory or required artifact is missing or malformed."""


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    """Read complete JSONL rows, ignoring a partial trailing line without a newline."""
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
            raise DiffInputError(f"{path}:{lineno}: malformed JSONL ({exc.msg})") from exc
        if not isinstance(row, dict):
            raise DiffInputError(f"{path}:{lineno}: expected JSON object")
        rows.append(row)
    return rows


def _percentile(values: list[float | int], pct: float) -> float | int | None:
    if not values:
        return None
    ordered = sorted(values)
    index = max(0, math.ceil(pct / 100 * len(ordered)) - 1)
    return ordered[index]


def _load_run(run_dir: Path) -> dict[str, Any]:
    if not run_dir.is_dir():
        raise DiffInputError(f"run directory not found: {run_dir}")
    meta_path = run_dir / "run.json"
    if not meta_path.is_file():
        raise DiffInputError(f"missing {meta_path}")
    judged_path = run_dir / "judged" / "1.jsonl"
    if not judged_path.is_file():
        raise DiffInputError(f"missing {judged_path}")
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise DiffInputError(f"{meta_path}: malformed JSON ({exc.msg})") from exc

    setups = meta.get("setups") or {}
    latest_answers: dict[tuple[str, str, int], dict[str, Any]] = {}
    for row in _read_jsonl(run_dir / "answers.jsonl"):
        arm = row.get("setup")
        if arm in setups and row.get("digest") == setups[arm].get("digest"):
            latest_answers[(arm, row["question"], int(row.get("repeat", 0)))] = row

    graded: dict[str, dict[str, list[bool]]] = defaultdict(lambda: defaultdict(list))
    for row in _read_jsonl(judged_path):
        if row.get("passed") is not None:
            graded[row["setup"]][row["question"]].append(bool(row["passed"]))

    items = {
        arm: {q: 2 * sum(vs) > len(vs) for q, vs in by_q.items()}
        for arm, by_q in graded.items()
    }
    mixed = {
        arm: sorted(q for q, vs in by_q.items() if len(set(vs)) > 1)
        for arm, by_q in graded.items()
    }
    return {"meta": meta, "setups": setups, "answers": latest_answers, "items": items, "mixed": mixed}


def _summarize_answers(answers: dict[tuple[str, str, int], dict[str, Any]], arm: str) -> dict[str, Any]:
    rows = [row for (setup, _, _), row in answers.items() if setup == arm]
    statuses = Counter(row.get("status") or "unknown" for row in rows)
    total = len(rows)
    non_ok = total - statuses.get("ok", 0)
    costs = [float(row["cost_usd"]) for row in rows if isinstance(row.get("cost_usd"), (int, float))]
    ok_rows = [row for row in rows if row.get("status") == "ok"]
    search_ms = [
        (row.get("facts") or {}).get("search_ms")
        for row in ok_rows
        if isinstance((row.get("facts") or {}).get("search_ms"), (int, float))
    ]
    fetch_ms = [
        (row.get("facts") or {}).get("fetch_ms")
        for row in ok_rows
        if isinstance((row.get("facts") or {}).get("fetch_ms"), (int, float))
    ]
    return {
        "answers": total,
        "status_counts": dict(sorted(statuses.items())),
        "non_ok_rate": round(non_ok / total, 4) if total else None,
        "mean_cost_usd": round(sum(costs) / len(costs), 4) if costs else None,
        "median_search_ms": _percentile(search_ms, 50),
        "p95_search_ms": _percentile(search_ms, 95),
        "median_fetch_ms": _percentile(fetch_ms, 50),
    }


def diff_runs(old_dir: Path, new_dir: Path) -> dict[str, Any]:
    """Compare setup digests, paired question-level majority accuracy, status rates, latency, and cost."""
    old = _load_run(old_dir)
    new = _load_run(new_dir)
    old_meta, new_meta = old["meta"], new["meta"]
    old_arms = old["setups"].keys() | old["items"].keys()
    new_arms = new["setups"].keys() | new["items"].keys()
    arms = sorted(old_arms | new_arms)

    setups_out: dict[str, Any] = {}
    for arm in arms:
        old_digest = (old["setups"].get(arm) or {}).get("digest")
        new_digest = (new["setups"].get(arm) or {}).get("digest")
        digest_changed = None if (old_digest is None or new_digest is None) else (old_digest != new_digest)

        old_items = old["items"].get(arm, {})
        new_items = new["items"].get(arm, {})
        old_rate = round(sum(old_items.values()) / len(old_items), 4) if old_items else None
        new_rate = round(sum(new_items.values()) / len(new_items), 4) if new_items else None

        shared = sorted(old_items.keys() & new_items.keys())
        missing_in_old = sorted(new_items.keys() - old_items.keys())
        missing_in_new = sorted(old_items.keys() - new_items.keys())
        paired_old = round(sum(old_items[q] for q in shared) / len(shared), 4) if shared else None
        paired_new = round(sum(new_items[q] for q in shared) / len(shared), 4) if shared else None
        delta = round(paired_new - paired_old, 4) if (paired_old is not None and paired_new is not None) else None

        regressed = [q for q in shared if old_items[q] and not new_items[q]]
        improved = [q for q in shared if not old_items[q] and new_items[q]]
        paired = sign_test({q: old_items[q] for q in shared}, {q: new_items[q] for q in shared}) if shared else {
            "pairs": 0, "only_this": 0, "only_other": 0, "p": 1.0,
        }

        setups_out[arm] = {
            "in_old": arm in old_arms,
            "in_new": arm in new_arms,
            "old_digest": old_digest,
            "new_digest": new_digest,
            "digest_changed": digest_changed,
            "old_rate": old_rate,
            "new_rate": new_rate,
            "compared_questions": len(shared),
            "paired_old_rate": paired_old,
            "paired_new_rate": paired_new,
            "delta": delta,
            "missing_in_old": missing_in_old,
            "missing_in_new": missing_in_new,
            "old_mixed_repeats": old["mixed"].get(arm, []),
            "new_mixed_repeats": new["mixed"].get(arm, []),
            "regressed": regressed,
            "improved": improved,
            "sign_test": paired,
            "old_runtime": _summarize_answers(old["answers"], arm),
            "new_runtime": _summarize_answers(new["answers"], arm),
        }

    return {
        "old_run": old_meta.get("id") or old_dir.name,
        "new_run": new_meta.get("id") or new_dir.name,
        "old_set_sha256": old_meta.get("set_sha256"),
        "new_set_sha256": new_meta.get("set_sha256"),
        "same_set": old_meta.get("set_sha256") == new_meta.get("set_sha256"),
        "only_in_old": sorted(old_arms - new_arms),
        "only_in_new": sorted(new_arms - old_arms),
        "setups": setups_out,
    }


def format_report(report: dict[str, Any]) -> str:
    lines = [
        f"Run diff: {report['old_run']} -> {report['new_run']} (same_set={report['same_set']})",
        f"{'Setup':<24} {'Digest':<9} {'Old':>7} {'New':>7} {'Delta':>8} {'Pairs':>6} {'Flips (-/+)':>12} {'p':>9} {'Search ms':>15}",
    ]
    for arm, info in report["setups"].items():
        digest_label = "missing" if info["digest_changed"] is None else ("CHANGED" if info["digest_changed"] else "same")
        old_s = "-" if info["paired_old_rate"] is None else f"{info['paired_old_rate']:.1%}"
        new_s = "-" if info["paired_new_rate"] is None else f"{info['paired_new_rate']:.1%}"
        delta_s = "-" if info["delta"] is None else f"{info['delta']:+.1%}"
        flips = f"-{len(info['regressed'])}/+{len(info['improved'])}"
        p_val = f"{info['sign_test']['p']:.4f}"
        o_ms = info["old_runtime"]["median_search_ms"]
        n_ms = info["new_runtime"]["median_search_ms"]
        ms_s = f"{o_ms if o_ms is not None else '-'}->{n_ms if n_ms is not None else '-'}"
        lines.append(
            f"{arm:<24} {digest_label:<9} {old_s:>7} {new_s:>7} {delta_s:>8} "
            f"{info['compared_questions']:>6} {flips:>12} {p_val:>9} {ms_s:>15}"
        )
    if report["only_in_old"]:
        lines.append(f"Only in old: {', '.join(report['only_in_old'])}")
    if report["only_in_new"]:
        lines.append(f"Only in new: {', '.join(report['only_in_new'])}")
    return "\n".join(lines)


def evaluate_gate(
    report: dict[str, Any],
    *,
    alpha: float = 0.05,
    max_non_ok_rate: float = 0.10,
    latency_ratio: float = 2.0,
    cost_ratio: float = 1.5,
) -> dict[str, Any]:
    """Evaluate a run diff into a pre-publish release gate verdict (`pass`, `flag`, or `fail`)."""
    failures: list[str] = []
    flags: list[str] = []

    if not report["same_set"]:
        failures.append(f"dataset sha256 mismatch: {report['old_set_sha256']} -> {report['new_set_sha256']}")
    if report["only_in_old"]:
        flags.append(f"setups missing in new run: {', '.join(report['only_in_old'])}")
    if report["only_in_new"]:
        flags.append(f"new setups absent from old run: {', '.join(report['only_in_new'])}")

    setup_gates: dict[str, Any] = {}
    for arm, info in report["setups"].items():
        arm_failures: list[str] = []
        arm_flags: list[str] = []
        new_rt = info["new_runtime"]
        old_rt = info["old_runtime"]

        non_ok = new_rt.get("non_ok_rate")
        if non_ok is not None and non_ok > max_non_ok_rate:
            arm_failures.append(f"non_ok_rate {non_ok:.1%} > {max_non_ok_rate:.1%}")

        delta = info.get("delta")
        p_val = info["sign_test"]["p"]
        if delta is not None and delta < 0:
            if p_val < alpha:
                arm_failures.append(f"paired regression {delta:+.1%} (sign_test p={p_val:.4f} < {alpha})")
            else:
                arm_flags.append(f"paired accuracy drop {delta:+.1%} (p={p_val:.4f})")

        if info.get("digest_changed"):
            arm_flags.append("digest changed")
        if info.get("missing_in_new"):
            arm_flags.append(f"missing {len(info['missing_in_new'])} old question(s)")
        if info.get("missing_in_old"):
            arm_flags.append(f"added {len(info['missing_in_old'])} new question(s)")

        old_ms, new_ms = old_rt.get("median_search_ms"), new_rt.get("median_search_ms")
        if old_ms and new_ms is not None and new_ms / old_ms >= latency_ratio:
            arm_flags.append(f"median_search_ms {old_ms} -> {new_ms} ({new_ms / old_ms:.2f}x)")

        old_cost, new_cost = old_rt.get("mean_cost_usd"), new_rt.get("mean_cost_usd")
        if old_cost and new_cost is not None and new_cost / old_cost >= cost_ratio:
            arm_flags.append(f"mean_cost_usd {old_cost} -> {new_cost} ({new_cost / old_cost:.2f}x)")

        arm_verdict = "fail" if arm_failures else ("flag" if arm_flags else "pass")
        failures.extend(f"{arm}: {reason}" for reason in arm_failures)
        flags.extend(f"{arm}: {reason}" for reason in arm_flags)
        setup_gates[arm] = {
            "verdict": arm_verdict,
            "reasons": arm_failures + arm_flags,
            "digest_changed": info["digest_changed"],
            "delta": delta,
            "sign_test_p": p_val,
            "non_ok_rate": non_ok,
            "median_search_ms": {"old": old_ms, "new": new_ms},
            "mean_cost_usd": {"old": old_cost, "new": new_cost},
        }

    verdict = "fail" if failures else ("flag" if flags else "pass")
    return {
        "verdict": verdict,
        "old_run": report["old_run"],
        "new_run": report["new_run"],
        "same_set": report["same_set"],
        "thresholds": {
            "alpha": alpha,
            "max_non_ok_rate": max_non_ok_rate,
            "latency_ratio": latency_ratio,
            "cost_ratio": cost_ratio,
        },
        "failures": failures,
        "flags": flags,
        "setups": setup_gates,
    }


def format_gate_report(gate: dict[str, Any]) -> str:
    lines = [
        f"Release gate [{gate['verdict'].upper()}]: {gate['old_run']} -> {gate['new_run']} (same_set={gate['same_set']})",
    ]
    for arm, info in gate["setups"].items():
        reasons = "; ".join(info["reasons"]) if info["reasons"] else "ok"
        lines.append(f"  {arm:<24} {info['verdict'].upper():<5} {reasons}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("old_run", type=Path, help="Older run directory (e.g. runs/<old-id>).")
    parser.add_argument("new_run", type=Path, help="Newer run directory (e.g. runs/<new-id>).")
    parser.add_argument("--json", action="store_true", help="Print full structured diff (or gate) as JSON.")
    parser.add_argument("--gate", action="store_true", help="Evaluate a pass/flag/fail pre-publish release gate.")
    parser.add_argument("--gate-out", type=Path, help="Write release_gate.json to this path (implies --gate).")
    args = parser.parse_args(argv)
    try:
        report = diff_runs(args.old_run, args.new_run)
    except DiffInputError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if args.gate or args.gate_out is not None:
        gate = evaluate_gate(report)
        if args.gate_out is not None:
            args.gate_out.parent.mkdir(parents=True, exist_ok=True)
            args.gate_out.write_text(json.dumps(gate, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(gate, indent=2) if args.json else format_gate_report(gate))
        return 1 if gate["verdict"] == "fail" else 0
    print(json.dumps(report, indent=2) if args.json else format_report(report))
    return 0


if __name__ == "__main__":
    sys.exit(main())
