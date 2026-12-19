"""Offline paired statistical tiering, efficiency summary, and saturation CLI."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import random
import statistics
import sys
from typing import Any

DEFAULT_ALPHA = 0.05
DEFAULT_BOOTSTRAP_DRAWS = 10000
DEFAULT_BOOTSTRAP_SEED = 20261117
DEFAULT_SATURATION_MAX_MISSES = 5
Z_95 = 1.959963984540054

DEFAULT_ID_KEYS = (
    "task_id",
    "question_id",
    "entity_id",
    "company_id",
    "contract_id",
    "id",
)
DEFAULT_SCORE_KEYS = ("passed", "pass", "score", "grade", "correct")
DEFAULT_LATENCY_KEYS = (
    "latency_ms",
    "latency_s",
    "latency",
    "elapsed_s",
    "duration_s",
)
DEFAULT_COST_KEYS = ("cost_usd", "cost", "spend_usd", "price_usd")

UNSCORED_STATUSES = {
    "unscored",
    "infra_error",
    "model_error",
    "rate_limit",
    "bad_request",
    "all_4xx",
    "skipped",
    "apart",
}

VENDOR_MISS_STATUSES = {
    "vendor_5xx",
    "vendor_timeout",
    "vendor_reset",
    "vendor_error",
    "search_timeout",
    "timeout",
    "5xx",
}


def load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line_no, raw in enumerate(handle, start=1):
            text = raw.strip()
            if not text:
                continue
            item = json.loads(text)
            if not isinstance(item, dict):
                raise ValueError(f"{path}:{line_no}: expected JSON object")
            rows.append(item)
    return rows


def _extract_first(row: dict[str, Any], keys: tuple[str, ...]) -> Any:
    for key in keys:
        if key in row and row[key] is not None:
            return row[key]
    return None


def _extract_first_with_key(
    row: dict[str, Any],
    keys: tuple[str, ...],
) -> tuple[str | None, Any]:
    for key in keys:
        if key in row and row[key] is not None:
            return (key, row[key])
    return (None, None)


def _extract_id(row: dict[str, Any], id_keys: tuple[str, ...]) -> str | None:
    """Resolve a single ID key or a comma-separated composite key (e.g. 'question_id,company')."""
    for spec in id_keys:
        if "," in spec:
            parts = [part.strip() for part in spec.split(",") if part.strip()]
            if parts and all(part in row and row[part] is not None for part in parts):
                return "::".join(str(row[part]) for part in parts)
        elif spec in row and row[spec] is not None:
            return str(row[spec])
    return None


def _is_unscored(row: dict[str, Any]) -> bool:
    if row.get("scored") is False:
        return True
    status = row.get("status")
    if isinstance(status, str) and status.strip().lower() in UNSCORED_STATUSES:
        return True
    return False


def _is_vendor_miss(row: dict[str, Any]) -> bool:
    status = row.get("status")
    if isinstance(status, str) and status.strip().lower() in VENDOR_MISS_STATUSES:
        return True
    return False


def _coerce_score(value: Any) -> float | None:
    if isinstance(value, bool):
        return 1.0 if value else 0.0
    if isinstance(value, (int, float)):
        num = float(value)
        return None if math.isnan(num) else num
    if isinstance(value, str):
        low = value.strip().lower()
        if low in {"pass", "passed", "true", "correct", "ok"}:
            return 1.0
        if low in {"fail", "failed", "false", "incorrect", "miss"}:
            return 0.0
        try:
            num = float(low)
            return None if math.isnan(num) else num
        except ValueError:
            return None
    return None


def _coerce_number(value: Any) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)):
        num = float(value)
        return None if math.isnan(num) else num
    try:
        num = float(str(value).strip())
        return None if math.isnan(num) else num
    except ValueError:
        return None


def _normalize_latency_seconds(key: str | None, value: Any) -> float | None:
    num = _coerce_number(value)
    if num is None:
        return None
    if key is not None and key.lower().endswith("_ms"):
        return num / 1000.0
    return num


def dedupe_runs(
    path: str | Path,
    *,
    label: str | None = None,
    id_keys: tuple[str, ...] = DEFAULT_ID_KEYS,
    score_keys: tuple[str, ...] = DEFAULT_SCORE_KEYS,
    latency_keys: tuple[str, ...] = DEFAULT_LATENCY_KEYS,
    cost_keys: tuple[str, ...] = DEFAULT_COST_KEYS,
) -> dict[str, Any]:
    """Load one completed run JSONL and deduplicate by entity/question/contract ID."""
    rows = load_jsonl(path)
    run_label = label or Path(path).stem
    grouped: dict[str, dict[str, list[float]]] = {}
    raw_count = 0

    for row in rows:
        if _is_unscored(row):
            continue
        entity_id = _extract_id(row, id_keys)
        if entity_id is None:
            continue
        if _is_vendor_miss(row):
            score: float | None = 0.0
        else:
            score = _coerce_score(_extract_first(row, score_keys))
        if score is None:
            continue

        raw_count += 1
        bucket = grouped.setdefault(entity_id, {"scores": [], "latencies": [], "costs": []})
        bucket["scores"].append(score)

        lat_key, lat_raw = _extract_first_with_key(row, latency_keys)
        lat_s = _normalize_latency_seconds(lat_key, lat_raw)
        if lat_s is not None:
            bucket["latencies"].append(lat_s)
        cost = _coerce_number(_extract_first(row, cost_keys))
        if cost is not None:
            bucket["costs"].append(cost)

    records: dict[str, dict[str, float | None]] = {}
    for key, bucket in grouped.items():
        records[key] = {
            "score": statistics.fmean(bucket["scores"]),
            "latency": statistics.fmean(bucket["latencies"]) if bucket["latencies"] else None,
            "cost": statistics.fmean(bucket["costs"]) if bucket["costs"] else None,
        }

    return {
        "label": run_label,
        "path": str(path),
        "raw_scored_rows": raw_count,
        "deduped_count": len(records),
        "records": records,
    }


load_deduped_run = dedupe_runs


def wilson_ci(successes: float, total: int, z: float = Z_95) -> tuple[float, float]:
    """Wilson 95% confidence interval for a binomial proportion."""
    if total <= 0:
        return (0.0, 0.0)
    p = max(0.0, min(1.0, successes / total))
    z2 = z * z
    denom = 1.0 + z2 / total
    center = (p + z2 / (2.0 * total)) / denom
    margin = (z / denom) * math.sqrt((p * (1.0 - p) + z2 / (4.0 * total)) / total)
    return (max(0.0, center - margin), min(1.0, center + margin))


def mcnemar_exact_p(b: int, c: int) -> float:
    """Two-sided exact McNemar p-value from discordant counts (b, c)."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    log_half_n = -n * math.log(2.0)
    log_n_fact = math.lgamma(n + 1)
    tail = 0.0
    for i in range(k + 1):
        log_prob = log_n_fact - math.lgamma(i + 1) - math.lgamma(n - i + 1) + log_half_n
        tail += math.exp(log_prob)
    return min(1.0, 2.0 * tail)


def bootstrap_ci(
    values: list[float],
    *,
    draws: int = DEFAULT_BOOTSTRAP_DRAWS,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
    alpha: float = DEFAULT_ALPHA,
) -> tuple[float, float]:
    """Non-parametric percentile bootstrap confidence interval for the mean."""
    if not values:
        return (0.0, 0.0)
    if len(values) == 1:
        return (values[0], values[0])
    rng = random.Random(seed)
    n = len(values)
    means = sorted(
        sum(values[rng.randrange(n)] for _ in range(n)) / n
        for _ in range(draws)
    )
    lo_idx = max(0, min(draws - 1, int(math.floor((alpha / 2.0) * draws))))
    hi_idx = max(0, min(draws - 1, int(math.ceil((1.0 - alpha / 2.0) * draws)) - 1))
    return (means[lo_idx], means[hi_idx])


def paired_bootstrap_p(
    scores_a: list[float],
    scores_b: list[float],
    *,
    draws: int = DEFAULT_BOOTSTRAP_DRAWS,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
) -> float:
    """Two-sided paired bootstrap p-value testing H0: mean(a - b) == 0."""
    if len(scores_a) != len(scores_b) or not scores_a:
        return 1.0
    diffs = [a - b for a, b in zip(scores_a, scores_b)]
    observed = statistics.fmean(diffs)
    if observed == 0.0:
        return 1.0
    centered = [d - observed for d in diffs]
    if all(abs(c) <= 1e-12 for c in centered):
        return 0.0 if abs(observed) > 1e-12 else 1.0
    rng = random.Random(seed)
    n = len(centered)
    abs_obs = abs(observed)
    extreme = 0
    for _ in range(draws):
        sample_mean = sum(centered[rng.randrange(n)] for _ in range(n)) / n
        if abs(sample_mean) >= abs_obs - 1e-12:
            extreme += 1
    return (extreme + 1.0) / (draws + 1.0)


def percentile(values: list[float], q: float) -> float | None:
    """Nearest-rank percentile for q in (0, 100]."""
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    rank = max(1, min(len(ordered), int(math.ceil((q / 100.0) * len(ordered)))))
    return ordered[rank - 1]


def is_binary_values(values: list[float]) -> bool:
    return bool(values) and all(v in (0.0, 1.0) for v in values)


def evaluate_runs(
    runs: list[dict[str, Any]],
    *,
    mode: str = "auto",
    alpha: float = DEFAULT_ALPHA,
    draws: int = DEFAULT_BOOTSTRAP_DRAWS,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
    saturation_max_misses: int = DEFAULT_SATURATION_MAX_MISSES,
) -> dict[str, Any]:
    """Compute paired comparisons, Tier 1 clustering, callouts, and headroom check."""
    if len(runs) < 2:
        raise ValueError("At least two run files are required for paired comparison")
    if mode not in {"auto", "binary", "partial"}:
        raise ValueError(f"Unsupported mode: {mode}")

    shared_ids = sorted(set.intersection(*(set(r["records"].keys()) for r in runs)))
    if not shared_ids:
        raise ValueError("No overlapping deduplicated question/entity IDs across runs")

    all_scores = [
        float(r["records"][qid]["score"])
        for r in runs
        for qid in shared_ids
    ]
    if mode == "binary":
        binary_mode = True
    elif mode == "partial":
        binary_mode = False
    else:
        binary_mode = is_binary_values(all_scores)

    entries: list[dict[str, Any]] = []
    for idx, run in enumerate(runs):
        scores = [float(run["records"][qid]["score"]) for qid in shared_ids]
        timed_ids = frozenset(
            qid for qid in shared_ids if run["records"][qid]["latency"] is not None
        )
        latencies = [
            float(run["records"][qid]["latency"])
            for qid in shared_ids
            if run["records"][qid]["latency"] is not None
        ]
        costs = [
            float(run["records"][qid]["cost"])
            for qid in shared_ids
            if run["records"][qid]["cost"] is not None
        ]
        mean_score = statistics.fmean(scores)
        if binary_mode:
            ci_low, ci_high = wilson_ci(sum(scores), len(scores))
            misses = sum(1 for s in scores if s < 1.0)
        else:
            ci_low, ci_high = bootstrap_ci(scores, draws=draws, seed=seed + idx, alpha=alpha)
            misses = None

        entries.append(
            {
                "label": run["label"],
                "path": run["path"],
                "raw_scored_rows": run["raw_scored_rows"],
                "deduped_count": run["deduped_count"],
                "paired_count": len(shared_ids),
                "timed_count": len(timed_ids),
                "score": mean_score,
                "ci_95": [ci_low, ci_high],
                "misses": misses,
                "latency_median": statistics.median(latencies) if latencies else None,
                "latency_p95": percentile(latencies, 95.0),
                "cost_median": statistics.median(costs) if costs else None,
                "cost_p95": percentile(costs, 95.0),
                "_scores": scores,
                "_timed_ids": timed_ids,
            }
        )

    entries.sort(key=lambda item: (-item["score"], item["label"]))
    leader = entries[0]

    for idx, entry in enumerate(entries):
        if idx == 0:
            entry["test"] = "exact_mcnemar" if binary_mode else "paired_bootstrap"
            entry["p_value_vs_leader"] = 1.0
            entry["discordant"] = [0, 0] if binary_mode else None
            entry["tier"] = 1
            continue

        if binary_mode:
            b = sum(
                1
                for a_val, b_val in zip(leader["_scores"], entry["_scores"])
                if a_val == 1.0 and b_val == 0.0
            )
            c = sum(
                1
                for a_val, b_val in zip(leader["_scores"], entry["_scores"])
                if a_val == 0.0 and b_val == 1.0
            )
            p_val = mcnemar_exact_p(b, c)
            entry["test"] = "exact_mcnemar"
            entry["discordant"] = [b, c]
        else:
            p_val = paired_bootstrap_p(
                leader["_scores"],
                entry["_scores"],
                draws=draws,
                seed=seed + idx,
            )
            entry["test"] = "paired_bootstrap"
            entry["discordant"] = None

        entry["p_value_vs_leader"] = p_val
        entry["tier"] = 1 if p_val >= alpha else 2

    tier_1 = [e for e in entries if e["tier"] == 1]
    tier_1_labels = [e["label"] for e in tier_1]

    with_cost = [e for e in tier_1 if e["cost_median"] is not None]
    cheapest_tier_1 = (
        min(with_cost, key=lambda e: (e["cost_median"], -e["score"], e["label"]))["label"]
        if with_cost
        else None
    )

    timed_sets = [e["_timed_ids"] for e in tier_1]
    timings_comparable = bool(
        tier_1
        and timed_sets[0]
        and all(tset == timed_sets[0] for tset in timed_sets[1:])
    )
    fastest_tier_1 = (
        min(tier_1, key=lambda e: (e["latency_median"], -e["score"], e["label"]))["label"]
        if timings_comparable
        else None
    )

    for entry in entries:
        entry.pop("_scores", None)
        entry.pop("_timed_ids", None)

    leader_misses = leader["misses"]
    saturated = bool(
        binary_mode
        and leader_misses is not None
        and leader_misses <= saturation_max_misses
    )

    return {
        "mode": "binary" if binary_mode else "partial",
        "alpha": alpha,
        "paired_items": len(shared_ids),
        "leader": leader["label"],
        "leader_misses": leader_misses,
        "saturation_max_misses": saturation_max_misses,
        "saturated": saturated,
        "tier_1": tier_1_labels,
        "cheapest_tier_1": cheapest_tier_1,
        "fastest_tier_1": fastest_tier_1,
        "timings_comparable": timings_comparable,
        "results": entries,
    }


def _fmt(val: float | None, digits: int = 4) -> str:
    return "-" if val is None else f"{val:.{digits}f}"


def format_report(summary: dict[str, Any]) -> str:
    lines = [
        f"Mode: {summary['mode']} | Paired IDs: {summary['paired_items']} | Alpha: {summary['alpha']}",
        f"Leader: {summary['leader']} | Tier 1: {', '.join(summary['tier_1'])}",
        f"Tier 1 cheapest (median): {summary['cheapest_tier_1'] or '-'} | "
        f"Tier 1 fastest (median, s): {summary['fastest_tier_1'] or '-'}",
        "",
        "Setup | Score | 95% CI | p vs leader | Tier | Lat s med/p95 | Cost med/p95",
        "--- | --- | --- | --- | --- | --- | ---",
    ]
    for item in summary["results"]:
        lo, hi = item["ci_95"]
        lines.append(
            f"{item['label']} | {item['score']:.4f} | [{lo:.4f}, {hi:.4f}] | "
            f"{item['p_value_vs_leader']:.4f} | T{item['tier']} | "
            f"{_fmt(item['latency_median'], 2)}/{_fmt(item['latency_p95'], 2)} | "
            f"{_fmt(item['cost_median'], 4)}/{_fmt(item['cost_p95'], 4)}"
        )
    if summary["saturated"]:
        lines.append("")
        lines.append(
            f"WARNING: Benchmark saturation — leader '{summary['leader']}' missed "
            f"{summary['leader_misses']} item(s) (threshold <= {summary['saturation_max_misses']})."
        )
    return chr(10).join(lines)


def _parse_run_arg(spec: str) -> tuple[str | None, str]:
    if "=" in spec and not Path(spec).exists():
        label, path = spec.split("=", 1)
        return (label.strip() or None, path.strip())
    return (None, spec)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Paired statistical tiering (Wilson + exact McNemar / Bootstrap) and saturation check."
    )
    parser.add_argument(
        "runs",
        nargs="+",
        help="Two or more completed run JSONL paths (optionally formatted as label=path.jsonl).",
    )
    parser.add_argument("--mode", choices=("auto", "binary", "partial"), default="auto")
    parser.add_argument("--alpha", type=float, default=DEFAULT_ALPHA)
    parser.add_argument("--draws", type=int, default=DEFAULT_BOOTSTRAP_DRAWS)
    parser.add_argument("--seed", type=int, default=DEFAULT_BOOTSTRAP_SEED)
    parser.add_argument("--saturation-max-misses", type=int, default=DEFAULT_SATURATION_MAX_MISSES)
    parser.add_argument(
        "--allow-saturated",
        action="store_true",
        help="Exit 0 even when binary leader misses <= threshold.",
    )
    parser.add_argument("--id-key", action="append", dest="id_keys")
    parser.add_argument("--score-key", action="append", dest="score_keys")
    parser.add_argument("--latency-key", action="append", dest="latency_keys")
    parser.add_argument("--cost-key", action="append", dest="cost_keys")
    parser.add_argument("--json", action="store_true", help="Emit JSON output instead of text table.")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    id_keys = tuple(args.id_keys) if args.id_keys else DEFAULT_ID_KEYS
    score_keys = tuple(args.score_keys) if args.score_keys else DEFAULT_SCORE_KEYS
    latency_keys = tuple(args.latency_keys) if args.latency_keys else DEFAULT_LATENCY_KEYS
    cost_keys = tuple(args.cost_keys) if args.cost_keys else DEFAULT_COST_KEYS

    loaded = [
        dedupe_runs(
            path,
            label=label,
            id_keys=id_keys,
            score_keys=score_keys,
            latency_keys=latency_keys,
            cost_keys=cost_keys,
        )
        for label, path in (_parse_run_arg(spec) for spec in args.runs)
    ]
    summary = evaluate_runs(
        loaded,
        mode=args.mode,
        alpha=args.alpha,
        draws=args.draws,
        seed=args.seed,
        saturation_max_misses=args.saturation_max_misses,
    )

    if args.json:
        print(json.dumps(summary, indent=2))
    else:
        print(format_report(summary))

    if summary["saturated"] and not args.allow_saturated:
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
