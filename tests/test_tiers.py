from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from judge.tiers import (
    evaluate_runs,
    load_deduped_run,
    main,
    mcnemar_exact_p,
    wilson_ci,
)


def _write_jsonl(path: Path, rows: list[dict]) -> Path:
    path.write_text(chr(10).join(json.dumps(r) for r in rows) + chr(10), encoding="utf-8")
    return path


class TiersCliTests(unittest.TestCase):
    def test_near_tie_keeps_both_providers_in_tier_1(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            rows_a: list[dict] = []
            rows_b: list[dict] = []
            for i in range(40):
                if i < 24:
                    pa, pb = True, True
                elif i < 29:
                    pa, pb = True, False
                elif i < 31:
                    pa, pb = False, True
                else:
                    pa, pb = False, False
                rows_a.append({"task_id": f"q{i}", "passed": pa, "latency_s": 2.4, "cost_usd": 0.09})
                rows_b.append({"task_id": f"q{i}", "passed": pb, "latency_s": 0.8, "cost_usd": 0.02})

            path_a = _write_jsonl(tmp_path / "provider_a.jsonl", rows_a)
            path_b = _write_jsonl(tmp_path / "provider_b.jsonl", rows_b)

            summary = evaluate_runs(
                [
                    load_deduped_run(path_a, label="provider_a"),
                    load_deduped_run(path_b, label="provider_b"),
                ]
            )
            self.assertEqual(summary["leader"], "provider_a")
            self.assertEqual(summary["tier_1"], ["provider_a", "provider_b"])
            self.assertEqual(summary["cheapest_tier_1"], "provider_b")
            self.assertEqual(summary["fastest_tier_1"], "provider_b")
            self.assertAlmostEqual(
                summary["results"][1]["p_value_vs_leader"],
                mcnemar_exact_p(5, 2),
            )
            self.assertFalse(summary["saturated"])

    def test_clear_separation_places_trailing_setup_in_tier_2(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            rows_a = [{"task_id": f"q{i}", "passed": i < 25} for i in range(32)]
            rows_b = [{"task_id": f"q{i}", "passed": i < 15} for i in range(32)]
            path_a = _write_jsonl(tmp_path / "a.jsonl", rows_a)
            path_b = _write_jsonl(tmp_path / "b.jsonl", rows_b)

            summary = evaluate_runs(
                [
                    load_deduped_run(path_a, label="a"),
                    load_deduped_run(path_b, label="b"),
                ]
            )
            self.assertEqual(summary["tier_1"], ["a"])
            self.assertEqual(summary["results"][1]["tier"], 2)
            self.assertLess(summary["results"][1]["p_value_vs_leader"], 0.05)

    def test_deduplication_and_unscored_filtering(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            path = _write_jsonl(
                tmp_path / "dup.jsonl",
                [
                    {"company_id": "acme", "passed": True, "latency_s": 1.0, "cost_usd": 0.02},
                    {"company_id": "acme", "passed": True, "latency_s": 3.0, "cost_usd": 0.04},
                    {"company_id": "acme", "status": "rate_limit", "passed": False},
                ],
            )
            run = load_deduped_run(path, label="acme_run")
            self.assertEqual(run["raw_scored_rows"], 2)
            self.assertEqual(run["deduped_count"], 1)
            self.assertEqual(run["records"]["acme"]["latency"], 2.0)
            self.assertAlmostEqual(run["records"]["acme"]["cost"], 0.03)

    def test_saturation_exits_nonzero_when_leader_misses_at_most_five(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            path_a = _write_jsonl(
                tmp_path / "a.jsonl",
                [{"task_id": f"q{i}", "passed": i < 20} for i in range(25)],
            )
            path_b = _write_jsonl(
                tmp_path / "b.jsonl",
                [{"task_id": f"q{i}", "passed": i < 12} for i in range(25)],
            )
            code = main([f"a={path_a}", f"b={path_b}"])
            self.assertEqual(code, 2)

    def test_continuous_scores_use_paired_bootstrap(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            path_a = _write_jsonl(
                tmp_path / "a.jsonl",
                [{"contract_id": f"c{i}", "score": 0.62 if i % 2 == 0 else 0.58} for i in range(20)],
            )
            path_b = _write_jsonl(
                tmp_path / "b.jsonl",
                [{"contract_id": f"c{i}", "score": 0.58 if i % 2 == 0 else 0.61} for i in range(20)],
            )
            summary = evaluate_runs(
                [
                    load_deduped_run(path_a, label="a"),
                    load_deduped_run(path_b, label="b"),
                ],
                draws=500,
                seed=7,
            )
            self.assertEqual(summary["mode"], "continuous")
            self.assertEqual(summary["tier_1"], ["a", "b"])
            lo, hi = wilson_ci(15, 20)
            self.assertLess(lo, 0.75)
            self.assertGreater(hi, 0.75)


if __name__ == "__main__":
    unittest.main()
