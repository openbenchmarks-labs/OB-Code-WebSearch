from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from judge.tiers import (
    dedupe_runs,
    evaluate_runs,
    main,
    mcnemar_exact_p,
    percentile,
    wilson_ci,
)


def _write_jsonl(path: Path, rows: list[dict]) -> Path:
    path.write_text(chr(10).join(json.dumps(r) for r in rows) + chr(10), encoding="utf-8")
    return path


class TiersCliTests(unittest.TestCase):
    def test_near_tie_ranks_a_above_b_but_keeps_both_in_tier_1(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            rows_a: list[dict] = []
            rows_b: list[dict] = []
            for i in range(40):
                if i < 27:
                    pa, pb = True, True
                elif i < 30:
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
                    dedupe_runs(path_a, label="provider_a"),
                    dedupe_runs(path_b, label="provider_b"),
                ]
            )
            self.assertEqual(summary["leader"], "provider_a")
            self.assertAlmostEqual(summary["results"][0]["score"], 0.75)
            self.assertAlmostEqual(summary["results"][1]["score"], 0.70)
            self.assertEqual(summary["tier_1"], ["provider_a", "provider_b"])
            self.assertEqual(summary["fastest_tier_1"], "provider_b")
            self.assertTrue(summary["timings_comparable"])
            self.assertAlmostEqual(summary["results"][1]["p_value_vs_leader"], 0.625)
            self.assertAlmostEqual(summary["results"][1]["p_value_vs_leader"], mcnemar_exact_p(3, 1))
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
                    dedupe_runs(path_a, label="a"),
                    dedupe_runs(path_b, label="b"),
                ]
            )
            self.assertEqual(summary["tier_1"], ["a"])
            self.assertEqual(summary["results"][1]["tier"], 2)
            self.assertLess(summary["results"][1]["p_value_vs_leader"], 0.05)

    def test_composite_key_deduplication_and_failure_rules(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            path = _write_jsonl(
                tmp_path / "dup.jsonl",
                [
                    {"question_id": "q1", "company": "acme", "passed": True, "latency_s": 1.0, "cost_usd": 0.02},
                    {"question_id": "q1", "company": "acme", "status": "vendor_5xx", "latency_s": 3.0, "cost_usd": 0.04},
                    {"question_id": "q1", "company": "acme", "status": "all_4xx", "passed": True},
                ],
            )
            run = dedupe_runs(path, label="acme_run", id_keys=("question_id,company",))
            self.assertEqual(run["raw_scored_rows"], 2)
            self.assertEqual(run["deduped_count"], 1)
            self.assertAlmostEqual(run["records"]["q1::acme"]["score"], 0.5)
            self.assertAlmostEqual(run["records"]["q1::acme"]["latency"], 2.0)
            self.assertAlmostEqual(run["records"]["q1::acme"]["cost"], 0.03)

    def test_latency_unit_normalization_and_comparability_gate(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            # Setup A logs milliseconds (800 ms == 0.8 s); Setup B logs seconds (1.2 s).
            path_a = _write_jsonl(
                tmp_path / "a_ms.jsonl",
                [{"task_id": f"q{i}", "passed": True, "latency_ms": 800} for i in range(10)],
            )
            path_b = _write_jsonl(
                tmp_path / "b_s.jsonl",
                [{"task_id": f"q{i}", "passed": True, "latency_s": 1.2} for i in range(10)],
            )
            norm = evaluate_runs(
                [dedupe_runs(path_a, label="a_ms"), dedupe_runs(path_b, label="b_s")]
            )
            self.assertTrue(norm["timings_comparable"])
            self.assertEqual(norm["fastest_tier_1"], "a_ms")

            # Setup C only times 3 of the 10 shared items -> fastest_tier_1 must be None.
            path_c = _write_jsonl(
                tmp_path / "c_partial.jsonl",
                [
                    {"task_id": f"q{i}", "passed": True, "latency_s": 0.1 if i < 3 else None}
                    for i in range(10)
                ],
            )
            incomp = evaluate_runs(
                [dedupe_runs(path_a, label="a_ms"), dedupe_runs(path_c, label="c_partial")]
            )
            self.assertFalse(incomp["timings_comparable"])
            self.assertIsNone(incomp["fastest_tier_1"])

    def test_callouts_ignore_cheaper_faster_tier_2_setup(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            path_a = _write_jsonl(
                tmp_path / "a.jsonl",
                [{"task_id": f"q{i}", "passed": i < 25, "latency_s": 3.0, "cost_usd": 0.10} for i in range(32)],
            )
            path_b = _write_jsonl(
                tmp_path / "b.jsonl",
                [{"task_id": f"q{i}", "passed": i < 24, "latency_s": 1.5, "cost_usd": 0.05} for i in range(32)],
            )
            path_c = _write_jsonl(
                tmp_path / "c.jsonl",
                [{"task_id": f"q{i}", "passed": i < 10, "latency_s": 0.1, "cost_usd": 0.001} for i in range(32)],
            )
            summary = evaluate_runs(
                [
                    dedupe_runs(path_a, label="a"),
                    dedupe_runs(path_b, label="b"),
                    dedupe_runs(path_c, label="c"),
                ]
            )
            self.assertEqual(summary["tier_1"], ["a", "b"])
            self.assertEqual(summary["cheapest_tier_1"], "b")
            self.assertEqual(summary["fastest_tier_1"], "b")
            self.assertEqual(percentile([float(x) for x in range(1, 21)], 95.0), 19.0)

    def test_saturation_exit_code_and_allow_saturated_override(self) -> None:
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
            self.assertEqual(main([f"a={path_a}", f"b={path_b}"]), 2)
            self.assertEqual(main([f"a={path_a}", f"b={path_b}", "--allow-saturated"]), 0)

    def test_partial_scores_deterministic_bootstrap(self) -> None:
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
            run_a = dedupe_runs(path_a, label="a")
            run_b = dedupe_runs(path_b, label="b")
            s1 = evaluate_runs([run_a, run_b], mode="partial", draws=500, seed=20261117)
            s2 = evaluate_runs([run_a, run_b], mode="partial", draws=500, seed=20261117)
            self.assertEqual(s1, s2)
            self.assertEqual(s1["mode"], "partial")
            self.assertEqual(s1["tier_1"], ["a", "b"])
            lo, hi = wilson_ci(15, 20)
            self.assertLess(lo, 0.75)
            self.assertGreater(hi, 0.75)


if __name__ == "__main__":
    unittest.main()
