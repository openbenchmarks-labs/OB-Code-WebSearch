"""Offline unit tests for judge/diff.py."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from judge.diff import DiffInputError, diff_runs, evaluate_gate, format_gate_report, format_report, main


def _write_run(
    root: Path,
    run_id: str,
    *,
    set_sha256: str = "sha-1",
    setups: dict[str, str],
    answers: list[dict],
    judged: list[dict],
) -> Path:
    run_dir = root / run_id
    (run_dir / "judged").mkdir(parents=True, exist_ok=True)
    meta = {
        "id": run_id,
        "set_sha256": set_sha256,
        "setups": {arm: {"digest": digest} for arm, digest in setups.items()},
    }
    (run_dir / "run.json").write_text(json.dumps(meta), encoding="utf-8")
    (run_dir / "answers.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in answers), encoding="utf-8"
    )
    (run_dir / "judged" / "1.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in judged), encoding="utf-8"
    )
    return run_dir


class DiffTests(unittest.TestCase):
    def test_detects_vendor_drift_and_ok_only_latency(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            qs = [f"q{i}" for i in range(1, 9)]
            old_dir = _write_run(
                root,
                "run-old",
                setups={"exa_fast": "dig-1"},
                answers=[
                    {
                        "setup": "exa_fast",
                        "digest": "dig-1",
                        "question": q,
                        "repeat": 0,
                        "status": "ok",
                        "cost_usd": 0.04,
                        "facts": {"search_ms": 500},
                    }
                    for q in qs
                ],
                judged=[{"setup": "exa_fast", "question": q, "repeat": 0, "passed": True} for q in qs],
            )
            new_dir = _write_run(
                root,
                "run-new",
                setups={"exa_fast": "dig-1"},
                answers=[
                    {
                        "setup": "exa_fast",
                        "digest": "dig-1",
                        "question": q,
                        "repeat": 0,
                        "status": "vendor_error" if q in {"q1", "q2"} else "ok",
                        "cost_usd": 0.06,
                        "facts": {"search_ms": 9999 if q in {"q1", "q2"} else 1200},
                    }
                    for q in qs
                ],
                judged=[
                    {"setup": "exa_fast", "question": q, "repeat": 0, "passed": q not in {"q1", "q2", "q3", "q4", "q5", "q6"}}
                    for q in qs
                ],
            )
            report = diff_runs(old_dir, new_dir)
            self.assertTrue(report["same_set"])
            exa = report["setups"]["exa_fast"]
            self.assertFalse(exa["digest_changed"])
            self.assertEqual(exa["compared_questions"], 8)
            self.assertEqual(exa["paired_old_rate"], 1.0)
            self.assertEqual(exa["paired_new_rate"], 0.25)
            self.assertEqual(exa["delta"], -0.75)
            self.assertEqual(exa["regressed"], ["q1", "q2", "q3", "q4", "q5", "q6"])
            self.assertLess(exa["sign_test"]["p"], 0.05)
            self.assertEqual(exa["new_runtime"]["status_counts"], {"ok": 6, "vendor_error": 2})
            self.assertEqual(exa["new_runtime"]["non_ok_rate"], 0.25)
            self.assertEqual(exa["new_runtime"]["median_search_ms"], 1200)
            self.assertIn("exa_fast", format_report(report))

    def test_reports_missing_questions_and_mixed_repeats(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            old_dir = _write_run(
                root,
                "old",
                setups={"exa_fast": "d1", "only_old": "d2"},
                answers=[],
                judged=[
                    {"setup": "exa_fast", "question": "q1", "repeat": 0, "passed": True},
                    {"setup": "exa_fast", "question": "q1", "repeat": 1, "passed": True},
                    {"setup": "exa_fast", "question": "q1", "repeat": 2, "passed": False},
                    {"setup": "exa_fast", "question": "q2", "repeat": 0, "passed": True},
                    {"setup": "only_old", "question": "q1", "repeat": 0, "passed": True},
                ],
            )
            new_dir = _write_run(
                root,
                "new",
                setups={"exa_fast": "d1", "only_new": "d3"},
                answers=[],
                judged=[
                    {"setup": "exa_fast", "question": "q1", "repeat": 0, "passed": False},
                    {"setup": "exa_fast", "question": "q1", "repeat": 1, "passed": False},
                    {"setup": "exa_fast", "question": "q1", "repeat": 2, "passed": True},
                    {"setup": "exa_fast", "question": "q3", "repeat": 0, "passed": True},
                    {"setup": "only_new", "question": "q1", "repeat": 0, "passed": True},
                ],
            )
            report = diff_runs(old_dir, new_dir)
            self.assertEqual(report["only_in_old"], ["only_old"])
            self.assertEqual(report["only_in_new"], ["only_new"])
            exa = report["setups"]["exa_fast"]
            self.assertEqual(exa["compared_questions"], 1)
            self.assertEqual(exa["missing_in_old"], ["q3"])
            self.assertEqual(exa["missing_in_new"], ["q2"])
            self.assertEqual(exa["old_mixed_repeats"], ["q1"])
            self.assertEqual(exa["new_mixed_repeats"], ["q1"])
            self.assertEqual(exa["regressed"], ["q1"])
            self.assertEqual(main([str(old_dir), str(new_dir), "--json"]), 0)

    def test_rejects_missing_files_and_malformed_jsonl(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            missing_dir = root / "does-not-exist"
            valid_dir = _write_run(root, "valid", setups={}, answers=[], judged=[])
            self.assertEqual(main([str(missing_dir), str(valid_dir)]), 2)

            bad_dir = _write_run(root, "bad", setups={}, answers=[], judged=[])
            (bad_dir / "judged" / "1.jsonl").write_text("{bad json\n", encoding="utf-8")
            with self.assertRaisesRegex(DiffInputError, "malformed JSONL"):
                diff_runs(valid_dir, bad_dir)

    def test_release_gate_verdicts_and_output_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            qs = [f"q{i}" for i in range(1, 9)]
            base_answers = [
                {
                    "setup": "exa_fast",
                    "digest": "dig-1",
                    "question": q,
                    "repeat": 0,
                    "status": "ok",
                    "cost_usd": 0.04,
                    "facts": {"search_ms": 500},
                }
                for q in qs
            ]
            base_judged = [{"setup": "exa_fast", "question": q, "repeat": 0, "passed": True} for q in qs]
            old_dir = _write_run(root, "old", setups={"exa_fast": "dig-1"}, answers=base_answers, judged=base_judged)
            pass_dir = _write_run(root, "pass", setups={"exa_fast": "dig-1"}, answers=base_answers, judged=base_judged)

            gate_path = root / "out" / "release_gate.json"
            self.assertEqual(main([str(old_dir), str(pass_dir), "--gate-out", str(gate_path)]), 0)
            gate_pass = json.loads(gate_path.read_text(encoding="utf-8"))
            self.assertEqual(gate_pass["verdict"], "pass")
            self.assertEqual(gate_pass["failures"], [])
            self.assertEqual(gate_pass["flags"], [])

            flag_answers = [{**row, "digest": "dig-2", "facts": {"search_ms": 1100}} for row in base_answers]
            flag_dir = _write_run(root, "flag", setups={"exa_fast": "dig-2"}, answers=flag_answers, judged=base_judged)
            gate_flag = evaluate_gate(diff_runs(old_dir, flag_dir))
            self.assertEqual(gate_flag["verdict"], "flag")
            self.assertIn("exa_fast: digest changed", gate_flag["flags"])
            self.assertIn("FLAG", format_gate_report(gate_flag))
            self.assertEqual(main([str(old_dir), str(flag_dir), "--gate"]), 0)

            fail_answers = [
                {
                    **row,
                    "status": "vendor_error" if row["question"] in {"q1", "q2"} else "ok",
                    "facts": {"search_ms": 1200},
                }
                for row in base_answers
            ]
            fail_judged = [
                {"setup": "exa_fast", "question": q, "repeat": 0, "passed": q not in {"q1", "q2", "q3", "q4", "q5", "q6"}}
                for q in qs
            ]
            fail_dir = _write_run(root, "fail", setups={"exa_fast": "dig-1"}, answers=fail_answers, judged=fail_judged)
            self.assertEqual(main([str(old_dir), str(fail_dir), "--gate", "--json"]), 1)
            gate_fail = evaluate_gate(diff_runs(old_dir, fail_dir))
            self.assertEqual(gate_fail["verdict"], "fail")
            self.assertEqual(gate_fail["setups"]["exa_fast"]["verdict"], "fail")
            self.assertTrue(any("non_ok_rate" in r for r in gate_fail["failures"]))
            self.assertTrue(any("paired regression" in r for r in gate_fail["failures"]))


if __name__ == "__main__":
    unittest.main()
