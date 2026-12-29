"""Offline unit tests for judge.board and judge.grade.

Covers weighted-vs-unweighted rank inversions, tie-breaking, exact and Monte
Carlo sign-flip paired_p, partial-repeat and zero-graded states, schema
invariance, and HTTP 404/410 vs. browser-gated doc checks. Standard library
only (zero new dependencies).

    .venv/bin/python -B -m unittest judge.test_judge -v
"""

from __future__ import annotations

import io
import itertools
import json
import random
import tempfile
import unittest
import urllib.error
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

from judge import board, grade

BLOCK = {
    "sets": {"validation": 1, "private": 3},
    "apart": {"field": "crawler_open", "equals": False, "repeats": 0},
    "groups": {"field": "question_group", "weights": {"first selection": 0.6974, "extension": 0.3026}},
    "bootstrap": {"draws": 10000, "seed": 20261117},
    "attempts": 3,
    "unfinished_max": 4,
    "halt_after": 3,
}


def _brute_sign_flip_p(diffs: list[float]) -> float:
    nz = [x for x in diffs if x != 0.0]
    if not nz:
        return 1.0
    obs = sum(nz)
    tol = 1e-12 * sum(abs(x) for x in nz)
    target = max(0.0, abs(obs) - tol)
    hits = sum(
        1 for signs in itertools.product((-1.0, 1.0), repeat=len(nz))
        if abs(sum(s * x for s, x in zip(signs, nz))) >= target
    )
    return hits / (2 ** len(nz))


class TestPairedP(unittest.TestCase):
    def test_exact_binary_counts(self) -> None:
        rng = random.Random(20261117)
        cases = [
            (0, 0, 1.0),
            (4, 0, 0.125),
            (5, 0, 0.0625),
            (10, 0, 0.001953125),
        ]
        for wins, losses, expected in cases:
            n = 187
            a = [1.0] * wins + [0.0] * (n - wins)
            b = [0.0] * (n - losses) + [1.0] * losses
            with self.subTest(wins=wins, losses=losses):
                self.assertEqual(board.paired_p(a, b, 10000, rng), expected)

    def test_exact_ties_and_float_cancellation(self) -> None:
        rng = random.Random(0)
        self.assertEqual(board.paired_p([1.0, 0.0, 0.5], [0.0, 1.0, 0.5], 1000, rng), 1.0)
        self.assertEqual(board.paired_p([0.1, 0.2, 0.0], [0.0, 0.0, 0.3], 1000, rng), 1.0)

    def test_continuous_weighted_three_repeat_diffs(self) -> None:
        w_f, w_e = 0.6974 / 50, 0.3026 / 20
        a = [w_f * 1.0, w_f * (2 / 3), w_e * (1 / 3), w_e * 0.0, w_f * 0.5]
        b = [w_f * (1 / 3), w_f * (2 / 3), w_e * 1.0, w_e * (1 / 3), w_f * 0.0]
        expected = _brute_sign_flip_p([x - y for x, y in zip(a, b)])
        got = board.paired_p(a, b, 10000, random.Random(123))
        self.assertAlmostEqual(got, expected, places=12)

    def test_monte_carlo_floor_and_determinism(self) -> None:
        # Unequal magnitudes with m=15 (> EXACT_SIGN_FLIP_MAX) exercise the getrandbits MC path.
        a = [2.0] + [1.0] * 14 + [0.0] * 172
        b = [0.0] * 187
        p1 = board.paired_p(a, b, 2000, random.Random(99))
        p2 = board.paired_p(a, b, 2000, random.Random(99))
        self.assertEqual(p1, p2)
        self.assertAlmostEqual(p1, 1 / 2001, places=12)
        self.assertLessEqual(p1, 1.0)

    def test_equal_magnitude_exact_large_m(self) -> None:
        rng = random.Random(20261117)
        # Test 2 real discordant counts (14-2 and 15-3) must match exact binomial, not MC.
        a14 = [1.0] * 14 + [0.0] * 16
        b14 = [0.0] * 28 + [1.0] * 2
        self.assertAlmostEqual(board.paired_p(a14, b14, 10000, rng), 0.004180908203125, places=12)
        a15 = [1.0] * 15 + [0.0] * 15
        b15 = [0.0] * 27 + [1.0] * 3
        self.assertAlmostEqual(board.paired_p(a15, b15, 10000, rng), 0.007537841796875, places=12)
        # 1/3-step 3-repeat diffs are also equal magnitude.
        a_rep = [1.0, 2 / 3, 1 / 3, 0.0] * 4
        b_rep = [2 / 3, 1 / 3, 0.0, 1 / 3] * 4  # 12 wins, 4 losses (m=16)
        self.assertAlmostEqual(board.paired_p(a_rep, b_rep, 1000, rng), 0.076812744140625, places=12)
        # Guard against float OverflowError when m >= 1024.
        p_huge = board.paired_p([1.0] * 550 + [0.0] * 550, [0.0] * 550 + [1.0] * 550, 100, rng)
        self.assertEqual(p_huge, 1.0)
        p_huge_sig = board.paired_p([1.0] * 600 + [0.0] * 500, [0.0] * 600 + [1.0] * 500, 100, rng)
        self.assertGreater(p_huge_sig, 0.0)
        self.assertLess(p_huge_sig, 0.01)

    def test_monte_carlo_exact_tie_shortcut(self) -> None:
        class _FailRng:
            def getrandbits(self, _n: int) -> int:
                raise AssertionError("RNG must not be called on exact tie")

        # m=14 unequal magnitudes summing exactly to 0.0.
        diffs = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]
        a = diffs + [0.0] * 7
        b = [0.0] * 7 + diffs
        self.assertEqual(board.paired_p(a, b, 1000, _FailRng()), 1.0)

    def test_monte_carlo_matches_brute_distribution_and_getrandbits(self) -> None:
        # m=14 unequal magnitudes: verify seeded getrandbits MC tracks exact sign-flip p closely.
        diffs = [1.0, 1.0, 2.0, 2.0, 3.0, 3.0, 1.5, 0.5, 1.2, 0.8, 0.4, 0.6, -1.0, -2.0]
        a = [max(d, 0.0) for d in diffs]
        b = [max(-d, 0.0) for d in diffs]
        exact = _brute_sign_flip_p(diffs)
        mc = board.paired_p(a, b, 10000, random.Random(42))
        self.assertAlmostEqual(mc, exact, delta=0.02)

    def test_dynamic_randomized_exact_symmetry_and_scale(self) -> None:
        gen = random.Random(20261222)
        for m in range(1, 10):
            diffs = [gen.uniform(-2.0, 2.0) for _ in range(m)]
            a = [gen.uniform(0.0, 1.0) for _ in range(m)] + [0.5, 0.5]
            b = [x - d for x, d in zip(a[:-2], diffs)] + [0.5, 0.5]
            expected = _brute_sign_flip_p(diffs)
            got = board.paired_p(a, b, 500, random.Random(1))
            swapped = board.paired_p(b, a, 500, random.Random(1))
            scaled = board.paired_p([x * 37.5 for x in a], [y * 37.5 for y in b], 500, random.Random(1))
            self.assertAlmostEqual(got, expected, places=12)
            self.assertAlmostEqual(got, swapped, places=12)
            self.assertAlmostEqual(got, scaled, places=12)

    def test_invalid_inputs_raise(self) -> None:
        rng = random.Random(0)
        with self.assertRaises(ValueError):
            board.paired_p([1.0], [1.0, 0.0], 100, rng)
        with self.assertRaises(ValueError):
            board.paired_p([2.0] + [1.0] * 14, [0.0] * 15, 0, rng)


class TestScoringBoard(unittest.TestCase):
    def _make_rows(self, n_first: int = 100, n_ext: int = 100) -> dict[str, dict]:
        rows = {
            f"f{i:03d}": {"task_id": f"f{i:03d}", "crawler_open": True, "question_group": "first selection"}
            for i in range(n_first)
        }
        rows |= {
            f"e{i:03d}": {"task_id": f"e{i:03d}", "crawler_open": True, "question_group": "extension"}
            for i in range(n_ext)
        }
        return rows

    def test_weighted_vs_unweighted_inversion_and_default_preserved(self) -> None:
        rows = self._make_rows(50, 100)
        graded = {
            "setup_A": {
                **{f"f{i:03d}": [i < 45] for i in range(50)},
                **{f"e{i:03d}": [i < 30] for i in range(100)},
            },
            "setup_B": {
                **{f"f{i:03d}": [i < 20] for i in range(50)},
                **{f"e{i:03d}": [i < 90] for i in range(100)},
            },
        }
        board_of = {"setup_A": "search_only", "setup_B": "search_only"}

        b_mean = board.Scoring(BLOCK).board("validation", rows, graded, board_of, set())
        self.assertEqual(b_mean["order"], ["setup_B", "setup_A"])
        self.assertEqual(b_mean["setups"]["setup_B"]["rank"], 1)
        self.assertEqual(b_mean["setups"]["setup_A"]["rank"], 2)
        self.assertEqual(b_mean["boards"]["search_only"]["first"], "setup_B")
        self.assertEqual(b_mean["setups"]["setup_B"]["above"], ["setup_A"])

        b_score = board.Scoring(BLOCK, rank_by="score").board("validation", rows, graded, board_of, set())
        self.assertEqual(b_score["order"], ["setup_A", "setup_B"])
        self.assertEqual(b_score["setups"]["setup_A"]["rank"], 1)
        self.assertEqual(b_score["setups"]["setup_B"]["rank"], 2)
        self.assertEqual(b_score["boards"]["search_only"]["first"], "setup_A")
        self.assertEqual(b_score["setups"]["setup_B"]["tier_test"]["leader"], "setup_B")
        self.assertEqual(b_score["setups"]["setup_A"]["above"], ["setup_B"])
        w_f, w_e = BLOCK["groups"]["weights"]["first selection"] / 50, BLOCK["groups"]["weights"]["extension"] / 100
        wa = [w_f * (i < 45) for i in range(50)] + [w_e * (i < 30) for i in range(100)]
        wb = [w_f * (i < 20) for i in range(50)] + [w_e * (i < 90) for i in range(100)]
        self.assertLess(board.paired_p(wa, wb, 10000, random.Random(20261117)), 0.05)
        self.assertGreater(b_score["setups"]["setup_A"]["score"], b_score["setups"]["setup_B"]["score"])
        self.assertLess(b_score["setups"]["setup_A"]["mean"], b_score["setups"]["setup_B"]["mean"])

    def test_rank_by_score_tie_breakers(self) -> None:
        rows = self._make_rows(10, 10)
        block_7030 = {**BLOCK, "groups": {"field": "question_group", "weights": {"first selection": 0.7, "extension": 0.3}}}
        graded_tier2 = {
            "setup_low_mean": {**{f"f{i:03d}": [i < 7] for i in range(10)}, **{f"e{i:03d}": [i < 3] for i in range(10)}},
            "setup_high_mean": {**{f"f{i:03d}": [i < 4] for i in range(10)}, **{f"e{i:03d}": [True] for i in range(10)}},
        }
        b2 = board.Scoring(block_7030, rank_by="score").board(
            "validation", rows, graded_tier2, {"setup_low_mean": "search_only", "setup_high_mean": "search_only"}, set()
        )
        self.assertEqual(b2["setups"]["setup_low_mean"]["score"], b2["setups"]["setup_high_mean"]["score"])
        self.assertEqual(b2["order"], ["setup_high_mean", "setup_low_mean"])
        self.assertEqual(b2["setups"]["setup_high_mean"]["rank"], 1)
        self.assertEqual(b2["setups"]["setup_low_mean"]["rank"], 1)
        self.assertIsNone(b2["boards"]["search_only"]["first"])

        graded_tier3 = {
            "setup_z": {**{f"f{i:03d}": [i < 5] for i in range(10)}, **{f"e{i:03d}": [i < 5] for i in range(10)}},
            "setup_a": {**{f"f{i:03d}": [i < 5] for i in range(10)}, **{f"e{i:03d}": [i < 5] for i in range(10)}},
        }
        b3 = board.Scoring(BLOCK, rank_by="score").board(
            "validation", rows, graded_tier3, {"setup_z": "search_only", "setup_a": "search_only"}, set()
        )
        self.assertEqual(b3["order"], ["setup_a", "setup_z"])
        self.assertEqual(b3["setups"]["setup_a"]["rank"], 1)
        self.assertEqual(b3["setups"]["setup_z"]["rank"], 1)
        self.assertEqual(b3["setups"]["setup_z"]["tier_test"]["p_vs_leader"], 1.0)
        self.assertIsNone(b3["boards"]["search_only"]["first"])

    def test_schema_invariance_and_partial_repeats(self) -> None:
        rows = self._make_rows(3, 2)
        graded = {
            "setup_p": {
                "f000": [True],
                "f001": [True, False],
                "f002": [True, True, False],
                "e001": [False, False, False],
            },
            "setup_full": {q: [True, True, True] for q in rows},
        }
        b = board.Scoring(BLOCK).board(
            "private", rows, graded, {"setup_p": "search_only", "setup_full": "search_only"}, set()
        )
        expected_setup_keys = {
            "board", "ranked", "questions", "score", "interval", "mean", "mean_interval", "groups",
            "unfinished", "partial_questions", "repeats_scored_dist", "apart",
            "tier", "rank", "tier_test", "above",
        }
        self.assertEqual(set(b["setups"]["setup_p"].keys()), expected_setup_keys)
        self.assertEqual(
            set(b.keys()),
            {"setups", "order", "boards", "ranked_questions", "apart_questions", "interval", "questions"},
        )
        self.assertEqual(b["setups"]["setup_p"]["unfinished"], ["e000"])
        self.assertEqual(b["setups"]["setup_p"]["partial_questions"], ["f000", "f001"])
        self.assertEqual(b["setups"]["setup_p"]["repeats_scored_dist"], {"0": 1, "1": 1, "2": 1, "3": 2})
        self.assertEqual(b["setups"]["setup_full"]["partial_questions"], [])
        self.assertEqual(b["setups"]["setup_full"]["repeats_scored_dist"], {"3": 5})

    def test_failure_state_zero_graded_runs(self) -> None:
        rows = self._make_rows(5, 5)
        b = board.Scoring(BLOCK).board("private", rows, {"s1": {}}, {"s1": "search_only"}, set())
        e = b["setups"]["s1"]
        self.assertFalse(e["ranked"])
        self.assertIsNone(e["score"])
        self.assertIsNone(e["mean"])
        self.assertIsNone(e["interval"])
        self.assertIsNone(e["mean_interval"])
        self.assertIsNone(e["rank"])
        self.assertIsNone(b["boards"]["search_only"]["first"])
        self.assertEqual(e["partial_questions"], [])
        self.assertEqual(e["repeats_scored_dist"], {"0": 10})

    def test_failure_states_invalid_rank_by_and_empty_common_and_missing_group(self) -> None:
        rows = self._make_rows(2, 2)
        with self.assertRaises(ValueError):
            board.Scoring(BLOCK, rank_by="bogus")
        with self.assertRaises(ValueError):
            board.Scoring(BLOCK).board("validation", rows, {"s1": {"f000": [True]}}, {"s1": "search_only"}, set(), rank_by="bad")
        with self.assertRaises(ValueError):
            board.Scoring(BLOCK).board(
                "validation", rows,
                {"s1": {"f000": [True]}, "s2": {"e000": [True]}},
                {"s1": "search_only", "s2": "search_only"}, set(),
            )
        with self.assertRaises(ValueError):
            board.Scoring(BLOCK, rank_by="score").board(
                "validation", rows,
                {"s1": {"f000": [True], "f001": [True]}},
                {"s1": "search_only"}, set(),
            )

    def test_holm_adjusted_p_is_monotone(self) -> None:
        shares = {
            "L": [1.0] * 10 + [0.0] * 10,
            "A": [1.0] * 4 + [0.0] * 16,
            "B": [1.0] * 4 + [0.0] * 16,
            "C": [1.0] * 4 + [0.0] * 16,
        }
        tiers = board.holm_tiers(shares, ["L", "A", "B", "C"], 10000, 20261117)
        for s in ("A", "B", "C"):
            self.assertEqual(tiers[s]["tier"], 1)
            self.assertEqual(tiers[s]["holm_p"], 0.0938)

    def test_unrounded_score_ordering(self) -> None:
        # Both setups round to score=0.5000 (A=0.500012, B=0.499988), while B has higher
        # unweighted mean (0.5333 vs 0.4667); rank_by="score" must rank A ahead of B.
        block_close = {**BLOCK, "groups": {"field": "question_group", "weights": {"first selection": 0.50006, "extension": 0.49994}}}
        rows_close = self._make_rows(100, 200)
        graded_close = {
            "setup_A": {**{f"f{i:03d}": [i < 60] for i in range(100)}, **{f"e{i:03d}": [i < 80] for i in range(200)}},
            "setup_B": {**{f"f{i:03d}": [i < 40] for i in range(100)}, **{f"e{i:03d}": [i < 120] for i in range(200)}},
        }
        b = board.Scoring(block_close, rank_by="score").board(
            "validation", rows_close, graded_close, {"setup_A": "search_only", "setup_B": "search_only"}, set()
        )
        self.assertEqual(b["setups"]["setup_A"]["score"], 0.5)
        self.assertEqual(b["setups"]["setup_B"]["score"], 0.5)
        self.assertGreater(b["setups"]["setup_B"]["mean"], b["setups"]["setup_A"]["mean"])
        self.assertEqual(b["order"], ["setup_A", "setup_B"])

    def test_cli_rank_by_rescores_saved_run(self) -> None:
        rows = self._make_rows(20, 20)
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            qpath = t / "q.jsonl"
            qpath.write_text("".join(json.dumps(r) + "\n" for r in rows.values()))
            rdir = t / "run"
            (rdir / "judged").mkdir(parents=True)
            (rdir / "run.json").write_text(json.dumps({
                "set": "validation",
                "setups": {
                    "a": {"variant": "search_only", "baseline": False},
                    "b": {"variant": "search_only", "baseline": False},
                },
            }))
            (rdir / "board.json").write_text(json.dumps({"scoring": BLOCK}))
            judged_rows = []
            for i in range(20):
                judged_rows.append({"setup": "a", "question": f"f{i:03d}", "passed": i < 16})
                judged_rows.append({"setup": "a", "question": f"e{i:03d}", "passed": i < 8})
                judged_rows.append({"setup": "b", "question": f"f{i:03d}", "passed": i < 10})
                judged_rows.append({"setup": "b", "question": f"e{i:03d}", "passed": i < 18})
            (rdir / "judged" / "1.jsonl").write_text("".join(json.dumps(j) + "\n" for j in judged_rows))
            out_score = t / "score.json"
            with redirect_stdout(io.StringIO()):
                rc = board.main([str(rdir), "--questions", str(qpath), "--rank-by", "score", "--out", str(out_score)])
            self.assertEqual(rc, 0)
            self.assertEqual(json.loads(out_score.read_text())["order"], ["a", "b"])

    def test_cli_rejects_plain_board_cleanly(self) -> None:
        rows = self._make_rows(2, 2)
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            qpath = t / "q.jsonl"
            qpath.write_text("".join(json.dumps(r) + "\n" for r in rows.values()))
            rdir = t / "run"
            (rdir / "judged").mkdir(parents=True)
            (rdir / "run.json").write_text(json.dumps({"set": "public", "setups": {}}))
            (rdir / "board.json").write_text(json.dumps({"interval": "wilson"}))
            (rdir / "judged" / "1.jsonl").write_text("")
            with self.assertRaises(SystemExit) as ctx:
                board.main([str(rdir), "--questions", str(qpath)])
            self.assertIn("no 'scoring' block", str(ctx.exception))


class TestGradeDeadUrls(unittest.TestCase):
    def _row(self, tid: str, urls: list[str], path: str = "/api/v1/widget/list") -> dict:
        return {
            "task_id": tid,
            "source_url": urls[0],
            "retrieval_key": {"accepted": [{"method": "GET", "address": path}], "docs": urls},
        }

    def test_dead_404_410_vs_browser_403_js_shell_and_partial_dead(self) -> None:
        long_ok = "GET /api/v1/widget/list " + ("documentation " * 200)
        long_miss = "GET /api/v1/other/thing " + ("documentation " * 200)
        mapping = {
            "https://example.test/ok": (long_ok, 200),
            "https://example.test/miss": (long_miss, 200),
            "https://example.test/gone404": (None, 404),
            "https://example.test/gone410": (None, 410),
            "https://example.test/deny403": (None, 403),
            "https://example.test/jsshell": (None, 200),
        }

        with mock.patch.object(grade, "_page_status", side_effect=lambda url: mapping[url]):
            self.assertIs(grade.key_check(self._row("ok", ["https://example.test/ok"])), True)
            self.assertIsNone(grade.key_check(self._row("b403", ["https://example.test/deny403"])))
            self.assertIsNone(grade.key_check(self._row("js", ["https://example.test/jsshell"])))

            r404 = grade.check_urls(self._row("d404", ["https://example.test/gone404"]))
            self.assertEqual(r404["status"], "dead")
            self.assertIn("404", r404["reason"])
            self.assertIsInstance(grade.key_check(self._row("d404", ["https://example.test/gone404"])), str)

            r410 = grade.check_urls(self._row("d410", ["https://example.test/gone410"]))
            self.assertEqual(r410["status"], "dead")
            self.assertIn("410", r410["reason"])

            r_partial = grade.check_urls(self._row("partial", ["https://example.test/gone404", "https://example.test/ok"]))
            self.assertEqual(r_partial["status"], "shown")
            self.assertEqual(r_partial["dead_urls"], [("https://example.test/gone404", 404)])

            with tempfile.TemporaryDirectory() as tmp:
                t = Path(tmp)
                browser_file = t / "browser.jsonl"
                browser_file.write_text(
                    json.dumps(self._row("b403", ["https://example.test/deny403"])) + "\n"
                    + json.dumps(self._row("js", ["https://example.test/jsshell"])) + "\n"
                )
                buf = io.StringIO()
                with redirect_stdout(buf):
                    self.assertEqual(grade.main(browser_file), 0)
                self.assertIn("0 dead (404/410)", buf.getvalue())
                self.assertIn("2 pages need a browser", buf.getvalue())

                dead_file = t / "dead.jsonl"
                dead_file.write_text(
                    json.dumps(self._row("d404", ["https://example.test/gone404"])) + "\n"
                    + json.dumps(self._row("partial", ["https://example.test/gone404", "https://example.test/ok"])) + "\n"
                )
                buf2 = io.StringIO()
                with redirect_stdout(buf2):
                    self.assertEqual(grade.main(dead_file), 1)
                self.assertIn("DEAD d404", buf2.getvalue())
                self.assertIn("WARN partial", buf2.getvalue())

                miss_file = t / "miss.jsonl"
                miss_file.write_text(json.dumps(self._row("miss", ["https://example.test/miss"])) + "\n")
                buf3 = io.StringIO()
                with redirect_stdout(buf3):
                    self.assertEqual(grade.main(miss_file), 1)
                self.assertIn("FAIL miss", buf3.getvalue())

    def test_fetch_with_status_preserves_http_error_code(self) -> None:
        err = urllib.error.HTTPError("https://example.test/x", 404, "Not Found", {}, open("/dev/null", "rb"))
        with mock.patch("urllib.request.urlopen", side_effect=err):
            self.assertEqual(grade._fetch_with_status("https://example.test/x"), (None, 404))
        self.assertTrue(err.closed)

    def test_check_urls_dedupes_and_reports_mixed_dead_plus_readable_miss(self) -> None:
        long_miss = "GET /api/v1/other/thing " + ("documentation " * 200)
        mapping = {
            "https://example.test/gone404": (None, 404),
            "https://example.test/miss": (long_miss, 200),
            "https://example.test/js": (None, 200),
        }
        row = self._row(
            "mixed",
            [
                "https://example.test/gone404",
                "https://example.test/gone404",
                "https://example.test/miss",
                "https://example.test/js",
            ],
        )
        with mock.patch.object(grade, "_page_status", side_effect=lambda url: mapping[url]):
            res = grade.check_urls(row)
        self.assertEqual(res["status"], "dead")
        self.assertEqual(res["dead_urls"], [("https://example.test/gone404", 404)])
        self.assertIn("1 readable page lacked the accepted request", res["reason"])
        self.assertIn("1 page needs a browser", res["reason"])


if __name__ == "__main__":
    unittest.main()
