import unittest

from judge.board import plain_board


def runs(passed):
    return {str(i): [i < passed] for i in range(12)}


class PlainBoardTests(unittest.TestCase):
    def test_baseline_cannot_change_rank_tier_or_next_opponent(self):
        graded = {"a": runs(6), "b": runs(4)}
        modes = {"a": "search", "b": "search"}
        reference = plain_board(graded, modes, set())
        for n in (12, 6, 5, 0):
            with self.subTest(baseline_passes=n):
                board = plain_board({**graded, "no_search": runs(n)}, modes, {"no_search"})
                self.assertEqual(board["first"], "a")
                self.assertEqual(board["setups"]["a"]["vs_next"]["setup"], "b")
                for setup in graded:
                    self.assertEqual(board["setups"][setup], reference["setups"][setup])
                baseline = board["setups"]["no_search"]
                self.assertEqual(baseline["passed"], n)
                self.assertFalse(baseline["ranked"])
                self.assertIsNone(baseline["rank"])
                self.assertIsNone(baseline["tier"])
                self.assertNotIn("vs_next", baseline)

    def test_baseline_only_has_a_score_and_no_winner(self):
        board = plain_board({"no_search": runs(6)}, {}, {"no_search"})
        self.assertIsNone(board["first"])
        self.assertEqual(board["order"], ["no_search"])
        self.assertEqual(board["setups"]["no_search"]["rate"], 0.5)
        self.assertIsNone(board["setups"]["no_search"]["rank"])
