"""`harness.run --latency N` draws only questions the set runs. Offline, dry runs, no keys:

    .venv/bin/python -B -m unittest
"""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
import random
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from harness import run

PUBLIC = [json.loads(line) for line in (run.ROOT / "data" / "questions.jsonl").read_text().split("\n") if line.strip()]


class LatencySample(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(mock.patch.object(run, "RUNS", self.tmp / "runs"))

    def validation(self, open_rows: int, closed_rows: int, groups=("first selection", "extension")) -> Path:
        """A stand-in validation file, pinned in benchmark.yaml for this test: the public questions under new ids."""
        rows = [{**PUBLIC[i % len(PUBLIC)], "task_id": f"val_{i:03d}", "crawler_open": i < open_rows,
                 "question_group": groups[i % len(groups)]} for i in range(open_rows + closed_rows)]
        path = self.tmp / "validation.jsonl"
        path.write_text("".join(json.dumps(r) + "\n" for r in rows))
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        self.enterContext(mock.patch.dict(run.BENCH["sets"], {"validation": {"sha256": digest}}))
        return path

    def latency(self, set_name: str, n: int, questions: Path | None = None) -> tuple[set[str], dict]:
        """The questions a dry --latency run asked, and its board."""
        argv = ["--set", set_name, "--setups", "brave", "--latency", str(n), "--dry", "--new"]
        with contextlib.redirect_stdout(io.StringIO()):
            run.main(argv + (["--questions", str(questions)] if questions else []))
        folder = max(run.RUNS.glob(f"{set_name}-*"))
        board = json.loads((folder / "board.json").read_text())
        return {r["question"] for r in run.read_rows(folder / "answers.jsonl")}, board

    def test_validation_150_asks_150_open_questions(self):
        asked, board = self.latency("validation", 150, self.validation(187, 127))
        self.assertEqual(len(asked), 150)
        self.assertTrue(all(int(q[4:]) < 187 for q in asked), "a closed question was drawn")
        self.assertEqual(board["setups"][0]["planned"], 150)

    def test_small_draws_ask_every_question_drawn(self):
        # One weighted group, so a draw of one question can be scored; a draw that misses a group is another matter.
        path = self.validation(187, 127, groups=("first selection",))
        self.enterContext(mock.patch.dict(run.BENCH["scoring"]["groups"], {"weights": {"first selection": 1.0}}))
        for n in range(1, 9):
            with self.subTest(n=n):
                asked, board = self.latency("validation", n, path)
                self.assertEqual(len(asked), n)
                self.assertEqual(board["setups"][0]["planned"], n)

    def test_more_than_the_set_runs_is_refused(self):
        path = self.validation(187, 127)
        for n in (0, 188):
            with self.subTest(n=n):
                with self.assertRaises(SystemExit) as stop:
                    self.latency("validation", n, path)
                self.assertEqual(str(stop.exception), "--latency takes 1 to 187: the validation set runs 187 of its "
                                                      "314 questions")
        self.assertFalse(list(run.RUNS.glob("*")), "a run folder was written")

    def test_draw_unchanged_where_every_question_runs(self):
        # The public draw before this change, and a scored set with no closed question drawn as before.
        asked, _ = self.latency("public", 5)
        self.assertEqual(sorted(asked), [
            "hard_gen_search_developer_reference", "hard_sf_pension_employee_contributions",
            "hard_sn_fetch_effective_inputs", "hard_sn_list_domain_data_classes", "hard_ukg_assignment_report"])
        path = self.validation(60, 0)
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        asked, _ = self.latency("validation", 20, path)
        self.assertEqual(asked, set(random.Random(f"{digest}:20").sample([f"val_{i:03d}" for i in range(60)], 20)))


if __name__ == "__main__":
    unittest.main()
