import hashlib
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from harness import run


class LatencyReportTests(unittest.TestCase):
    def test_one_group_sample_still_writes_timing_reports(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            data = root / "validation.jsonl"
            rows = [
                {"task_id": group, "question_group": group, "crawler_open": True,
                 "retrieval_key": {"accepted": [{"method": "GET", "address": "/records"}]}}
                for group in ("first selection", "extension")
            ]
            data.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
            pin = hashlib.sha256(data.read_bytes()).hexdigest()
            answer = {"status": "ok", "answer": '{"method":"GET","path":"/records","fields":[]}',
                      "calls": {"search": [{"ms": 100, "ok": True}]}}
            runs = root / "runs"
            with (
                patch.object(run, "RUNS", runs),
                patch.dict(run.BENCH["sets"], {"validation": {"sha256": pin}}),
                patch.object(run.hook, "digest", return_value="fixture"),
                patch.object(run.hook, "answer", return_value=answer) as ask,
            ):
                self.assertEqual(run.main(["--set", "validation", "--questions", str(data),
                                           "--latency", "1", "--setups", "firecrawl+search_only",
                                           "--dry", "--new"]), 0)
            ask.assert_called_once()
            folder, = runs.glob("validation-latency-*")
            timing = json.loads((folder / "latency.json").read_text(encoding="utf-8"))
            self.assertEqual(timing["setups"][0]["search_median_ms"], 100)
            self.assertTrue((folder / "latency.md").is_file())

            board = json.loads((folder / "board.json").read_text(encoding="utf-8"))
            self.assertFalse(board["publishable"])
            self.assertTrue(any(reason.startswith("times only:") for reason in board["refused"]))
            self.assertTrue(any("weighted score is undefined" in reason for reason in board["refused"]))
            setup, = board["setups"]
            self.assertEqual(setup["rows"], {"passed": 1, "scored": 1})
            self.assertIsNone(setup["score"])
            self.assertIsNone(setup["rank"])
