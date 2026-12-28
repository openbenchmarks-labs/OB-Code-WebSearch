import json
import tempfile
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

from harness import latency, run


class ReplayTests(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.replay_dir = root / "search-latency-test"
        self.replay_dir.mkdir()
        self.calls = self.replay_dir / "calls.jsonl"
        self.response = {"status": "ok", "sent": True, "unbilled": False, "n_hits": 1, "latency_ms": 100}
        (self.replay_dir / "manifest.json").write_text(json.dumps({
            "setups": ["firecrawl"], "own": {"firecrawl": ["first", "second"]},
            "per_setup": 2, "source_age_h": 72,
        }), encoding="utf-8")
        self.args = ["replay", "--resume", str(self.replay_dir), "--yes"]
        self.enterContext(patch.object(run, "RUNS", root))
        self.enterContext(patch.object(run, "spend_check"))
        self.enterContext(patch.object(latency.hook, "load_environment"))
        self.enterContext(patch.object(latency.hook, "price", return_value={"list_usd": 0.01}))
        self.backend = self.enterContext(patch.object(latency.vendors, "get_backend")).return_value
        self.timed_call = self.enterContext(patch.object(latency, "timed_call", return_value=self.response))
        self.spend = root / "spend.jsonl"

    def test_second_worker_is_rejected_and_completed_resume_sends_nothing(self):
        started = threading.Event()
        release = threading.Event()

        def wait_on_first_call(backend, query):
            if not started.is_set():
                started.set()
                self.assertTrue(release.wait(5), "first worker was not released")
            return self.response

        self.timed_call.side_effect = wait_on_first_call
        with ThreadPoolExecutor(max_workers=1) as pool:
            worker = pool.submit(latency.main, self.args)
            try:
                self.assertTrue(started.wait(5), "first worker did not begin a timed call")
                with self.assertRaisesRegex(SystemExit, "another process holds replay"):
                    latency.main(self.args)
            finally:
                release.set()
            self.assertEqual(worker.result(timeout=5), 0)

        self.assertEqual(latency.main(self.args), 0)
        self.assertEqual(self.timed_call.call_count, 2)
        self.backend.search.assert_called_once()
        self.assertEqual([row["step"] for row in run.read_rows(self.calls)], [0, 1])
        settled = [row for row in run.read_rows(self.spend) if row["kind"] == "settle"]
        self.assertEqual(len(settled), 3)  # One warm-up and two timed calls.

    def test_resume_discards_torn_row_and_keeps_completed_step(self):
        run.append_row(self.calls, {"setup": "firecrawl", "step": 0, **self.response})
        with self.calls.open("ab") as file:
            file.write(b'{"step":1,"query":"\xc3')

        interrupted = self.calls.read_bytes()
        self.assertEqual(latency.main(self.args[:-1]), 0)
        self.assertEqual(self.calls.read_bytes(), interrupted)
        self.backend.search.assert_not_called()
        self.timed_call.assert_not_called()

        self.assertEqual(latency.main(self.args), 0)
        self.timed_call.assert_called_once_with(self.backend, "second")
        self.assertEqual([row["step"] for row in run.read_rows(self.calls)], [0, 1])
