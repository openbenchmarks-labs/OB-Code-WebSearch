
import json
import tempfile
import unittest
import fcntl
from argparse import Namespace
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

from harness.latency import replay
from harness.run import read_rows, repair


class LatencyReplayTests(unittest.TestCase):

    def test_incomplete_checkpoint_is_discarded(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "calls.jsonl"
            complete = b'{"setup":"a","step":1}\n'
            path.write_bytes(complete + b'{"setup":"b"')

            self.assertEqual(len(read_rows(path)), 1)

            repair(path)

            self.assertEqual(path.read_bytes(), complete)
            self.assertEqual(len(read_rows(path)), 1)

    def test_concurrent_replay_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            runs = root / "runs"
            runs.mkdir()
            out_dir = runs / "test-replay"
            out_dir.mkdir()

            lease_path = runs / ".test-replay.lease"

            with patch("harness.run.RUNS", runs):
                with lease_path.open("a+") as lock:
                    fcntl.flock(lock, fcntl.LOCK_EX)

                    args = Namespace(
                        resume=str(out_dir),
                        source=None,
                        setups="",
                        per_setup=1,
                        allow_recent_source=False,
                        yes=False,
                    )

                    with self.assertRaisesRegex(
                        SystemExit, "another process holds"
                    ):
                        replay(args)

    def test_resume_excludes_completed_steps_and_warmups(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            runs = root / "runs"
            runs.mkdir()
            out_dir = runs / "test-replay"
            out_dir.mkdir()

            manifest = {
                "setups": ["test"],
                "own": {"test": ["query-0", "query-1"]},
                "per_setup": 2,
                "source_age_h": 50,
            }

            (out_dir / "manifest.json").write_text(
                json.dumps(manifest)
            )

            (out_dir / "calls.jsonl").write_text(
                json.dumps({"setup": "test", "step": 0}) + "\n"
            )

            (out_dir / "warmups.jsonl").write_text(
                json.dumps({"setup": "test"}) + "\n"
            )

            args = Namespace(
                resume=str(out_dir),
                source=None,
                setups="",
                per_setup=2,
                allow_recent_source=False,
                yes=False,
            )

            output = StringIO()

            with patch("harness.run.RUNS", runs):
                with patch(
                    "harness.latency.hook.price",
                    return_value={"list_usd": 0},
                ):
                    with redirect_stdout(output):
                        result = replay(args)

            self.assertEqual(result, 0)
            self.assertIn("1 to do", output.getvalue())
            self.assertIn("0 warm-ups remaining", output.getvalue())


if __name__ == "__main__":
    unittest.main()
