"""harness/latency.py offline: a query the provider already got is never timed as a cold search.

    .venv/bin/python -B -m unittest tests.test_latency
"""

import json
import tempfile
import unittest
from pathlib import Path

from harness import latency

MODES = ["firecrawl+search_only", "firecrawl+search_and_fetch"]


def row(arm: str, question: str, asked_at: str, searches: list[tuple[str, int]], status: str = "ok") -> dict:
    return {"setup": arm, "digest": "d", "question": question, "repeat": 0, "status": status,
            "asked_at": asked_at, "ended": asked_at.replace(":00+", ":30+"),
            "calls": {"search": [{"ms": ms, "ok": True, "queries": 1, "query": q} for q, ms in searches],
                      "fetch": [], "turn_ms": [2000]}}


def write_run(folder: Path, rows: list[dict]) -> Path:
    folder.mkdir()
    arms = MODES + ["keenable_pro"]
    (folder / "run.json").write_text(json.dumps({"setups": {arm: {"digest": "d"} for arm in arms}}))
    (folder / "answers.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    return folder


class ReportRepeats(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())

    def test_sibling_mode_repeat_left_out_of_search_median(self):
        # Latency mode asks one arm after another on the same questions: the second firecrawl mode sends the query
        # the first sent, and the API can answer it from its cache.
        run = write_run(self.tmp / "run", [
            row(MODES[0], "q1", "2026-12-10T10:00:00+00:00", [("workday get_workers", 900)]),
            row(MODES[1], "q1", "2026-12-10T11:00:00+00:00", [("workday get_workers", 150), ("ukg people", 800)]),
        ])
        stats = {s["setup"]: s for s in latency.summarize([run])}
        self.assertEqual((stats[MODES[0]]["search_calls"], stats[MODES[0]]["search_repeats"]), (1, 0))
        self.assertEqual((stats[MODES[1]]["search_calls"], stats[MODES[1]]["search_repeats"]), (1, 1))
        self.assertEqual(stats[MODES[1]]["search_median_ms"], 800)
        self.assertIn("| Repeats |", latency.write_report([run], run).read_text())

    def test_earlier_try_of_the_same_answer_counts_as_a_send(self):
        # An answer asked again after our failure: the failed try's row stays in answers.jsonl and its search reached
        # the API, so the retry's identical query is a repeat although only the retry is current.
        run = write_run(self.tmp / "run", [
            row(MODES[0], "q1", "2026-12-10T10:00:00+00:00", [("sap odata user", 900)], status="infra_error"),
            row(MODES[0], "q1", "2026-12-10T10:05:00+00:00", [("sap odata user", 120)]),
        ])
        [stats] = latency.summarize([run])
        self.assertEqual((stats["search_calls"], stats["search_repeats"], stats["search_median_ms"]), (0, 1, None))

    def test_other_provider_and_new_query_still_timed(self):
        # The same query sent to another API is that API's first send of it, and new queries stay timed.
        run = write_run(self.tmp / "run", [
            row(MODES[0], "q1", "2026-12-10T10:00:00+00:00", [("a", 900), ("b", 700)]),
            row(MODES[0], "q2", "2026-12-10T10:01:00+00:00", [("c", 500)]),
            row("keenable_pro", "q1", "2026-12-10T11:00:00+00:00", [("a", 400)]),
        ])
        stats = {s["setup"]: s for s in latency.summarize([run])}
        firecrawl, keenable = stats[MODES[0]], stats["keenable_pro"]
        self.assertEqual((firecrawl["search_calls"], firecrawl["search_repeats"], firecrawl["search_median_ms"]),
                         (3, 0, 700))
        self.assertEqual((keenable["search_calls"], keenable["search_repeats"], keenable["search_median_ms"]),
                         (1, 0, 400))


class ReplayDistinct(unittest.TestCase):
    def test_load_own_takes_each_query_once_and_dates_its_last_send(self):
        source = Path(tempfile.mkdtemp()) / "answers.jsonl"
        rows = [
            {"setup": MODES[0], "ended": "2026-12-01T10:00:00+00:00", "calls": {"search": [{"query": "a"}]}},
            {"setup": MODES[0], "ended": "2026-12-01T10:05:00+00:00",
             "calls": {"search": [{"query": "a"}, {"query": "b"}]}},
            {"setup": MODES[1], "ended": "2026-12-01T11:00:00+00:00", "calls": {"search": [{"query": "c"}]}},
            # sent again after the list was full: its last send still dates the source
            {"setup": MODES[1], "ended": "2026-12-01T12:00:00+00:00", "calls": {"search": [{"query": "b"}]}},
        ]
        source.write_text("".join(json.dumps(r) + "\n" for r in rows))
        own, newest = latency.load_own([source], ["firecrawl"], 3)
        self.assertEqual(own, {"firecrawl": ["a", "b", "c"]})
        self.assertEqual(newest, "2026-12-01T12:00:00+00:00")
        sent = [own[s][qi] for _, s, qi in latency.plan(list(own), 3)]
        self.assertEqual(len(sent), len(set(sent)))

    def test_too_few_distinct_queries_is_refused(self):
        source = Path(tempfile.mkdtemp()) / "answers.jsonl"
        source.write_text(json.dumps({"setup": MODES[0], "ended": "2026-12-01T10:00:00+00:00",
                                      "calls": {"search": [{"query": "a"}, {"query": "a"}]}}) + "\n")
        with self.assertRaises(SystemExit):
            latency.load_own([source], ["firecrawl"], 2)


if __name__ == "__main__":
    unittest.main()
