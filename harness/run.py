"""Run one set: ask every setup every question, grade the answers, and write the board.

    python -B -m harness.run --set public --setups all --dry          # canned replies, no keys, no spend
    python -B -m harness.run --set private --questions FILE --setups firecrawl,keenable_pro
    python -B -m harness.run --set private --questions FILE --run <id> --grade-only
    python -B -m harness.run --set validation --questions FILE --setups firecrawl,keenable_pro --latency 150

The same command run again resumes the newest run folder of the set while its `window_hours` window is open (the
window opens with the folder's first answer); `--new` starts another. A run stopped by the budget, the window, a price
above its hold or a setup's failures in a row exits 2 and names what stopped it.

`--latency N` is a times-only run: N questions drawn from the set by a seed of the set's sha256 and N, no baselines, the
setups one after another and each one question at a time after one untimed warm-up search, so exactly one of our calls
is in flight; a board marked not publishable, because the scores of a sample are not the set's, and latency.md /
latency.json (harness/latency.py) with each setup's median times per search call, fetch call, model turn and question.

A run folder, runs/<id>/, holds run.json (the set, commit, the agent's model and token rates, and each arm's digest,
price per search and per fetch with their sources, and first and last answer),
answers.jsonl (one row per answer, appended; an answer asked again is a later row; `calls` holds each search and fetch
call's time and each model turn's), traces.jsonl (each live answer's messages, tool calls and the search results the
model was shown, keyed like its answers.jsonl row), judged/1.jsonl (the grade of every
current answer) and board.json (judge/board.py). runs/spend.jsonl is the benchmark's spend across every run: before a
paid run its expected cost (`answer_usd.expected`) must fit `budget_usd` with what is already recorded, and `ob check
spend` must pass where `ob` is installed; each paid answer then holds the most it can cost (the model's and the setup's
`answer_usd.max`) before it starts and settles at its cost, and an answer that would take the total past `budget_usd`
is not started.

What benchmark.yaml sets: the held-out sets by sha256, the scoring block (repeats per set, attempts, halt_after,
unfinished_max), the baselines, concurrency, window_hours, not_measured_max and judge_error_max.
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import random
import shutil
import subprocess
import sys
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path

import yaml

from judge.board import Scoring, plain_board
from judge.grade import grade

from . import answer as hook
from . import latency

ROOT = Path(__file__).resolve().parent.parent
BENCH = yaml.safe_load((ROOT / "benchmark.yaml").read_text())
RUNS = ROOT / "runs"
# Seconds before each pass that asks our own failures again: long enough for a short vendor or model outage to pass.
RETRY_PAUSE_S = 300
STATUSES = ("ok", "vendor_empty", "vendor_error", "infra_error")


def now() -> str:
    return datetime.now(UTC).isoformat()


def sha(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def read_rows(path: Path) -> list[dict]:
    """Rows of an append-only file; a last line with no newline was cut off by a crash and is left out."""
    if not path.is_file():
        return []
    lines = path.read_text().split("\n")
    return [json.loads(line) for line in lines[:-1] if line.strip()]


def append_row(path: Path, row: dict) -> None:
    with path.open("a") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def repair(path: Path) -> None:
    """Cut a last row a crash left without its newline, so the next row starts on a line of its own."""
    data = path.read_bytes() if path.is_file() else b""
    if data and not data.endswith(b"\n"):
        print(f"note: {path.name} ended in a row cut off by a crash; that row is dropped")
        with path.open("r+b") as f:
            f.truncate(data.rfind(b"\n") + 1)


def process_start(pid: int) -> str:
    """When a process started, so a hold whose process has died can be told from a live one (`ob check spend`)."""
    done = subprocess.run(["ps", "-o", "lstart=", "-p", str(pid)], capture_output=True, text=True, check=False)
    return done.stdout.strip()


def load_set(name: str, path: str | None) -> tuple[list[dict], str]:
    """The set's questions and the sha256 of its file."""
    spec = BENCH["sets"][name]
    file = ROOT / spec["path"] if "path" in spec else Path(path) if path else None
    if file is None:
        raise SystemExit(f"--questions is required for the {name} set (sha256 {spec['sha256']} in benchmark.yaml)")
    digest = hashlib.sha256(file.read_bytes()).hexdigest()
    if "sha256" in spec and digest != spec["sha256"]:
        raise SystemExit(f"{file} is not the {name} set benchmark.yaml pins (sha256 {spec['sha256']})")
    return [json.loads(line) for line in file.read_text().split("\n") if line.strip()], digest


def resolve_arms(names: str) -> list[str]:
    """The arms --setups names (`all`: every arm not excluded in tools/), plus the baselines."""
    excluded = {name for path in (ROOT / "tools").glob("*.yaml")
                for name, cfg in (yaml.safe_load(path.read_text()).get("setups") or {}).items() if cfg.get("excluded")}
    arms = [a for a, (setup, _) in hook.ARMS.items() if setup not in excluded and setup not in BENCH["baselines"]]
    if names != "all":
        wanted = names.split(",")
        if bad := [n for n in wanted if not any(a == n or a.startswith(f"{n}+") for a in hook.ARMS)]:
            raise SystemExit(f"no setup named {', '.join(bad)} in tools/")
        if off := [n for n in wanted if n in excluded]:
            raise SystemExit(f"{', '.join(off)} is excluded in tools/: {', '.join(off)} does not run in this version")
        arms = [a for a in arms if a in wanted or a.split("+")[0] in wanted]
    return arms + list(BENCH["baselines"])


def git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()


def preflight_checks() -> str:
    """A paid run starts only from a committed, pushed commit with a passing selftest; returns the commit."""
    if git("status", "--porcelain", "--untracked-files=no"):
        raise SystemExit("commit your changes first: a paid run records the commit it ran")
    if not git("branch", "-r", "--contains", "HEAD"):
        raise SystemExit("push HEAD first: a paid run starts only from a pushed commit")
    if hook.selftest(ROOT / "data" / "questions.jsonl"):
        raise SystemExit("the selftest failed")
    if not float(BENCH.get("budget_usd") or 0):
        raise SystemExit("benchmark.yaml budget_usd is 0: a person sets the cap before a paid run")
    return git("rev-parse", "HEAD")


def spend_check(estimate: float, ledger: Ledger) -> None:
    """Before the first paid answer: the run's expected cost fits the budget, so a run never stops part way through for
    money, leaving some setups with fewer answers. Where `ob` is installed (the OpenBenchmarks machines) its spend
    check, which also counts this benchmark's spend outside this repo, must pass too."""
    spent = ledger.spent()
    print(f"spend: ${spent:.2f} recorded + ${estimate:.2f} this run expects; budget_usd ${ledger.budget:.2f}")
    if spent + estimate > ledger.budget:
        raise SystemExit(f"this run expects ${estimate:.2f} and ${ledger.budget - spent:.2f} of budget_usd is left")
    if shutil.which("ob"):
        done = subprocess.run(["ob", "check", "spend", "--bench", BENCH["name"], "--estimate", f"{estimate:.2f}",
                               "--repo", str(ROOT)], capture_output=True, text=True, check=False)
        print("\n".join((done.stdout + done.stderr).strip().splitlines()[-3:]))
        if done.returncode:
            raise SystemExit(f"ob check spend exited {done.returncode}: the run does not start")


class Ledger:
    """runs/spend.jsonl, shared by every run and process under an flock: a hold counts at full size until its settle."""

    def __init__(self):
        self.path, self.lock = RUNS / "spend.jsonl", RUNS / ".spend.lock"
        self.budget = float(BENCH["budget_usd"])
        self.thread = threading.Lock()
        self.since = process_start(os.getpid())

    def _spent(self) -> float:
        held, settled = {}, 0.0
        for row in read_rows(self.path):
            if row["kind"] == "hold":
                held[row["job"]] = row["usd"]
            else:
                settled += row["usd"]
                held.pop(row["job"], None)
        return settled + sum(held.values())

    def _locked(self, fn):
        with self.thread, self.lock.open("a+") as f:
            fcntl.flock(f, fcntl.LOCK_EX)
            repair(self.path)
            return fn()

    def spent(self) -> float:
        return self._locked(self._spent)

    def hold(self, job: str, usd: float) -> bool:
        def go():
            if self._spent() + usd > self.budget:
                return False
            append_row(self.path, {"kind": "hold", "job": job, "usd": usd, "pid": os.getpid(), "since": self.since,
                                   "at": now()})
            return True
        return self._locked(go)

    def settle(self, job: str, held: float, cost: float) -> None:
        self._locked(lambda: append_row(self.path, {"kind": "settle", "job": job, "usd": cost, "held": held, "at": now()}))

    def line(self) -> str:
        return f"spent ${self.spent():.2f} of budget_usd ${self.budget:.2f}"


class Run:
    def __init__(self, run_id: str, meta: dict, rows: dict[str, dict], scoring: Scoring | None, dry: bool):
        self.dir, self.meta, self.rows, self.scoring, self.dry = RUNS / run_id, meta, rows, scoring, dry
        self.write = threading.Lock()
        self.ledger = None if dry else Ledger()
        self.attempts = int(scoring.block["attempts"]) if scoring else 1
        self.halt_after = int(scoring.block["halt_after"]) if scoring else 5
        self.stopped = threading.Event()
        self.stop_reason = ""
        self.broken: dict[str, str] = {}
        # An answer asked again in this process is no new sign the arm is down, so it does not count toward halt_after.
        self.streak: dict[str, int] = {}
        self.tried: set[tuple] = set()
        repair(self.dir / "answers.jsonl")
        repair(self.dir / "traces.jsonl")
        self.tries: dict[tuple, int] = {}
        for r in self.answers():
            k = (r["setup"], r["question"], r["repeat"])
            self.tries[k] = self.tries.get(k, 0) + 1
        asked = [r["asked_at"] for r in read_rows(self.dir / "answers.jsonl")]
        self.opened = datetime.fromisoformat(min(asked)) if asked else None

    def stop(self, reason: str) -> None:
        if not self.stopped.is_set():
            self.stop_reason = reason
            print(reason)
        self.stopped.set()

    def repeats(self, row: dict) -> int:
        return self.scoring.repeats(self.meta["set"], row) if self.scoring else int(BENCH["repeats"])

    def hold(self, arm: str) -> float:
        """The most one answer of this arm can cost: the model's `answer_usd.max` plus the setup's."""
        if self.dry:
            return 0.0
        setup = hook.price(hook.ARMS[arm][0]).get("answer_usd") or {}
        return float(hook.CONFIG["answer_usd"]["max"]) + float(setup.get("max") or 0)

    def answers(self) -> list[dict]:
        """Every row asked under its arm's current digest, in order."""
        setups = self.meta["setups"]
        return [r for r in read_rows(self.dir / "answers.jsonl")
                if r["setup"] in setups and r["digest"] == setups[r["setup"]]["digest"]]

    def current(self) -> dict[tuple, dict]:
        return {(r["setup"], r["question"], r["repeat"]): r for r in self.answers()}

    def owed(self) -> list[tuple[str, str, int]]:
        """Never asked, or asked and ended infra_error with attempts left. Arms take turns, question by question."""
        latest = self.current()
        most = max(self.repeats(q) for q in self.rows.values())
        return [(arm, qid, rep) for rep in range(most) for qid, q in self.rows.items() if rep < self.repeats(q)
                for arm in self.meta["setups"] if arm not in self.broken
                and latest.get((arm, qid, rep), {}).get("status", "infra_error") == "infra_error"
                and self.tries.get((arm, qid, rep), 0) < self.attempts]

    def window_closed(self) -> bool:
        """The window opens with the run's first answer and closes `window_hours` later, for every resume too."""
        with self.write:
            self.opened = self.opened or datetime.now(UTC)
            return (datetime.now(UTC) - self.opened).total_seconds() / 3600 > float(BENCH["window_hours"])

    def ask(self, job: tuple[str, str, int]) -> dict | None:
        arm, qid, rep = job
        if self.stopped.is_set() or arm in self.broken:
            return None
        if self.window_closed():
            self.stop(f"the {BENCH['window_hours']} h window of this run has ended")
            return None
        with self.write:
            last = self.tries.get(job, 0) + 1 >= self.attempts
        jid, hold = f"{self.meta['id']}|{arm}|{qid}|{rep}|{uuid.uuid4().hex[:8]}", self.hold(arm)
        if self.ledger and not self.ledger.hold(jid, hold):
            self.stop(f"budget: the next answer would pass budget_usd ({self.ledger.line()})")
            return None
        question, asked_at, trace = self.rows[qid], now(), None
        try:
            out = hook.answer(question, arm, dry=self.dry)
            trace = out.get("trace")
            if out.get("status") not in STATUSES:
                raise ValueError(f"answer returned status {out.get('status')!r}")
            fault = out["status"] == "infra_error" and bool(out.get("vendor_fault"))
            body = {"status": "vendor_error" if fault and last else out["status"], "answer": out.get("answer") or "",
                    "error": out.get("error"), "cost_usd": float(out.get("cost_usd") or 0), "facts": out.get("facts"),
                    **({"calls": out["calls"]} if out.get("calls") else {}), **({"vendor_fault": True} if fault else {})}
        except Exception as exc:  # noqa: BLE001 - a crash may have sent paid calls, so it costs the full hold
            body = {"status": "infra_error", "answer": "", "error": f"{type(exc).__name__}: {exc}", "cost_usd": hold}
        row = {"setup": arm, "digest": self.meta["setups"][arm]["digest"], "question": qid, "repeat": rep, **body,
               "truth": sha(question["retrieval_key"]), "asked_at": asked_at, "ended": now()}
        if self.ledger:
            self.ledger.settle(jid, hold, row["cost_usd"])
            if row["cost_usd"] > hold:
                self.stop(f"{arm}: an answer cost ${row['cost_usd']:.2f}, above its ${hold:.2f} hold; fix the price")
        with self.write:
            append_row(self.dir / "answers.jsonl", row)
            if trace:
                # ASCII JSON: vendor text can hold a lone surrogate, which a UTF-8 file cannot take
                with (self.dir / "traces.jsonl").open("a") as f:
                    f.write(json.dumps({"setup": arm, "question": qid, "repeat": rep, "asked_at": asked_at,
                                        "trace": trace}) + "\n")
            self.tries[job] = self.tries.get(job, 0) + 1
            if job not in self.tried:
                self.tried.add(job)
                # Only our own failures stop a setup: a vendor's outage is asked again and, on the last attempt, is its
                # miss, whether it comes in a burst or scattered.
                ours = row["status"] == "infra_error" and not row.get("vendor_fault")
                streak = self.streak[arm] = self.streak.get(arm, 0) + 1 if ours else 0
                if streak >= self.halt_after and arm not in self.broken:
                    self.broken[arm] = row["error"]
                    print(f"  {arm}: {streak} of our failures in a row, so it is asked nothing more: {row['error']}")
        return row

    def preflight(self, jobs: list) -> list:
        """One live answer per arm with no answered row yet, before the rest: an arm that cannot answer spends no more."""
        answered = {r["setup"] for r in self.answers() if r["status"] in ("ok", "vendor_empty")}
        for arm in self.meta["setups"]:
            first = next((j for j in jobs if j[0] == arm), None)
            if arm in answered or first is None:
                continue
            jobs.remove(first)
            row = self.ask(first)
            if row is not None and row["status"] not in ("ok", "vendor_empty"):
                raise SystemExit(f"{arm}: its first answer ended {row['status']}: {row['error']}; fix the setup or key")
        return jobs

    def expected_usd(self) -> float:
        """What the answers still owed are expected to cost: the model's `answer_usd.expected` plus the setup's."""
        model = float(hook.CONFIG["answer_usd"]["expected"])
        return sum(model + float((hook.price(hook.ARMS[arm][0]).get("answer_usd") or {}).get("expected") or 0)
                   for arm, _, _ in self.owed())

    def ask_all(self, concurrency: int) -> None:
        first_pass = True
        while not self.stopped.is_set():
            jobs = self.owed()
            if not jobs:
                break
            if not first_pass:
                print(f"asking again: {len(jobs)} answers ended in a failure and have attempts left")
                if self.stopped.wait(0 if self.dry else RETRY_PAUSE_S):
                    break
            if self.meta.get("latency"):
                by_arm: dict[str, list] = {}
                for job in jobs:
                    by_arm.setdefault(job[0], []).append(job)
                for arm, arm_jobs in by_arm.items():
                    if self.stopped.is_set():
                        break
                    if not self.dry:
                        usd = float(hook.price(hook.ARMS[arm][0]).get("list_usd") or 0)
                        jid = f"{self.meta['id']}|{arm}|warm-up|{uuid.uuid4().hex[:8]}"
                        if not self.ledger.hold(jid, usd):
                            self.stop(f"budget: the warm-up would pass budget_usd ({self.ledger.line()})")
                            break
                        problem = hook.warm_up(arm)
                        self.ledger.settle(jid, usd, 0.0 if problem else usd)
                        if problem:
                            print(f"  {arm}: warm-up search failed: {problem}")
                        if first_pass:
                            arm_jobs = self.preflight(arm_jobs)
                    for job in arm_jobs:
                        self.ask(job)
            else:
                if first_pass and not self.dry:
                    jobs = self.preflight(jobs)
                with ThreadPoolExecutor(max_workers=concurrency) as pool:
                    list(pool.map(self.ask, jobs))
            first_pass = False
        if self.broken and not self.stop_reason:
            self.stop_reason = "stopped after our failures in a row: " + "; ".join(
                f"{arm} ({error})" for arm, error in self.broken.items())
        times: dict[str, list[str]] = {}
        for r in self.answers():
            t = times.setdefault(r["setup"], [r["asked_at"], r["ended"]])
            t[0], t[1] = min(t[0], r["asked_at"]), max(t[1], r["ended"])
        for arm, (start, end) in times.items():
            self.meta["setups"][arm] |= {"started_at": start, "ended_at": end}
        (self.dir / "run.json").write_text(json.dumps(self.meta, indent=1) + "\n")

    def judge(self) -> list[dict]:
        out = []
        for (arm, qid, rep), row in sorted(self.current().items()):
            j = {"setup": arm, "question": qid, "repeat": rep, "truth": row["truth"],
                 "answer_sha": hashlib.sha256(json.dumps(row["answer"], ensure_ascii=False).encode()).hexdigest()}
            if row["status"] == "infra_error":
                j |= {"type": "infra_error", "passed": None, "error": row["error"]}
            else:
                try:
                    j |= {"type": row["status"], "passed": grade(self.rows[qid], row["answer"])}
                except Exception as exc:  # noqa: BLE001 - a grader crash is a judge error, never a verdict
                    j |= {"type": "judge_error", "passed": None, "error": f"{type(exc).__name__}: {exc}"}
            out.append(j)
        (self.dir / "judged").mkdir(exist_ok=True)
        (self.dir / "judged" / "1.jsonl").write_text("".join(json.dumps(j, ensure_ascii=False) + "\n" for j in out))
        return out

    def board(self, judged: list[dict]) -> dict:
        """board.json: `lock` is the judged file's number at the commit the run asked from, and a scored set carries its
        `scoring` block with each question's group and `apart` label, so a publisher can recompute every score."""
        planned = sum(self.repeats(q) for q in self.rows.values())
        answers = self.current()
        graded: dict[str, dict[str, list[bool]]] = {arm: {} for arm in self.meta["setups"]}
        entries = {}
        for arm in self.meta["setups"]:
            rows = [j for j in judged if j["setup"] == arm]
            for j in rows:
                if j["passed"] is not None:
                    graded[arm].setdefault(j["question"], []).append(j["passed"])
            types = {t: sum(j["type"] == t for j in rows) for t in {j["type"] for j in rows}}
            every = [v for vs in graded[arm].values() for v in vs]
            unmeasured = planned - len(rows) + types.get("infra_error", 0) + types.get("judge_error", 0)
            stamps = [(a["asked_at"], a["ended"]) for k, a in answers.items() if k[0] == arm]
            entries[arm] = {"setup": arm, "baseline": self.meta["setups"][arm]["baseline"],
                            "rows": {"passed": sum(every), "scored": len(every)}, "planned": planned,
                            "missing": planned - len(rows), "not_measured": round(unmeasured / planned, 4),
                            "types": types, "verifier": {},
                            "window": {"start": min(s for s, _ in stamps), "end": max(e for _, e in stamps)}
                            if stamps else None,
                            "judge_errors": round(types.get("judge_error", 0) / max(len(rows), 1), 4)}
        board_of = {arm: info["variant"] for arm, info in self.meta["setups"].items()}
        baselines = {arm for arm, info in self.meta["setups"].items() if info["baseline"]}
        ranked = [e for a, e in entries.items() if a not in baselines]
        refused = [f"{e['setup']}: {e['not_measured']:.1%} of planned answers not measured" for e in ranked
                   if e["not_measured"] > float(BENCH["not_measured_max"])]
        refused += [f"{e['setup']}: {e['judge_errors']:.1%} judge errors" for e in ranked
                    if e["judge_errors"] > float(BENCH["judge_error_max"])]
        if self.meta.get("latency"):
            refused.append(f"times only: {self.meta['latency']} sampled questions, so its scores are not the set's")
        path = self.dir / "answers.jsonl"
        board = {"run": self.meta["id"], "set": self.meta["set"], "dry": self.meta["dry"],
                 "lock": f"1@{self.meta.get('commit', '')[:12]}", "rules": "judge/board.py", "unit": "questions",
                 "answers_sha": hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else "",
                 "publishable": not refused and not self.dry, "refused": refused}
        if self.scoring:
            sb = self.scoring.board(self.meta["set"], self.rows, graded, board_of, baselines)
            board |= {"scoring": {**self.scoring.block, "item": "share",
                                  **{k: sb[k] for k in ("interval", "boards", "ranked_questions", "apart_questions",
                                                        "questions")}},
                      "first": {name: b["first"] for name, b in sb["boards"].items()}}
        else:
            sb = plain_board(graded, board_of, baselines)
            board |= {"interval": sb["interval"], "first": sb["first"]}
        board["setups"] = [{**entries[a], **sb["setups"][a]} for a in sb["order"]]
        (self.dir / "board.json").write_text(json.dumps(board, indent=1) + "\n")
        return board


def show(board: dict) -> None:
    def pct(v):
        return "-" if v is None else f"{100 * v:.1f}"

    for e in board["setups"]:
        lo, hi = e.get("mean_interval") or e["interval"] or (None, None)
        print(f"{e['setup']:34s} {e['board'] or 'baseline':18s} tier {e['rank'] or '-':>2} pass rate {pct(e.get('mean', e['score'])):>5} "
              f"[{pct(lo)}, {pct(hi)}] not measured {e['not_measured']:.1%}")
    for line in board["refused"]:
        print(f"not publishable: {line}")


def latest_open(set_name: str, dry: bool, latency: int | None) -> str | None:
    """The newest run folder of this set (dry or paid, times-only or not, as asked) whose window has not ended, so
    running the same command again resumes it instead of asking every answer a second time."""
    for path in sorted(RUNS.glob(f"{set_name}-*/run.json"), reverse=True):
        meta = json.loads(path.read_text())
        if meta["set"] != set_name or meta["dry"] != dry or meta.get("latency") != latency:
            continue
        asked = [r["asked_at"] for r in read_rows(path.parent / "answers.jsonl")]
        hours = (datetime.now(UTC) - datetime.fromisoformat(min(asked))).total_seconds() / 3600 if asked else 0
        return meta["id"] if hours <= float(BENCH["window_hours"]) else None
    return None



def arm_pricing(setup: str, variant: str) -> dict:
    """What an arm's searches (and page fetches) are charged at, from its tools/ pricing, with where each price was read:
    `list_usd` per billed search, `bills_empty` (whether a search with no results is billed, as the vendor bills) and,
    for a mode that fetches pages, `fetch_usd` per fetch. Platforms read it to show the price beside the search cost."""
    p = hook.price(setup)
    if not p.get("list_usd"):
        return {}
    keep = ("list_usd", "list_source", "basis", "date", "bills_empty", "bills_empty_source")
    out = {k: str(p[k]) if k == "date" else p[k] for k in keep if k in p}     # YAML reads a date as a date
    out["bills_empty"] = bool(p.get("bills_empty"))
    if variant == "search_and_fetch" and p.get("fetch_usd") is not None:
        out |= {k: p[k] for k in ("fetch_usd", "fetch_source") if k in p}
    return out

def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--set", required=True, choices=sorted(BENCH["sets"]))
    p.add_argument("--questions", help="the held-out set file; its sha256 must equal benchmark.yaml's")
    p.add_argument("--setups", default="all", help="comma-separated setups from tools/, or all (baselines always run)")
    p.add_argument("--run", help="this run folder under runs/ (default: the newest one of the set still in its window)")
    p.add_argument("--new", action="store_true", help="start a new run folder even when one is still in its window")
    p.add_argument("--dry", action="store_true", help="canned replies: no keys, no network, no spend")
    p.add_argument("--grade-only", action="store_true", help="grade and score the run folder, ask nothing")
    p.add_argument("--concurrency", type=int, default=int(BENCH["concurrency"]))
    p.add_argument("--latency", type=int, metavar="N",
                   help="times only: N sampled questions, the setups one after another, each one question at a time")
    a = p.parse_args(argv)
    questions, set_sha = load_set(a.set, a.questions)
    rows = {q[BENCH["question_id"]]: q for q in questions}
    if a.latency:
        drawn = random.Random(f"{set_sha}:{a.latency}").sample(sorted(rows), a.latency)
        rows = {qid: rows[qid] for qid in sorted(drawn)}
    scoring = Scoring(BENCH["scoring"]) if a.set in BENCH["scoring"]["sets"] else None
    RUNS.mkdir(exist_ok=True)
    run_id = a.run or (None if a.new else latest_open(a.set, a.dry, a.latency))
    if a.grade_only and not run_id:
        raise SystemExit("--grade-only needs --run <id>")
    if run_id:
        meta = json.loads((RUNS / run_id / "run.json").read_text())
        if meta["set"] != a.set or meta["dry"] != a.dry:
            raise SystemExit(f"runs/{run_id} is a {'dry ' if meta['dry'] else ''}{meta['set']} run")
        if meta["set_sha256"] != set_sha:
            raise SystemExit(f"runs/{run_id} ran another {a.set} set file (sha256 {meta['set_sha256']})")
        if meta.get("latency") != a.latency:
            raise SystemExit(f"runs/{run_id} was run with --latency {meta.get('latency')}")
        print(f"resuming runs/{run_id}")
    else:
        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
        kind = f"{a.set}-latency" if a.latency else a.set
        meta = {"id": f"{kind}-{stamp}{'-dry' if a.dry else ''}", "set": a.set, "dry": a.dry, "created": now(),
                "set_sha256": set_sha, "latency": a.latency,
                "repeats": int(scoring.block["sets"][a.set]) if scoring else int(BENCH["repeats"]), "setups": {}}
    run_dir = RUNS / meta["id"]
    run_dir.mkdir(exist_ok=True)
    stopped = ""
    with (RUNS / f".{meta['id']}.lease").open("a+") as lease:
        try:
            fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit(f"another process holds runs/{meta['id']}") from None
        if not a.grade_only:
            meta["commit"] = git("rev-parse", "HEAD") if a.dry else preflight_checks()
            for arm in resolve_arms(a.setups):
                if not (a.latency and arm in BENCH["baselines"]):
                    meta["setups"].setdefault(arm, {})
            # Every arm of the folder gets the digest of the code that asks it now, so a resume never files an answer
            # under the digest of older code.
            for arm, info in meta["setups"].items():
                info |= {"setup": hook.ARMS[arm][0], "variant": hook.ARMS[arm][1],
                         "baseline": arm in BENCH["baselines"], "digest": hook.digest(arm)}
                if pricing := arm_pricing(*hook.ARMS[arm]):
                    info["pricing"] = pricing
            # The prices the answers are costed at, so the run folder says what it charged: the agent's model and
            # its token rates, and each arm's price per search (and per page fetch) above.
            meta |= {"model": hook.CONFIG["model"], "effort": hook.CONFIG.get("effort"),
                     "usd_per_mtok": hook.CONFIG["usd_per_mtok"]}
            (run_dir / "run.json").write_text(json.dumps(meta, indent=1) + "\n")
            run = Run(meta["id"], meta, rows, scoring, a.dry)
            print(f"run {meta['id']}: {len(meta['setups'])} arms, {len(run.owed())} answers to ask")
            if not a.dry and run.owed():
                spend_check(run.expected_usd(), run.ledger)
            run.ask_all(a.concurrency)
            stopped = run.stop_reason
        run = Run(meta["id"], meta, rows, scoring, a.dry)
        left = 0 if a.grade_only else len(run.owed())
        board = run.board(run.judge())
        if meta.get("latency"):
            latency.write_report([run_dir], run_dir)
    show(board)
    print(f"runs/{meta['id']}: answers.jsonl, judged/1.jsonl, board.json" + (", latency.md" if meta.get("latency") else ""))
    if stopped and left:
        print(f"stopped with {left} answers owed: {stopped}. Fix that, then run the same command again to resume.")
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
