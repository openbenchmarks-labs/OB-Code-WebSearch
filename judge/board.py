"""The board: how graded answers become each setup's score, range and rank, by the `scoring` block of benchmark.yaml.

A question scores the share of its graded runs that passed. Questions whose `apart` field matches run `apart.repeats`
times and are reported beside the ranking. The main score weights each group's mean question score; the unweighted
mean and each group's mean are shown beside it. The 95% range is a bootstrap over questions that keeps a question's
runs together and redraws within each group; a set run once gives the unweighted and group means a Wilson interval.

Each board (a mode) is compared on its own; a baseline is scored but never ranked. A ranked question is unfinished for
a setup when none of its runs has a graded answer. A board's setups are compared on the ranked questions every compared
setup finished; a setup with more than `unfinished_max` unfinished questions is left out of that set, scored on its own
finished questions and not ranked. By default (`rank_by="mean"`), setups are ordered by their plain mean (the pass rate
over questions) and tiered by a paired sign-flip permutation test over the common questions on each question's share,
with Holm correction down the leader ladder (`holm_tiers`). With `rank_by="score"`, both ordering and `holm_tiers` use
the group-weighted per-question values whose sum equals `score`. A setup shares its tier leader's tier unless the
leader beats it, Holm-adjusted, at p < 0.05. Rank is the tier; a board names a first only when tier 1 has one setup.

A set the block does not name (the public set) gets the plain board obkit published: a question passes when most of
its runs pass, a pass rate over questions with a Wilson interval, and tiers by an exact sign test against each tier's
leader (`plain_board`).
"""

from __future__ import annotations

import argparse
import json
import random
from math import comb, fsum, sqrt
from pathlib import Path
from statistics import fmean

Z95 = 1.959963984540054
ALPHA = 0.05
EXACT_SIGN_FLIP_MAX = 12
RANK_BY_CHOICES = ("mean", "score")


def wilson(passed: int, n: int) -> list[float]:
    if n == 0:
        return [0.0, 1.0]
    p = passed / n
    centre = (p + Z95**2 / (2 * n)) / (1 + Z95**2 / n)
    half = Z95 * sqrt(p * (1 - p) / n + Z95**2 / (4 * n * n)) / (1 + Z95**2 / n)
    return [round(max(0.0, centre - half), 4), round(min(1.0, centre + half), 4)]


def _percentiles(draws: list[float]) -> list[float]:
    xs = sorted(draws)
    return [round(xs[round(0.025 * (len(xs) - 1))], 4), round(xs[round(0.975 * (len(xs) - 1))], 4)]


class Scoring:
    def __init__(self, block: dict, rank_by: str = "mean"):
        if rank_by not in RANK_BY_CHOICES:
            raise ValueError(f"rank_by must be one of {RANK_BY_CHOICES}, got {rank_by!r}")
        self.block = block
        self.rank_by = rank_by
        self.apart = block["apart"]
        self.weights = block["groups"]["weights"]
        self.group_field = block["groups"]["field"]
        self.bootstrap = block["bootstrap"]
        self.unfinished_max = int(block["unfinished_max"])

    def is_apart(self, row: dict) -> bool:
        return row[self.apart["field"]] == self.apart["equals"]

    def repeats(self, set_name: str, row: dict) -> int:
        return int(self.apart["repeats"]) if self.is_apart(row) else int(self.block["sets"][set_name])

    def group(self, row: dict) -> str:
        g = row.get(self.group_field)
        if g not in self.weights:
            raise ValueError(f"question {row['task_id']} has {self.group_field} {g!r}, which has no weight")
        return g

    def _question_weights(self, common: list[str], groups: dict[str, str]) -> dict[str, float]:
        counts = {g: sum(groups[q] == g for q in common) for g in self.weights}
        if missing := [g for g in self.weights if counts[g] == 0]:
            raise ValueError(f"group {missing} has no scored question, so the weighted score is undefined")
        return {q: self.weights[groups[q]] / counts[groups[q]] for q in common}

    def board(self, set_name: str, rows: dict[str, dict], graded: dict[str, dict[str, list[bool]]],
              board_of: dict[str, str], baselines: set[str], rank_by: str | None = None) -> dict:
        """Per setup its scores and rank, from `graded`: setup -> question -> verdicts of its graded runs."""
        mode = self.rank_by if rank_by is None else rank_by
        if mode not in RANK_BY_CHOICES:
            raise ValueError(f"rank_by must be one of {RANK_BY_CHOICES}, got {mode!r}")
        ranked_q = sorted(q for q, row in rows.items() if not self.is_apart(row))
        apart_q = sorted(q for q, row in rows.items() if self.is_apart(row))
        groups = {q: self.group(rows[q]) for q in ranked_q}
        multi = any(self.repeats(set_name, rows[q]) > 1 for q in ranked_q)
        planned_r = {q: self.repeats(set_name, rows[q]) for q in ranked_q}
        unfinished = {s: [q for q in ranked_q if not by_q.get(q)] for s, by_q in graded.items()}
        boards: dict[str, dict] = {}
        for name in sorted({board_of[s] for s in graded if s not in baselines}):
            members = [s for s in graded if s not in baselines and board_of[s] == name]
            compared = [s for s in members if len(unfinished[s]) <= self.unfinished_max]
            boards[name] = {"members": members, "compared": compared,
                            "common": [q for q in ranked_q if all(graded[s].get(q) for s in compared)]}
        out = {}
        for setup, by_q in graded.items():
            board = None if setup in baselines else boards[board_of[setup]]
            compared = board is not None and setup in board["compared"]
            on = board["common"] if compared else [q for q in ranked_q if by_q.get(q)]
            if compared and not on:
                raise ValueError(f"the {board_of[setup]} board has no ranked question every compared setup finished")
            items = {q: sum(by_q[q]) / len(by_q[q]) for q in on}
            apart_runs = [v for q in apart_q for v in by_q.get(q, [])]
            partial = [q for q in ranked_q if 0 < len(by_q.get(q, [])) < planned_r[q]]
            counts: dict[int, int] = {}
            for q in ranked_q:
                k = len(by_q.get(q, []))
                counts[k] = counts.get(k, 0) + 1
            out[setup] = {
                "board": None if setup in baselines else board_of[setup],
                "ranked": compared,
                "questions": len(on),
                **self._scores(items, groups, multi),
                "unfinished": unfinished[setup],
                "partial_questions": partial,
                "repeats_scored_dist": {str(k): counts[k] for k in sorted(counts)},
                "apart": {"questions": len(apart_q), "passed": sum(apart_runs), "scored": len(apart_runs),
                          "rate": round(sum(apart_runs) / len(apart_runs), 4) if apart_runs else None,
                          "wilson": wilson(sum(apart_runs), len(apart_runs))},
            }
        order, summary = [], {}
        for name, b in boards.items():
            raw_mean = {s: fmean(sum(graded[s][q]) / len(graded[s][q]) for q in b["common"]) for s in b["compared"]}
            if mode == "score":
                q_weights = self._question_weights(b["common"], groups) if b["compared"] else {}
                shares = {s: [q_weights[q] * (sum(graded[s][q]) / len(graded[s][q])) for q in b["common"]]
                          for s in b["compared"]}
                raw_score = {s: fsum(shares[s]) for s in b["compared"]}
                ranked = sorted(b["compared"], key=lambda s: (-raw_score[s], -raw_mean[s], s))
            else:
                ranked = sorted(b["compared"], key=lambda s: (-raw_mean[s], s))
                shares = {s: [sum(graded[s][q]) / len(graded[s][q]) for q in b["common"]] for s in ranked}
            tiers = holm_tiers(shares, ranked, int(self.bootstrap["draws"]), int(self.bootstrap["seed"]))
            for setup in ranked:
                out[setup] |= {"tier": tiers[setup]["tier"], "rank": tiers[setup]["tier"], "tier_test": tiers[setup]}
                out[setup]["above"] = [o for o in ranked if tiers[o]["tier"] > tiers[setup]["tier"]]
            top = [s for s in ranked if tiers[s]["tier"] == 1]
            summary[name] = {"first": top[0] if len(top) == 1 and len(ranked) > 1 else None,
                             "common_questions": len(b["common"]), "setups": len(b["members"])}
            order += ranked + sorted(s for s in b["members"] if s not in b["compared"])
        for setup in graded:
            out[setup].setdefault("rank", None)
            out[setup].setdefault("above", [])
        return {"setups": out, "order": order + sorted(baselines & set(graded)), "boards": summary,
                "ranked_questions": len(ranked_q), "apart_questions": len(apart_q),
                "interval": "bootstrap" if multi else "bootstrap (weighted), wilson (unweighted and groups)",
                "questions": {q: {"group": groups.get(q), "apart": q in apart_q} for q in sorted(rows)}}

    def _scores(self, items: dict[str, float], groups: dict[str, str], multi: bool) -> dict:
        names = list(self.weights)
        if not items:
            return {"score": None, "interval": None, "mean": None, "mean_interval": None,
                    "groups": {g: {"questions": 0, "mean": None, "interval": None} for g in names}}
        qs = sorted(items)
        by_group = {g: [items[q] for q in qs if groups[q] == g] for g in names}
        if missing := [g for g in names if not by_group[g]]:
            raise ValueError(f"group {missing} has no scored question, so the weighted score is undefined")
        values = [items[q] for q in qs]
        rng = random.Random(self.bootstrap["seed"])
        weighted, plain, per_group = [], [], {g: [] for g in names}
        for _ in range(int(self.bootstrap["draws"])):
            means = {g: fmean(rng.choices(v, k=len(v))) for g, v in by_group.items()}
            weighted.append(sum(self.weights[g] * m for g, m in means.items()))
            for g, m in means.items():
                per_group[g].append(m)
            if multi:
                plain.append(fmean(rng.choices(values, k=len(values))))

        def single(v: list[float]) -> list[float]:
            return wilson(round(sum(v)), len(v))

        return {
            "score": round(sum(self.weights[g] * fmean(v) for g, v in by_group.items()), 4),
            "interval": _percentiles(weighted),
            "mean": round(fmean(values), 4),
            "mean_interval": _percentiles(plain) if multi else single(values),
            "groups": {g: {"questions": len(v), "mean": round(fmean(v), 4),
                           "interval": _percentiles(per_group[g]) if multi else single(v)} for g, v in by_group.items()},
        }


def _exact_binomial_two_sided(m: int, pos: int) -> float:
    """Exact two-sided binomial sign test on m non-zero differences with `pos` positive."""
    k_max = min(pos, m - pos)
    tail = 2 * sum(comb(m, k) for k in range(k_max + 1))
    den = 1 << m
    if tail >= den:
        return 1.0
    if m < 1024:
        return tail / den
    # Scale numerator and denominator down by a shared bit shift to avoid float OverflowError.
    shift = m - 1000
    return (tail >> shift) / (den >> shift)


def paired_p(a: list[float], b: list[float], draws: int, rng: random.Random) -> float:
    """Two-sided paired sign-flip permutation p-value on non-zero differences d_i = a_i - b_i.

    With 0 non-zero pairs or exact cancellation returns 1.0. When all non-zero |d_i| are equal
    (e.g. binary single-repeat runs), uses the exact O(m) two-sided binomial sign test for any m.
    Otherwise, for m <= EXACT_SIGN_FLIP_MAX enumerates all 2^m sign flips (using sign-symmetry
    over 2^(m-1) flips with first sign fixed to +1), and for m > EXACT_SIGN_FLIP_MAX uses seeded
    Monte Carlo sign-flip permutations with the Phipson-Smyth (k + 1) / (B + 1) floor.
    """
    if len(a) != len(b):
        raise ValueError(f"paired_p requires equal-length inputs (got {len(a)} and {len(b)})")
    d = [x - y for x, y in zip(a, b) if x != y]
    m = len(d)
    if m == 0:
        return 1.0
    obs = fsum(d)
    scale = fsum(abs(x) for x in d)
    if abs(obs) <= 1e-12 * scale:
        return 1.0
    first_abs = abs(d[0])
    if all(abs(abs(x) - first_abs) <= 1e-12 * first_abs for x in d[1:]):
        return _exact_binomial_two_sided(m, sum(x > 0 for x in d))
    target = max(0.0, abs(obs) - 1e-12 * scale)
    if m <= EXACT_SIGN_FLIP_MAX:
        # Sign symmetry: flipping all signs leaves |total| unchanged, so fix d[0] to +d[0].
        first = d[0]
        rest = d[1:]
        hits = 0

        def _walk(idx: int, total: float) -> None:
            nonlocal hits
            if idx == len(rest):
                if abs(total) >= target:
                    hits += 1
                return
            val = rest[idx]
            _walk(idx + 1, total + val)
            _walk(idx + 1, total - val)

        _walk(0, first)
        return hits / (1 << (m - 1))
    if draws < 1:
        raise ValueError(f"draws must be >= 1 for Monte Carlo sign-flip test (got {draws})")
    abs_d = [abs(x) for x in d]
    lo_thresh = (scale - target) / 2.0
    hi_thresh = (scale + target) / 2.0
    hits = 0
    for _ in range(draws):
        bits = rng.getrandbits(m)
        neg = 0.0
        for x in abs_d:
            if bits & 1:
                neg += x
            bits >>= 1
        if neg <= lo_thresh or neg >= hi_thresh:
            hits += 1
    return (hits + 1) / (draws + 1)


def holm_tiers(shares: dict[str, list[float]], order: list[str], draws: int, seed: int) -> dict[str, dict]:
    """Leader ladder with Holm step-down: the tier leader is tested against every setup left; sorted by p, the i-th
    smallest needs monotone-adjusted p * (m - i) < ALPHA (i from 0) to leave the tier, and the first that fails keeps
    itself and every larger p in the tier. Setups that left start the next tier under the best of them."""
    rng, out, left, tier = random.Random(seed), {}, list(order), 0
    while left:
        tier += 1
        leader, others = left[0], left[1:]
        out[leader] = {"tier": tier, "leader": leader, "p_vs_leader": None}
        tests = sorted((paired_p(shares[leader], shares[s], draws, rng), s) for s in others)
        tied, stop, prev_adj = set(), False, 0.0
        for i, (p, s) in enumerate(tests):
            adj = min(1.0, max(prev_adj, p * (len(tests) - i)))
            prev_adj = adj
            if stop or adj >= ALPHA:
                stop = True
                tied.add(s)
            out[s] = {"tier": tier if s in tied else None, "leader": leader, "p_vs_leader": round(p, 4),
                      "holm_p": round(adj, 4)}
        left = [s for s in others if s not in tied]
    return out


def sign_test(a: dict[str, bool], b: dict[str, bool]) -> dict:
    """Exact two-sided sign test on the questions both setups were scored on; questions they agree on count for neither."""
    shared = a.keys() & b.keys()
    only_a = sum(1 for k in shared if a[k] and not b[k])
    only_b = sum(1 for k in shared if b[k] and not a[k])
    n = only_a + only_b
    p = 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, i) for i in range(min(only_a, only_b) + 1)) / 2**n)
    return {"pairs": len(shared), "only_this": only_a, "only_other": only_b, "p": round(p, 6)}


def plain_board(graded: dict[str, dict[str, list[bool]]], board_of: dict[str, str], baselines: set[str]) -> dict:
    """The public set's board, as obkit published it: a question passes when most of its runs pass; each setup's pass
    rate over its questions with a Wilson interval; setups in one list, best rate first, then the higher Wilson low,
    then the name. A setup starts a new tier when the leader of the tier above passes significantly more of the same
    questions (exact sign test, p < 0.05)."""
    items = {s: {q: 2 * sum(vs) > len(vs) for q, vs in by_q.items()} for s, by_q in graded.items()}
    out = {}
    for setup, by_q in items.items():
        passed, n = sum(by_q.values()), len(by_q)
        rate = round(passed / n, 4) if n else None
        out[setup] = {"board": None if setup in baselines else board_of[setup], "ranked": setup not in baselines,
                      "questions": n, "passed": passed, "scored": n, "rate": rate, "wilson": wilson(passed, n),
                      "score": rate, "interval": wilson(passed, n), "above": []}
    order = sorted(out, key=lambda s: (1, 0.0, 0.0, s) if out[s]["rate"] is None
                   else (0, -out[s]["rate"], -out[s]["wilson"][0], s))
    leader, tier = (order[0] if order else None), 1
    for i, setup in enumerate(order):
        if setup != leader:
            test = sign_test(items[leader], items[setup])
            if test["p"] < ALPHA and test["only_this"] > test["only_other"]:
                tier, leader = tier + 1, setup
        out[setup] |= {"rank": i + 1, "tier": tier}
        if i + 1 < len(order):
            out[setup]["vs_next"] = {"setup": order[i + 1], **sign_test(items[setup], items[order[i + 1]])}
    ranked = [s for s in order if s not in baselines]
    return {"setups": out, "order": order, "interval": "wilson", "first": ranked[0] if ranked else None}


def main(argv: list[str] | None = None) -> int:
    """Re-score a saved run folder offline under `--rank-by mean|score`."""
    p = argparse.ArgumentParser(description="Re-score a saved run folder with Scoring.board().")
    p.add_argument("run_dir", help="run folder containing run.json, board.json, and judged/1.jsonl")
    p.add_argument("--questions", required=True, help="JSONL question file matching the run")
    p.add_argument("--rank-by", default="mean", choices=RANK_BY_CHOICES,
                   help="ordering and paired sign-flip metric (default: mean)")
    p.add_argument("--out", help="optional path to write the re-scored board JSON")
    a = p.parse_args(argv)
    run_dir = Path(a.run_dir)
    meta = json.loads((run_dir / "run.json").read_text())
    existing = json.loads((run_dir / "board.json").read_text())
    if "scoring" not in existing:
        raise SystemExit(f"{run_dir / 'board.json'} has no 'scoring' block (plain public board)")
    block = {k: v for k, v in existing["scoring"].items()
             if k in ("sets", "apart", "groups", "bootstrap", "attempts", "unfinished_max", "halt_after")}
    rows = {r["task_id"]: r for r in map(json.loads, filter(str.strip, Path(a.questions).read_text().splitlines()))}
    graded: dict[str, dict[str, list[bool]]] = {arm: {} for arm in meta["setups"]}
    for j in map(json.loads, filter(str.strip, (run_dir / "judged" / "1.jsonl").read_text().splitlines())):
        if j["setup"] in graded and j["passed"] is not None:
            graded[j["setup"]].setdefault(j["question"], []).append(j["passed"])
    board_of = {arm: info["variant"] for arm, info in meta["setups"].items()}
    baselines = {arm for arm, info in meta["setups"].items() if info["baseline"]}
    sb = Scoring(block, rank_by=a.rank_by).board(meta["set"], rows, graded, board_of, baselines)
    if a.out:
        Path(a.out).write_text(json.dumps(sb, indent=1) + "\n")
    print(f"rank_by={a.rank_by}")
    for arm in sb["order"]:
        e = sb["setups"][arm]
        print(f"{arm:34s} {e['board'] or 'baseline':18s} tier {e['rank'] or '-':>2} "
              f"mean {e['mean'] if e['mean'] is not None else '-'} "
              f"score {e['score'] if e['score'] is not None else '-'} "
              f"partial {len(e['partial_questions'])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
