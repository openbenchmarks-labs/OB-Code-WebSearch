"""The board: how graded answers become each setup's score, range and rank, by the `scoring` block of benchmark.yaml.

A question scores the share of its graded runs that passed. Questions whose `apart` field matches run `apart.repeats`
times and are reported beside the ranking. The main score weights each group's mean question score; the unweighted
mean and each group's mean are shown beside it. The 95% range is a bootstrap over questions that keeps a question's
runs together and redraws within each group; a set run once gives the unweighted and group means a Wilson interval.

Each board (a mode) is compared on its own; a baseline is scored but never ranked. A ranked question is unfinished for
a setup when none of its runs has a graded answer. A board's setups are compared on the ranked questions every compared
setup finished; a setup with more than `unfinished_max` unfinished questions is left out of that set, scored on its own
finished questions and not ranked. Setups are ordered by their plain mean (the pass rate over questions) and tiered by a
paired bootstrap over the common questions on each question's share, with Holm correction down the leader ladder
(`holm_tiers`): a setup shares its tier leader's tier unless the leader beats it, Holm-adjusted,
at p < 0.05. Rank is the tier; a board names a first only when tier 1 has one setup.

A set the block does not name (the public set) gets the plain board obkit published: a question passes when most of
its runs pass, a pass rate over questions with a Wilson interval, and tiers by an exact sign test against each tier's
leader (`plain_board`).
"""

from __future__ import annotations

import random
from math import comb, sqrt
from statistics import fmean

Z95 = 1.959963984540054
ALPHA = 0.05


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
    def __init__(self, block: dict):
        self.block = block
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

    def board(self, set_name: str, rows: dict[str, dict], graded: dict[str, dict[str, list[bool]]],
              board_of: dict[str, str], baselines: set[str]) -> dict:
        """Per setup its scores and rank, from `graded`: setup -> question -> verdicts of its graded runs."""
        ranked_q = sorted(q for q, row in rows.items() if not self.is_apart(row))
        apart_q = sorted(q for q, row in rows.items() if self.is_apart(row))
        groups = {q: self.group(rows[q]) for q in ranked_q}
        multi = any(self.repeats(set_name, rows[q]) > 1 for q in ranked_q)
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
            out[setup] = {
                "board": None if setup in baselines else board_of[setup],
                "ranked": compared,
                "questions": len(on),
                **self._scores(items, groups, multi),
                "unfinished": unfinished[setup],
                "apart": {"questions": len(apart_q), "passed": sum(apart_runs), "scored": len(apart_runs),
                          "rate": round(sum(apart_runs) / len(apart_runs), 4) if apart_runs else None,
                          "wilson": wilson(sum(apart_runs), len(apart_runs))},
            }
        order, summary = [], {}
        for name, b in boards.items():
            ranked = sorted(b["compared"], key=lambda s: (-out[s]["mean"], s))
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


def paired_p(a: list[float], b: list[float], draws: int, rng: random.Random) -> float:
    """Two-sided paired bootstrap p-value for the mean of a - b, resampling questions."""
    d = [x - y for x, y in zip(a, b)]
    n, le, ge = len(d), 0, 0
    for _ in range(draws):
        m = sum(d[rng.randrange(n)] for _ in range(n))
        le += m <= 0
        ge += m >= 0
    return min(1.0, 2 * min(le, ge) / draws)


def holm_tiers(shares: dict[str, list[float]], order: list[str], draws: int, seed: int) -> dict[str, dict]:
    """Leader ladder with Holm step-down: the tier leader is tested against every setup left; sorted by p, the i-th
    smallest needs p * (m - i) < ALPHA (i from 0) to leave the tier, and the first that fails keeps itself and every
    larger p in the tier. Setups that left start the next tier under the best of them."""
    rng, out, left, tier = random.Random(seed), {}, list(order), 0
    while left:
        tier += 1
        leader, others = left[0], left[1:]
        out[leader] = {"tier": tier, "leader": leader, "p_vs_leader": None}
        tests = sorted((paired_p(shares[leader], shares[s], draws, rng), s) for s in others)
        tied, stop = set(), False
        for i, (p, s) in enumerate(tests):
            if stop or p * (len(tests) - i) >= ALPHA:
                stop = True
                tied.add(s)
            out[s] = {"tier": tier if s in tied else None, "leader": leader, "p_vs_leader": round(p, 4),
                      "holm_p": round(min(1.0, p * (len(tests) - i)), 4)}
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
    then the name. Baselines keep their scores and display positions but take no part in ranking or comparisons.
    A setup starts a new tier when the leader of the tier above passes significantly more of the same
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
    ranked = [s for s in order if s not in baselines]
    for setup in baselines.intersection(out):
        out[setup] |= {"rank": None, "tier": None}
    leader, tier = (ranked[0] if ranked else None), 1
    for i, setup in enumerate(ranked):
        if setup != leader:
            test = sign_test(items[leader], items[setup])
            if test["p"] < ALPHA and test["only_this"] > test["only_other"]:
                tier, leader = tier + 1, setup
        out[setup] |= {"rank": i + 1, "tier": tier}
        if i + 1 < len(ranked):
            other = ranked[i + 1]
            out[setup]["vs_next"] = {"setup": other, **sign_test(items[setup], items[other])}
    return {"setups": out, "order": order, "interval": "wilson", "first": ranked[0] if ranked else None}
