"""Runs a world through the live engine, where decisions have consequences.

Stopping a thief gets the card replaced, so the rest of that spree never happens. Asking an honest
customer annoys them a little. Being fooled means the thief looks trusted afterwards.
"""

from __future__ import annotations

import heapq
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .engine import Engine
from .evaluate import CHECK, SETTLE, START, History
from .judge import Costs, Judge
from .memory import Memory
from .world import DAY, TACTICS


@dataclass
class Log:
    day: list[float] = field(default_factory=list)
    id: list[int] = field(default_factory=list)
    action: list[str] = field(default_factory=list)
    chance: list[float] = field(default_factory=list)
    micros: list[float] = field(default_factory=list)
    stopped: list[bool] = field(default_factory=list)
    reasons: dict[int, list[str]] = field(default_factory=dict)
    never_happened: int = 0  # fraud that couldn't follow, because the card was already replaced


def warm(h: History, until: float) -> tuple[Memory, list[tuple[float, int]]]:
    """Memory as it stood on ``until``, and the fraud reports still to come."""
    memory = Memory()
    late: list[tuple[float, int]] = []
    for i, p in enumerate(h.w.payments):
        if p.t >= until * DAY:
            break
        while late and late[0][0] <= p.t:
            memory.report(h.w.payments[heapq.heappop(late)[1]])
        memory.learn(p)
        if h.fraud[i]:
            heapq.heappush(late, (h.w.truth[i].known_at, int(i)))
    return memory, late


def run(h: History, start: float, judge: Any, retrain: bool = True, safety_net: bool = True, trust: bool = True, seed: int = 0) -> Log:
    costs, log = Costs(), Log()
    memory, late = warm(h, start)
    engine = Engine(judge, memory, costs, safety_net)
    luck = np.random.default_rng(seed).random(len(h.x))  # same luck for every version being compared
    x, known, seen = h.x.copy(), h.known.copy(), h.day < start
    replaced: set[int] = set()
    next_school = start + 7
    for i in np.flatnonzero(h.day >= start):
        p, fraud = h.w.payments[i], bool(h.fraud[i])
        while late and late[0][0] <= p.t:
            j = heapq.heappop(late)[1]
            engine.report(h.w.payments[j])
            replaced.add(h.w.payments[j].card)
        if retrain and h.day[i] >= next_school:
            engine.judge = relearn(h, x, known, seen, next_school)
            next_school += 7
        if fraud and p.card in replaced:
            log.never_happened += 1
            continue
        d = engine.handle(p)
        x[i], seen[i] = d.numbers, True
        fooled = d.action == "ask" and fraud and luck[i] < costs.ask_beaten
        stopped = fraud and d.action != "approve" and not fooled
        if d.action == "ask":
            engine.answer(p.id, not stopped)
            if not trust and not stopped:
                forget(engine.memory, p.card)
        if stopped:
            replaced.add(p.card)
            known[i] = h.day[i]
            if d.action == "block":
                engine.report(p)
        elif fraud:
            heapq.heappush(late, (h.w.truth[i].known_at, int(i)))
        log.day.append(float(h.day[i]))
        log.id.append(int(i))
        log.action.append(d.action)
        log.chance.append(d.chance)
        log.micros.append(d.micros)
        log.stopped.append(stopped)
        if d.action != "approve":
            log.reasons[int(i)] = d.reasons
    return log


def forget(memory: Memory, card: int) -> None:
    memory.cards[card].trusted = None


def relearn(h: History, x: np.ndarray, known: np.ndarray, seen: np.ndarray, on: float) -> Judge:
    """A new model from what the live system itself saw, and the reports in by now."""
    view = History.__new__(History)
    view.w, view.x, view.day, view.amount, view.fraud, view.known, view.tactic, view.life = h.w, x, h.day, h.amount, h.fraud, known, h.tactic, h.life
    y, w = view.labels(on) & seen, view.still_coming(on)
    a = seen & view.between(START, on - SETTLE - CHECK)
    b = seen & view.between(on - SETTLE - CHECK, on - SETTLE)
    return Judge.train(x[a], y[a], x[b], y[b], w[a], w[b])


def score(h: History, log: Log) -> dict[str, Any]:
    c, i = Costs(), np.array(log.id)
    act, y, amount, stopped = np.array(log.action), h.fraud[i], h.amount[i], np.array(log.stopped)
    missed, honest = y & ~stopped, ~y
    asked, blocked = honest & (act == "ask"), honest & (act == "block")
    first: dict[str, list[int]] = {}
    for t in TACTICS:
        cards = np.unique(np.array([h.w.payments[k].card for k in i[y & (h.tactic[i] == t)]], dtype=int))
        lost = np.array([amount[missed & (h.tactic[i] == t)].sum()])
        first[t] = [int((stopped & (h.tactic[i] == t)).sum()), len(cards), int(lost[0])]
    return {
        "payments": len(i), "fraud_tried": int(y.sum()), "never_happened": log.never_happened, "missed": int(missed.sum()), "money_lost": float(amount[missed].sum()),
        "asked_per_1000": float(1000 * asked.sum() / honest.sum()), "blocked_per_1000": float(1000 * blocked.sum() / honest.sum()),
        "cost": float((amount[missed] + c.fee).sum() + c.ask * asked.sum() + c.block * (blocked.sum() + c.ask_lost * asked.sum())),
        "by_tactic": first,  # sprees stopped, cards attacked, dollars lost
        "asked_by_life": {k or "ordinary": float(1000 * (asked | blocked)[honest & (h.life[i] == k)].sum() / max(1, (honest & (h.life[i] == k)).sum())) for k in ("", "holiday", "new phone", "splurge", "gaming")},
        "micros": {str(q): float(np.percentile(log.micros, q)) for q in (50, 95, 99, 99.9)},
    }  # fmt: skip


def nothing(h: History, start: float) -> dict[str, float]:
    """What the same weeks cost with no fraud checks. Cards are still replaced once a customer reports."""
    replaced: dict[int, float] = {}
    lost = n = 0.0
    for i in np.flatnonzero(h.fraud):
        p = h.w.payments[i]
        if h.day[i] >= start and replaced.get(p.card, 1e9) > h.day[i]:
            lost, n = lost + p.amount, n + 1
        replaced[p.card] = min(replaced.get(p.card, 1e9), h.known[i])
    return {"money_lost": lost, "cost": lost + Costs().fee * n, "missed": n}
