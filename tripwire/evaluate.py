"""Tests the judge the way it would really be used: forwards in time, with only what was known by then."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.preprocessing import QuantileTransformer

from .judge import Costs, Judge, choose, straighten
from .rules import points
from .world import DAY, TACTICS, World

START, SETTLE, CHECK = 10, 3, 14  # skip the first days; ignore the last few, when almost nothing is reported yet; days held back for checking


class History:
    """A world as columns, with the labels a bank would have had on any given day."""

    def __init__(self, w: World, x: np.ndarray) -> None:
        self.w, self.x = w, x
        self.day = np.array([p.t for p in w.payments]) / DAY
        self.amount = np.array([p.amount for p in w.payments])
        self.fraud = np.array([t.fraud for t in w.truth])
        self.known = np.array([t.known_at for t in w.truth]) / DAY
        self.tactic = np.array([t.tactic for t in w.truth])
        self.life = np.array([t.life for t in w.truth])

    def between(self, a: float, b: float) -> np.ndarray:
        return (self.day >= a) & (self.day < b)

    def labels(self, on: float) -> np.ndarray:
        return self.fraud & (self.known <= on)

    def split(self, on: float, settle: float = SETTLE) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Training rows, checking rows, and the labels known on that day."""
        return self.between(START, on - settle - CHECK), self.between(on - settle - CHECK, on - settle), self.labels(on)

    def still_coming(self, on: float) -> np.ndarray:
        """How much each reported fraud should count for, given how many like it aren't reported yet.

        If only half of last week's fraud has been reported so far, each report stands for two.
        How fast reports arrive is learned from older fraud, which has all come in.
        """
        old = self.labels(on) & (self.day < on - 60)
        waits = np.sort((self.known - self.day)[old])
        weight = np.ones(len(self.day))
        if len(waits) >= 50:
            arrived = np.searchsorted(waits, on - self.day, side="right") / len(waits)
            y = self.labels(on)
            weight[y] = 1 / np.clip(arrived[y], 0.2, 1)
        return weight

    def train(self, on: float, settle: float = SETTLE, correct: bool = True) -> Judge:
        a, b, y = self.split(on, settle)
        w = self.still_coming(on) if correct else np.ones(len(y))
        return Judge.train(self.x[a], y[a], self.x[b], y[b], w[a], w[b])


def score(h: History, rows: np.ndarray, chance: np.ndarray, act: np.ndarray, c: Costs = Costs()) -> dict[str, Any]:  # noqa: B008
    y, amount = h.fraud[rows], h.amount[rows]
    stopped = y & (act > 0)
    lost = (amount[y] + c.fee) * np.where(act[y] == 0, 1.0, np.where(act[y] == 1, c.ask_beaten, 0.0))
    honest = ~y
    hassle = c.ask * (act[honest] == 1).sum() + c.block * ((act[honest] == 2).sum() + c.ask_lost * (act[honest] == 1).sum())
    return {
        "payments": int(rows.sum()), "fraud": int(y.sum()), "fraud_dollars": float(amount[y].sum()),
        "ranking": float(average_precision_score(y, chance)),
        "caught": float(stopped.sum() / y.sum()), "dollars_caught": float(amount[stopped].sum() / amount[y].sum()),
        "bothered_per_1000": float(1000 * (act[honest] > 0).mean()), "blocked_per_1000": float(1000 * (act[honest] == 2).mean()),
        "cost": float(lost.sum() + hassle), "cost_of_doing_nothing": float((amount[y] + c.fee).sum()),
        "by_tactic": {t: [int((act[y & (h.tactic[rows] == t)] > 0).sum()), int((y & (h.tactic[rows] == t)).sum())] for t in TACTICS},
        "bothered_by_life": {k or "ordinary": float(1000 * (act[honest & (h.life[rows] == k)] > 0).mean()) for k in ("", "holiday", "new phone", "splurge", "gaming")},
    }  # fmt: skip


def top(chance: np.ndarray, y: np.ndarray, per_1000: float) -> np.ndarray:
    """Stops the riskiest payments until ``per_1000`` honest ones have been bothered. For fair comparisons."""
    cut = np.sort(chance[~y])[::-1][max(0, int(per_1000 / 1000 * (~y).sum()) - 1)]
    return (chance > cut).astype(int)


class Simple:
    """Any plain score, straightened so its chances can be trusted. Lets a rival use the same engine as ours."""

    def __init__(self, raw: Callable[[np.ndarray], np.ndarray], x: np.ndarray, y: np.ndarray, w: np.ndarray) -> None:
        self.raw = raw
        self.slope, self.shift = straighten(raw(x), y, w)

    def chance(self, x: np.ndarray) -> np.ndarray:
        return np.asarray(1 / (1 + np.exp(-np.clip(self.slope * self.raw(np.atleast_2d(x)) + self.shift, -50, 50))))

    def why(self, x: Any, most: int = 3) -> list[str]:
        return []


def rules(h: History, on: float) -> Simple:
    _, b, y = h.split(on)
    return Simple(points, h.x[b], y[b], h.still_coming(on)[b])


def simple_statistics(h: History, on: float) -> Simple:
    """Logistic regression, given the same numbers and the same help with late reports."""
    a, b, y = h.split(on)
    w = h.still_coming(on)
    flat = QuantileTransformer(output_distribution="normal", subsample=60_000, random_state=0).fit(h.x[a])
    line = LogisticRegression(max_iter=400, alpha=3.0).fit(flat.transform(h.x[a]), y[a], sample_weight=w[a])
    return Simple(lambda x: np.asarray(line.decision_function(flat.transform(x))), h.x[b], y[b], w[b])


def weekly(h: History, first: float, teach: Callable[[History, float], Any], every: float = 7.0) -> np.ndarray:
    """Chances for every payment after ``first``, from something taught again each week."""
    out, on = np.zeros(len(h.x)), first
    while on < h.w.days:
        rows = h.between(on, on + every)
        out[rows] = teach(h, on).chance(h.x[rows])
        on += every
    return out


def over_time(h: History, first: float, every: float = 7.0, settle: float = SETTLE, correct: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """Chances for every payment after ``first``: from a model that never changes, and one retrained weekly."""
    end, still = float(h.w.days), h.train(first, settle, correct)
    fixed, fresh = np.zeros(len(h.x)), np.zeros(len(h.x))
    on = first
    while on < end:
        rows = h.between(on, min(on + every, end))
        fixed[rows] = still.chance(h.x[rows])
        fresh[rows] = (still if on == first else h.train(on, settle, correct)).chance(h.x[rows])
        on += every
    return fixed, fresh


def honest_chances(chance: np.ndarray, y: np.ndarray, edges: tuple[float, ...] = (0, 0.01, 0.05, 0.2, 0.5, 0.8, 1.01)) -> list[tuple[float, float, int]]:
    """When it says 20%, is it right about 20% of the time? Returns said, true, how many."""
    out = []
    for a, b in zip(edges, edges[1:], strict=False):
        m = (chance >= a) & (chance < b)
        if m.sum():
            out.append((float(chance[m].mean()), float(y[m].mean()), int(m.sum())))
    return out


__all__ = ["History", "choose", "honest_chances", "over_time", "rules", "score", "simple_statistics", "top", "weekly"]
