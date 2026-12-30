"""The live system: one payment in, one decision out.

It survives the untidy parts of real traffic: the same payment sent twice, payments that arrive late,
and being switched off halfway through.
"""

from __future__ import annotations

import pickle
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .judge import ACTIONS, Costs, choose
from .memory import FIELDS, Memory
from .world import Payment

REPORTS, FRAUD = FIELDS.index("shop_reports"), FIELDS.index("shop_fraud")


@dataclass
class Decision:
    id: int
    action: str  # approve, ask or block
    chance: float
    reasons: list[str]
    micros: float
    numbers: list[float] = field(repr=False, default_factory=list)


class Engine:
    def __init__(self, judge: Any, memory: Memory | None = None, costs: Costs | None = None, safety_net: bool = True) -> None:
        self.judge, self.memory, self.costs, self.safety_net = judge, memory or Memory(), costs or Costs(), safety_net
        self.done: dict[int, Decision] = {}  # recent answers, so a repeat gets the same one
        self.order: deque[int] = deque()
        self.waiting: dict[int, Payment] = {}  # asked, and not answered yet

    def decide(self, p: Payment) -> Decision:
        """Looks, but doesn't remember. ``handle`` is what live traffic uses."""
        start = time.perf_counter()
        x = self.memory.describe(p)
        chance = float(self.judge.chance(np.asarray(x, dtype=np.float32))[0])
        action = int(choose(np.array([chance]), np.array([p.amount]), self.costs)[0])
        reasons: list[str] = []
        if self.safety_net and action == 0 and x[REPORTS] >= 3 and x[FRAUD] > 0.05:
            action, reasons = 1, [f"{x[REPORTS]:.0f} customers have reported fraud at this shop, so every payment there is being checked."]
        if action and not reasons:
            reasons = self.judge.why(x) or ["Several small signs together, none of them strong alone."]
        return Decision(p.id, ACTIONS[action], chance, reasons, (time.perf_counter() - start) * 1e6, x)

    def handle(self, p: Payment) -> Decision:
        if p.id in self.done:
            return self.done[p.id]
        d = self.decide(p)
        if d.action == "approve":
            self.memory.learn(p)
        elif d.action == "ask":
            self.waiting[p.id] = p
        self.done[p.id] = d
        self.order.append(p.id)
        if len(self.order) > 200_000:
            self.done.pop(self.order.popleft(), None)
        return d

    def answer(self, payment_id: int, it_was_me: bool) -> None:
        """The customer replied to "is this you?"."""
        p = self.waiting.pop(payment_id, None)
        if p is None:
            return
        if it_was_me:
            self.memory.learn(p)
            self.memory.confirm(p)
        else:
            self.memory.report(p)

    def report(self, p: Payment) -> None:
        """Fraud confirmed later, by a customer reading their statement."""
        self.memory.report(p)

    def save(self, path: Path) -> None:
        part = path.with_suffix(".part")  # written aside first, so a crash can't leave half a file
        part.write_bytes(pickle.dumps((self.memory, self.done, self.order, self.waiting)))
        part.replace(path)

    def load(self, path: Path) -> None:
        """Only for files this program wrote. Never open a pickle from anywhere else."""
        self.memory, self.done, self.order, self.waiting = pickle.loads(path.read_bytes())
