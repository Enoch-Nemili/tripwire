"""Replays history through the live memory to make a training table.

Fraud reports are fed in at the moment the bank would have received them, never earlier.
"""

from __future__ import annotations

import heapq

import numpy as np

from .memory import FIELDS, Memory
from .world import World


def build(w: World) -> np.ndarray:
    memory = Memory()
    x = np.empty((len(w.payments), len(FIELDS)), dtype=np.float32)
    late: list[tuple[float, int]] = []
    for i, p in enumerate(w.payments):
        while late and late[0][0] <= p.t:
            memory.report(w.payments[heapq.heappop(late)[1]])
        x[i] = memory.describe(p)
        memory.learn(p)
        if w.truth[i].fraud:
            heapq.heappush(late, (w.truth[i].known_at, i))
    return x
