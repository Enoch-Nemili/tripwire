"""Hand-written rules, the kind many banks start with. The thing to beat."""

from __future__ import annotations

import numpy as np

from .memory import FIELDS

RULES = [
    (4, "three or more tiny payments in an hour", lambda v: v("tiny_1h") >= 3),
    (4, "travelled faster than a plane", lambda v: (v("speed") > 600) & (v("miles_from_last") > 200)),
    (3, "new device and a big amount", lambda v: (v("new_device") == 1) & (v("amount") > 200)),
    (3, "several payments and a lot of money in an hour", lambda v: (v("paid_1h") >= 3) & (v("spent_1h") > 250)),
    (2, "far from home", lambda v: v("miles_from_home") > 300),
    (2, "much more than usual", lambda v: v("times_usual") > 6),
    (1, "new device", lambda v: v("new_device") == 1),
    (1, "middle of the night", lambda v: v("night") == 1),
    (1, "never used this shop", lambda v: v("new_shop") == 1),
    (2, "shop with fraud reports", lambda v: v("shop_reports") >= 3),
]


def points(x: np.ndarray) -> np.ndarray:
    def v(name: str) -> np.ndarray:
        return x[:, FIELDS.index(name)]

    return sum((w * test(v).astype(float) for w, _, test in RULES), np.zeros(len(x))) + np.minimum(v("amount"), 5000) / 10_000  # bigger first, among equals
