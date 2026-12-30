"""A check on real payments: 284,807 from European cards over two days in September 2013.

The bank hid what each column means, so the memory and the reasons can't be used here. This only asks
whether the same learner, with the same settings, ranks real fraud well.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.preprocessing import QuantileTransformer

from .evaluate import top
from .judge import SETTINGS


def fetch() -> tuple[np.ndarray, np.ndarray]:
    from sklearn.datasets import fetch_openml

    d = fetch_openml(data_id=1597, as_frame=True, parser="pandas")
    x, y = np.asarray(d.data, dtype=np.float32), np.asarray([str(v).strip("'\"") == "1" for v in d.target])
    if len(x) != 284_807 or y.sum() != 492:
        raise ValueError(f"expected 284,807 payments with 492 frauds, got {len(x):,} with {y.sum()}")
    return x, y


def check(x: np.ndarray, y: np.ndarray, per_1000: float = 1.0) -> dict[str, Any]:
    """Learns from the first 70% in time order, stops learning by the next 10%, and is judged on the last 20%."""
    import lightgbm as lgb

    a, b = int(0.7 * len(x)), int(0.8 * len(x))
    data = lgb.Dataset(x[:a], y[:a])
    model = lgb.train(SETTINGS, data, 600, valid_sets=[lgb.Dataset(x[a:b], y[a:b], reference=data)], callbacks=[lgb.early_stopping(40, verbose=False)])
    flat = QuantileTransformer(output_distribution="normal", subsample=60_000, random_state=0).fit(x[:a])
    line = LogisticRegression(max_iter=400).fit(flat.transform(x[:a]), y[:a])
    said = {"Tripwire's learner": np.asarray(model.predict(x[b:])), "logistic regression": line.predict_proba(flat.transform(x[b:]))[:, 1]}
    out: dict[str, Any] = {"payments": len(x) - b, "fraud": int(y[b:].sum()), "per_1000": per_1000}
    for name, c in said.items():
        out[name] = {"ranking": float(average_precision_score(y[b:], c)), "caught": int((top(c, y[b:], per_1000)[y[b:]] > 0).sum())}
    return out
