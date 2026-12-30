"""Turns a described payment into a chance of fraud, a decision, and reasons a person can read."""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import lightgbm as lgb
import numpy as np

from .memory import FIELDS

SETTINGS = {
    "objective": "binary", "learning_rate": 0.05, "num_leaves": 31, "min_data_in_leaf": 80, "feature_fraction": 0.7, "bagging_fraction": 0.8,
    "bagging_freq": 1, "lambda_l2": 5.0, "max_bin": 127, "verbosity": -1, "seed": 5, "deterministic": True, "force_row_wise": True, "num_threads": 2,
}  # fmt: skip


@dataclass(frozen=True)
class Costs:
    """What each mistake costs, in dollars. Guesses, written down so they can be argued with."""

    fee: float = 15.0  # paperwork on every missed fraud, on top of the money lost
    ask: float = 0.50  # texting an honest customer "is this you?"
    ask_lost: float = 0.03  # honest customers who give up when asked
    ask_beaten: float = 0.10  # criminals who get past the question
    block: float = 20.0  # turning away an honest customer


ACTIONS = ["approve", "ask", "block"]


def choose(chance: np.ndarray, amount: np.ndarray, c: Costs = Costs()) -> np.ndarray:  # noqa: B008
    """The cheapest action on average. 0 approve, 1 ask, 2 block."""
    loss, honest = chance * (amount + c.fee), 1 - chance
    approve = loss
    ask = c.ask + c.ask_beaten * loss + c.ask_lost * honest * c.block
    block = honest * c.block
    return np.argmin(np.stack([approve, ask, block]), axis=0)


class Judge:
    def __init__(self, booster: lgb.Booster, slope: float = 1.0, shift: float = 0.0) -> None:
        self.booster, self.slope, self.shift = booster, slope, shift

    @classmethod
    def train(cls, x: np.ndarray, y: np.ndarray, vx: np.ndarray, vy: np.ndarray, w: np.ndarray | None = None, vw: np.ndarray | None = None) -> Judge:
        data = lgb.Dataset(x, y, weight=w, feature_name=FIELDS, free_raw_data=True)
        booster = lgb.train(SETTINGS, data, 600, valid_sets=[lgb.Dataset(vx, vy, weight=vw, reference=data)], callbacks=[lgb.early_stopping(40, verbose=False)])
        raw = np.asarray(booster.predict(vx, raw_score=True))
        slope, shift = straighten(raw, vy, vw)
        return cls(booster, slope, shift)

    def chance(self, x: np.ndarray) -> np.ndarray:
        raw = np.asarray(self.booster.predict(np.atleast_2d(x), raw_score=True, num_threads=1 if np.ndim(x) == 1 else 0))
        return 1 / (1 + np.exp(-(self.slope * raw + self.shift)))

    def why(self, x: Sequence[float], most: int = 3) -> list[str]:
        """The strongest reasons this payment looks risky, as sentences with the real numbers in them."""
        push = np.asarray(self.booster.predict(np.atleast_2d(np.asarray(x, dtype=np.float32)), pred_contrib=True, num_threads=1))[0][:-1]
        v = dict(zip(FIELDS, x, strict=True))
        total: dict[str, float] = {}
        for name, p in zip(FIELDS, push, strict=True):
            total[TOPIC[name]] = total.get(TOPIC[name], 0) + float(p)
        out: list[str] = []
        for topic in sorted(total, key=lambda k: -total[k]):
            if total[topic] <= 0.15 or len(out) == most:
                break
            if text := SAY[topic](v):
                out.append(text)
        return out

    def save(self, folder: Path) -> None:
        folder.mkdir(parents=True, exist_ok=True)
        self.booster.save_model(str(folder / "model.txt"))
        (folder / "judge.json").write_text(json.dumps({"slope": self.slope, "shift": self.shift, "fields": FIELDS}))

    @classmethod
    def load(cls, folder: Path) -> Judge:
        d = json.loads((folder / "judge.json").read_text())
        if d["fields"] != FIELDS:
            raise ValueError("this model was trained on different numbers from the ones the live system works out")
        return cls(lgb.Booster(model_file=str(folder / "model.txt")), d["slope"], d["shift"])


def straighten(raw: np.ndarray, y: np.ndarray, weight: np.ndarray | None = None, steps: int = 100) -> tuple[float, float]:
    """Fits two numbers so that "10%" really means about one in ten (Platt scaling, by careful Newton steps)."""
    k = np.ones(len(y)) if weight is None else weight
    mid, wide = float(raw.mean()), float(raw.std()) or 1.0
    z, rate = (raw - mid) / wide, float(np.clip((k * y).sum() / k.sum(), 1e-6, 1 - 1e-6))
    now = np.array([0.0, math.log(rate / (1 - rate))])

    def wrong(v: np.ndarray) -> float:
        s = v[0] * z + v[1]
        return float((k * (np.logaddexp(0, s) - y * s)).sum() + 5e-4 * v[0] ** 2)

    best = wrong(now)
    for _ in range(steps):
        p = 1 / (1 + np.exp(-np.clip(now[0] * z + now[1], -500, 500)))
        w = k * p * (1 - p)
        g = np.array([(k * (p - y) * z).sum() + 1e-3 * now[0], (k * (p - y)).sum()])
        h = np.array([[(w * z * z).sum() + 1e-3, (w * z).sum()], [(w * z).sum(), w.sum() + 1e-6]])
        step, size = np.linalg.solve(h, g), 1.0
        while size > 1e-6 and wrong(now - size * step) > best:
            size /= 2
        now = now - size * step if size > 1e-6 else now
        if size <= 1e-6 or best - wrong(now) < 1e-9:
            break
        best = wrong(now)
    return float(now[0] / wide), float(now[1] - now[0] * mid / wide)


# ---- reasons ------------------------------------------------------------------------------------
TOPIC = {
    "amount": "size", "log_amount": "size", "times_usual": "size", "above_usual": "size", "times_usual_here": "size", "spent_24h_ratio": "burst_money",
    "hour": "time", "night": "time", "unusual_hour": "time", "online": "how", "minutes_since_last": "burst", "paid_10m": "burst", "paid_1h": "burst",
    "paid_24h": "burst", "paid_7d": "burst", "spent_1h": "burst_money", "spent_24h": "burst_money", "shops_1h": "burst", "tiny_1h": "tiny",
    "miles_from_home": "place", "miles_from_last": "place", "speed": "speed", "days_in_area": "place", "new_device": "device", "device_days": "device",
    "device_cards": "device", "new_shop": "shop", "new_kind": "shop", "history": "history", "shop_days": "shop_young", "shop_paid_24h": "shop_young",
    "shop_growth": "shop_young", "shop_newcomers": "shop_young", "shop_fraud": "shop_bad", "shop_reports": "shop_bad", "card_reports": "card_bad",
}  # fmt: skip


def nth(n: int) -> str:
    return f"{n}{'th' if 10 < n % 100 < 14 else {1: 'st', 2: 'nd', 3: 'rd'}.get(n % 10, 'th')}"


def _size(v: dict[str, float]) -> str:
    if v["times_usual"] >= 1.8:
        return f"It's {v['times_usual']:.0f} times what this customer usually spends." if v["times_usual"] >= 2.5 else "It's about twice what this customer usually spends."
    return f"${v['amount']:,.2f} is an unusual amount for this customer." if v["times_usual"] < 0.35 else ""


def _speed(v: dict[str, float]) -> str:
    return f"The card was used {v['miles_from_last']:,.0f} miles away only {away(v)} earlier." if v["speed"] > 400 and v["miles_from_last"] > 60 else ""


def away(v: dict[str, float]) -> str:
    h = v["miles_from_last"] / v["speed"]
    return f"{h * 60:.0f} minutes" if h < 1.5 else f"{h:.0f} hours"


SAY: dict[str, Callable[[dict[str, float]], str]] = {
    "size": _size,
    "time": lambda v: "It's in the middle of the night." if v["night"] else "This customer rarely pays at this hour." if v["unusual_hour"] > 0.93 else "",
    "how": lambda v: "",
    "burst": lambda v: f"The card was used {v['paid_1h']:.0f} times in the last hour." if v["paid_1h"] >= 2 else f"It's the {nth(int(v['paid_24h']) + 1)} payment in a day." if v["paid_24h"] >= 5 else "",
    "burst_money": lambda v: f"${v['spent_24h'] + v['amount']:,.0f} has gone out in one day." if v["spent_24h_ratio"] > 4 and v["spent_24h"] > 0 else "",
    "tiny": lambda v: f"{v['tiny_1h']:.0f} tiny payments came just before it, a sign of someone testing a card." if v["tiny_1h"] >= 2 else "",
    "place": lambda v: f"It's {v['miles_from_home']:,.0f} miles from where this customer usually shops." if v["miles_from_home"] > 60 else "",
    "speed": _speed,
    "device": lambda v: "It came from a device this customer has never used." if v["new_device"] else f"The device was first seen {v['device_days'] * 24:.0f} hours ago." if 0 < v["device_days"] < 1 else "",
    "shop": lambda v: "They've never paid this shop before." if v["new_shop"] else "",
    "history": lambda v: "There's very little history on this card." if v["history"] < 8 else "",
    "shop_young": lambda v: f"The shop only appeared {v['shop_days']:.0f} days ago." if v["shop_days"] < 21 else "Almost everyone paying this shop lately is new to it." if v["shop_newcomers"] > 0.7 else "",
    "shop_bad": lambda v: f"{v['shop_reports']:.0f} customers have reported fraud at this shop." if v["shop_reports"] >= 2 else "",
    "card_bad": lambda v: "This card has had fraud reported before." if v["card_reports"] else "",
}  # fmt: skip
