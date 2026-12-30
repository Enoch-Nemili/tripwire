"""A made-up city of card payments: honest people, the odd things honest people do, and fraud.

Fraud is only hard to spot because normal life is messy. So customers here go on holiday, buy a new
phone, splurge, and play games with tiny payments. A sixth fraud tactic only starts partway through,
so nothing trained before then has ever seen it.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import NamedTuple

import numpy as np

DAY, HOUR = 86_400.0, 3_600.0
CITIES = {  # rough coordinates, only used for distances
    "New York": (40.7, -74.0), "Boston": (42.4, -71.1), "Washington": (38.9, -77.0), "Richmond": (37.5, -77.4), "Atlanta": (33.7, -84.4),
    "Miami": (25.8, -80.2), "Chicago": (41.9, -87.6), "Dallas": (32.8, -96.8), "Denver": (39.7, -105.0), "Phoenix": (33.4, -112.1),
    "Seattle": (47.6, -122.3), "San Francisco": (37.8, -122.4),
}  # fmt: skip
NAMES = list(CITIES)
PLACES = np.array([CITIES[n] for n in NAMES])
# category: (typical amount, spread, share of a person's payments, share of shops that are online)
KINDS = {
    "groceries": (42, 0.6, 0.24, 0.05), "restaurant": (28, 0.6, 0.22, 0.10), "fuel": (38, 0.35, 0.10, 0.0), "transport": (14, 0.6, 0.10, 0.5),
    "shopping": (55, 0.9, 0.12, 0.6), "electronics": (180, 0.9, 0.03, 0.6), "subscriptions": (14, 0.45, 0.07, 1.0), "games": (6, 0.8, 0.03, 1.0),
    "travel": (260, 0.8, 0.02, 0.8), "health": (35, 0.7, 0.07, 0.1),
}  # fmt: skip
KIND = list(KINDS)
TACTICS = ["card testing", "stolen card", "account takeover", "cloned card", "leaked details", "slow drip"]


class Payment(NamedTuple):
    id: int
    t: float  # seconds since day 0
    card: int
    shop: int
    kind: str
    amount: float
    online: bool
    lat: float
    lon: float
    device: int  # 0 when the card itself was used


class Truth(NamedTuple):
    """What only comes out later. Never passed to the live engine as part of a payment."""

    fraud: bool
    tactic: str  # "" when honest
    life: str  # "holiday", "new phone", "splurge", "gaming" or ""
    known_at: float  # when the bank learns it was fraud (infinity when honest)


@dataclass
class World:
    payments: list[Payment]
    truth: list[Truth]
    days: int
    new_tactic_day: int
    shops: list[tuple[str, int, bool]] = field(default_factory=list)  # kind, city, online


def make(customers: int = 2500, days: int = 180, new_tactic_day: int = 130, seed: int = 3) -> World:
    rng = np.random.default_rng(seed)
    n_shops = 1400
    kinds = rng.choice(len(KIND), n_shops, p=np.array([0.2, 0.24, 0.07, 0.07, 0.18, 0.05, 0.05, 0.03, 0.04, 0.07]))
    shops = [(KIND[k], int(rng.integers(len(NAMES))), bool(rng.random() < KINDS[KIND[k]][3])) for k in kinds]
    crooked = []  # shops set up by the "slow drip" gang; they look like ordinary subscriptions, and are dropped after 12 days
    for _ in range(14):
        crooked.append(len(shops))
        shops.append(("subscriptions", int(rng.integers(len(NAMES))), True))
    spot = {i: (PLACES[c][0] + rng.normal(0, 0.12), PLACES[c][1] + rng.normal(0, 0.12)) for i, (_, c, _) in enumerate(shops)}
    local: dict[tuple[str, int], list[int]] = {}
    web: dict[str, list[int]] = {}
    for i, (k, c, on) in enumerate(shops[:n_shops]):
        (web.setdefault(k, []) if on else local.setdefault((k, c), [])).append(i)
    everyday, share = KIND, np.array([KINDS[k][2] for k in KIND])
    share = share / share.sum()
    hours = np.array([1, 0.6, 0.4, 0.3, 0.3, 0.6, 1.5, 3, 5, 5.5, 5.5, 6.5, 8, 7, 6, 6, 6.5, 8, 8.5, 8, 6, 4.5, 3, 1.8])
    hours = hours / hours.sum()

    raw: list[tuple[float, int, int, float, int, str, str]] = []  # time, card, shop, amount, device, tactic, life
    next_device = 1
    leaky = rng.choice(web["shopping"] + web["electronics"] + web["games"], 9, replace=False)  # online shops, so more people pass through
    leaks = {int(s): float(rng.uniform(15, max(days - 50, 16))) for s in leaky}
    exposed: list[tuple[int, float]] = []

    def strange_device() -> int:
        nonlocal next_device
        next_device += 1
        return next_device

    def cost(kind: str, taste: float) -> float:
        typical, spread, *_ = KINDS[kind]
        return max(0.5, float(np.exp(np.log(typical * taste) + rng.normal(0, spread))))

    def pick(kind: str, city: int, fav: dict[tuple[str, int], list[int]]) -> int:
        """Mostly the usual places, sometimes somewhere new."""
        if (kind, city) not in fav:
            options = local.get((kind, city), []) + web.get(kind, [])
            fav[kind, city] = [int(x) for x in rng.choice(options, min(4, len(options)), replace=False)] if options else [int(rng.integers(n_shops))]
        if rng.random() < 0.72:
            return int(rng.choice(fav[kind, city]))
        options = local.get((kind, city), []) + web.get(kind, [])
        return int(rng.choice(options)) if options else fav[kind, city][0]

    homes = rng.integers(len(NAMES), size=customers)
    for card in range(customers):
        home, taste, rate = int(homes[card]), float(np.exp(rng.normal(0, 0.45))), float(np.clip(np.exp(rng.normal(0.1, 0.6)), 0.15, 5))
        device = strange_device()
        fav: dict[tuple[str, int], list[int]] = {}
        phone_day = rng.uniform(0, days) if rng.random() < 0.45 else np.inf
        gamer = rng.random() < 0.15
        trips = [(s, s + rng.uniform(3, 10), int(rng.integers(len(NAMES)))) for s in rng.uniform(0, days, rng.poisson(days / 90))]
        night_owl = rng.random() < 0.1
        for day in range(days):
            for _ in range(rng.poisson(rate * (1.25 if day % 7 in (4, 5) else 0.92))):
                h = int(rng.choice(24, p=hours))
                t = day * DAY + ((h + 14) % 24 if night_owl and rng.random() < 0.6 else h) * HOUR + rng.uniform(0, HOUR)
                away = next((c for a, b, c in trips if a * DAY <= t <= b * DAY and c != home), None)
                kind = everyday[int(rng.choice(len(everyday), p=share))]
                shop = pick(kind, home if away is None else away, fav)
                life = "holiday" if away is not None and not shops[shop][2] else ""
                amount = cost(kind, taste)
                if rng.random() < 0.012:
                    amount, life = amount * rng.uniform(4, 12), "splurge"
                dev = 0
                if shops[shop][2]:
                    if t / DAY > phone_day:
                        phone_day, device, life = np.inf, strange_device(), "new phone"
                    dev = device
                raw.append((t, card, shop, amount, dev, "", life))
                if shop in leaks and leaks[shop] * DAY <= t <= (leaks[shop] + 14) * DAY:
                    exposed.append((card, t))
            if gamer and rng.random() < 0.05 and web.get("games"):
                t, game = day * DAY + rng.uniform(15, 23) * HOUR, int(rng.choice(web["games"]))
                for _ in range(rng.integers(3, 10)):
                    raw.append((t, card, game, round(float(rng.uniform(0.99, 6)), 2), device, "", "gaming"))
                    t += rng.exponential(400)
        # ---- fraud against this customer -----------------------------------------------------
        for tactic, per_year in (("card testing", 0.10), ("stolen card", 0.09), ("account takeover", 0.10), ("cloned card", 0.08)):
            if rng.random() > per_year * days / 365 * 1.3:
                continue
            t = rng.uniform(3, days - 1) * DAY
            if tactic == "card testing":
                dev = strange_device()
                for _ in range(rng.integers(3, 9)):
                    raw.append((t, card, int(rng.choice(web[str(rng.choice(["shopping", "games", "subscriptions"]))])), float(rng.uniform(0.5, 4)), dev, tactic, ""))
                    t += rng.exponential(90)
                for _ in range(rng.integers(1, 4)):
                    t += rng.uniform(0.2, 5) * HOUR
                    raw.append((t, card, int(rng.choice(web[str(rng.choice(["electronics", "shopping"]))])), float(rng.uniform(120, 800)), dev, tactic, ""))
            elif tactic == "stolen card":
                t = (t // DAY) * DAY + rng.uniform(9, 20) * HOUR
                for _ in range(rng.integers(3, 8)):
                    kind = str(rng.choice(["electronics", "groceries", "shopping", "fuel"]))
                    options = local.get((kind, home)) or local.get(("groceries", home)) or [0]
                    raw.append((t, card, int(rng.choice(options)), cost(kind, taste) * rng.uniform(1.2, 3.5), 0, tactic, ""))
                    t += rng.exponential(0.6 * HOUR)
            elif tactic == "account takeover":
                if rng.random() < 0.6:
                    t = (t // DAY) * DAY + rng.uniform(0, 6) * HOUR
                dev = strange_device()
                for _ in range(rng.integers(1, 4)):
                    raw.append((t, card, int(rng.choice(web[str(rng.choice(["electronics", "travel", "shopping"]))])), float(rng.uniform(150, 1400)), dev, tactic, ""))
                    t += rng.exponential(1.5 * HOUR)
            else:
                far = int(rng.choice([c for c in range(len(NAMES)) if c != home]))
                for _ in range(rng.integers(2, 6)):
                    kind = str(rng.choice(["fuel", "groceries", "shopping", "electronics"]))
                    raw.append((t, card, int(rng.choice(local.get((kind, far)) or local.get(("restaurant", far)) or [0])), cost(kind, 1.0), 0, tactic, ""))
                    t += rng.exponential(5 * HOUR)
    for card, seen in exposed:  # details leaked from a shop are used weeks later
        if rng.random() < 0.5:
            t = seen + rng.uniform(5, 32) * DAY
            if t < days * DAY:
                raw.append((t, card, int(rng.choice(web[str(rng.choice(["shopping", "electronics", "subscriptions"]))])), float(rng.uniform(35, 320)), strange_device(), "leaked details", ""))
    gang = rng.choice(customers, customers // 14, replace=False)
    for card in map(int, gang):  # small, regular, and from what looks like the customer's own phone
        t = rng.uniform(new_tactic_day, days) * DAY
        while t < days * DAY:
            stage = (t / DAY - new_tactic_day) / 4  # a new shop opens every four days, and each is used for about twelve
            open_now = crooked[max(0, int(stage) - 2) : int(stage) + 1] or crooked[-3:]
            raw.append((t, card, int(rng.choice(open_now)), float(rng.uniform(8, 30)), -1, "slow drip", ""))
            t += rng.uniform(2, 6) * DAY

    raw.sort(key=lambda r: r[0])
    own: dict[int, int] = {}
    payments, truth = [], []
    for i, (t, card, shop, amount, dev, tactic, life) in enumerate(raw):
        if t >= days * DAY:
            break
        kind, _, online = shops[shop]
        if dev == -1:  # the gang copies the customer's own device
            dev = own.get(card, 0) or strange_device()
        elif dev and not tactic:
            own[card] = dev
        lat, lon = spot[shop]
        payments.append(Payment(i, float(t), int(card), int(shop), kind, round(float(amount), 2), online, float(lat), float(lon), int(dev) if online else 0))
        known_at = float(t + np.clip(np.exp(rng.normal(np.log(9), 0.7)), 1, 60) * DAY) if tactic else float("inf")
        truth.append(Truth(bool(tactic), tactic, life, known_at))
    return World(payments, truth, days, new_tactic_day, shops)
