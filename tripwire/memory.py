"""What the system remembers, and the numbers it works out for each payment.

The same code runs in training and live. That sounds obvious, but doing it twice (once in a notebook, once
in production) is a classic way for a fraud model to be great on paper and wrong in real life.

A payment is described using only what came before it. ``describe`` never changes the memory; ``learn`` does.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field

from .world import DAY, HOUR, Payment

WEEK = 7 * DAY
FIELDS = [
    "amount", "log_amount", "times_usual", "above_usual", "times_usual_here", "hour", "night", "unusual_hour", "online",
    "minutes_since_last", "paid_10m", "paid_1h", "paid_24h", "paid_7d", "spent_1h", "spent_24h", "spent_24h_ratio", "shops_1h", "tiny_1h",
    "miles_from_home", "miles_from_last", "speed", "days_in_area", "new_device", "device_days", "device_cards",
    "new_shop", "new_kind", "history", "shop_days", "shop_paid_24h", "shop_growth", "shop_newcomers", "shop_fraud", "shop_reports", "card_reports",
]  # fmt: skip


def miles(a: float, b: float, c: float, d: float) -> float:
    """Straight-line distance. Good enough at the scale of a country."""
    x = math.radians(d - b) * math.cos(math.radians((a + c) / 2))
    return 3959 * math.hypot(math.radians(c - a), x)


def put(line: deque, item: tuple) -> None:
    """Adds to a line that is in time order, even if this one arrived late."""
    late = []
    while line and line[-1][0] > item[0]:
        late.append(line.pop())
    line.append(item)
    line.extend(reversed(late))


@dataclass
class Card:
    n: int = 0
    mean: float = 0.0  # of log amounts, which behave better than dollars
    var: float = 0.0
    recent: deque[tuple[float, float, int, bool]] = field(default_factory=deque)  # time, amount, shop, small
    last_t: float = -1.0
    home: tuple[float, float] | None = None
    seen_at_home: float = 0.0
    last_place: tuple[float, float, float] | None = None
    area_since: float = 0.0
    kinds: dict[str, tuple[int, float]] = field(default_factory=dict)
    shops: set[int] = field(default_factory=set)
    devices: dict[int, float] = field(default_factory=dict)
    hours: list[int] = field(default_factory=lambda: [0] * 24)
    trusted: tuple[float, float, float] | None = None  # a place the customer said was fine, and until when
    reports: int = 0


@dataclass
class Shop:
    first: float
    n: int = 0
    recent: deque[tuple[float, bool]] = field(default_factory=deque)  # time, was the customer new here
    newcomers: int = 0
    reports: int = 0


class Memory:
    def __init__(self) -> None:
        self.cards: dict[int, Card] = {}
        self.shops: dict[int, Shop] = {}
        self.devices: dict[int, set[int]] = {}

    def describe(self, p: Payment) -> list[float]:
        c, s = self.cards.get(p.card) or Card(), self.shops.get(p.shop) or Shop(p.t)
        log = math.log(p.amount + 1)
        usual = c.mean if c.n else 3.4
        spread = math.sqrt(c.var) if c.n > 3 else 0.8
        kind_n, kind_mean = c.kinds.get(p.kind, (0, usual))
        n10 = n1 = n24 = n7 = tiny = 0
        s1 = s24 = 0.0
        shops1: set[int] = set()
        for t, a, shop, small in reversed(c.recent):
            age = p.t - t
            if age > WEEK:
                break
            if age < 0:  # this payment arrived late, so what came after it doesn't count
                continue
            n7 += 1
            if age <= DAY:
                n24, s24 = n24 + 1, s24 + a
                if age <= HOUR:
                    n1, s1, tiny = n1 + 1, s1 + a, tiny + small
                    shops1.add(shop)
                    n10 += age <= 600
        hour = int(p.t % DAY // HOUR)
        near = c.hours[hour - 1] + c.hours[hour] + c.hours[(hour + 1) % 24]
        from_home = from_last = speed = stay = 0.0
        if not p.online:
            if c.home:
                from_home = miles(*c.home, p.lat, p.lon)
                if c.trusted and p.t < c.trusted[2]:
                    from_home = min(from_home, miles(c.trusted[0], c.trusted[1], p.lat, p.lon))
            if c.last_place:
                from_last = miles(c.last_place[0], c.last_place[1], p.lat, p.lon)
                speed = from_last / max(abs(p.t - c.last_place[2]) / HOUR, 0.1)
                stay = (p.t - c.area_since) / DAY if from_last < 60 else 0.0
        week = 0
        while_new = 0
        day = 0
        for t, new in reversed(s.recent):
            if p.t - t > WEEK:
                break
            if t > p.t:
                continue
            week, while_new, day = week + 1, while_new + new, day + (p.t - t <= DAY)
        age_shop = (p.t - s.first) / DAY
        return [
            p.amount, log, math.exp(min(log - usual, 6)), (log - usual) / max(spread, 0.3), math.exp(min(log - kind_mean, 6)),
            hour, hour < 6, 1 - near / c.n if c.n > 10 else 0.5, p.online,
            max(p.t - c.last_t, 0) / 60 if c.last_t >= 0 else 1e5, n10, n1, n24, n7, s1, s24, (s24 + p.amount) / math.exp(usual), len(shops1), tiny,
            from_home, from_last, min(speed, 5000), stay,
            p.online and p.device not in c.devices, (p.t - c.devices[p.device]) / DAY if p.device in c.devices else 0.0, len(self.devices.get(p.device, ())) if p.device else 0,
            p.shop not in c.shops, p.kind not in c.kinds, c.n, age_shop, day, week / max(s.n / max(age_shop / 7, 1), 1), while_new / max(week, 1),
            s.reports / (s.n + 20), s.reports, c.reports,
        ]  # fmt: skip

    def learn(self, p: Payment) -> None:
        c = self.cards.setdefault(p.card, Card())
        s = self.shops.setdefault(p.shop, Shop(p.t))
        log = math.log(p.amount + 1)
        new_here = p.shop not in c.shops
        c.n += 1
        w = max(1 / c.n, 0.02)  # slowly forgets, because people change
        gap = log - c.mean
        c.mean += w * gap
        c.var = (1 - w) * (c.var + w * gap * gap)
        k, m = c.kinds.get(p.kind, (0, 0.0))
        c.kinds[p.kind] = (k + 1, m + (log - m) / (k + 1))
        put(c.recent, (p.t, p.amount, p.shop, p.amount < 5))
        while c.recent and c.recent[-1][0] - c.recent[0][0] > WEEK:
            c.recent.popleft()
        c.last_t = max(c.last_t, p.t)
        c.hours[int(p.t % DAY // HOUR)] += 1
        c.shops.add(p.shop)
        if p.device:
            c.devices.setdefault(p.device, p.t)
            self.devices.setdefault(p.device, set()).add(p.card)
        if not p.online:
            late = c.last_place is not None and p.t < c.last_place[2]
            if late:
                pass
            elif not c.last_place or miles(c.last_place[0], c.last_place[1], p.lat, p.lon) >= 60:
                c.area_since = p.t
            if not late:
                c.last_place = (p.lat, p.lon, p.t)
            if c.home is None:
                c.home, c.seen_at_home = (p.lat, p.lon), 1
            elif miles(*c.home, p.lat, p.lon) < 60:
                c.seen_at_home = min(c.seen_at_home + 1, 60)
                c.home = (c.home[0] + (p.lat - c.home[0]) / c.seen_at_home, c.home[1] + (p.lon - c.home[1]) / c.seen_at_home)
            else:
                c.seen_at_home -= 0.5  # enough time away and home moves
                if c.seen_at_home <= 0:
                    c.home, c.seen_at_home = (p.lat, p.lon), 1
        s.n += 1
        put(s.recent, (p.t, new_here))
        while s.recent and s.recent[-1][0] - s.recent[0][0] > WEEK:
            s.recent.popleft()

    def report(self, p: Payment) -> None:
        """A customer has confirmed fraud, often weeks later."""
        if p.shop in self.shops:
            self.shops[p.shop].reports += 1
        if p.card in self.cards:
            self.cards[p.card].reports += 1

    def confirm(self, p: Payment) -> None:
        """The customer was asked and said "yes, that's me". Don't keep asking for the rest of the trip."""
        c = self.cards.setdefault(p.card, Card())
        if p.device:
            c.devices[p.device] = min(c.devices.get(p.device, p.t), p.t - 30 * DAY)
        if not p.online:
            c.trusted = (p.lat, p.lon, p.t + 10 * DAY)
