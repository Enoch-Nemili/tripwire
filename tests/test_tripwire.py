import copy
import heapq

import numpy as np
import pytest

from tripwire import live
from tripwire.engine import Engine
from tripwire.evaluate import History, rules, simple_statistics, top
from tripwire.judge import Costs, Judge, choose, straighten
from tripwire.memory import FIELDS, Memory
from tripwire.real import check
from tripwire.tables import build
from tripwire.world import DAY, Payment, make


@pytest.fixture(scope="module")
def h() -> History:
    w = make(customers=500, days=90, new_tactic_day=70, seed=11)
    return History(w, build(w))


@pytest.fixture(scope="module")
def judge(h: History) -> Judge:
    return h.train(60)


def pay(i: int, t: float, amount: float = 20.0, shop: int = 1, **more) -> Payment:
    d = {"id": i, "t": t, "card": 1, "shop": shop, "kind": "groceries", "amount": amount, "online": False, "lat": 38.9, "lon": -77.0, "device": 0} | more
    return Payment(**d)


def test_live_works_out_the_same_numbers_as_training(h, judge):
    """The classic silent bug: the model learns from one set of numbers and is used on another."""
    memory, late = live.warm(h, 60)
    engine = Engine(judge, memory)
    i = int(np.flatnonzero(h.day >= 60)[0])
    while late and late[0][0] <= h.w.payments[i].t:
        engine.report(h.w.payments[heapq.heappop(late)[1]])
    assert np.allclose(engine.decide(h.w.payments[i]).numbers, h.x[i], rtol=1e-5)


def test_the_future_never_leaks_into_the_past():
    w = make(customers=60, days=40, new_tactic_day=30, seed=4)
    whole = build(w)
    cut = len(w.payments) // 2
    half = copy.copy(w)
    half.payments, half.truth = w.payments[:cut], w.truth[:cut]
    assert np.array_equal(build(half), whole[:cut])


def test_labels_wait_for_the_report(h):
    assert h.labels(60).sum() < (h.fraud & (h.day < 60)).sum()
    assert not (h.labels(60) & (h.known > 60)).any()


def test_describing_a_payment_changes_nothing(h):
    memory, _ = live.warm(h, 20)
    before = copy.deepcopy(memory)
    p = h.w.payments[5000]
    assert memory.describe(p) == memory.describe(p)
    assert memory.cards == before.cards and memory.shops == before.shops


def test_the_same_payment_twice_counts_once(judge):
    e = Engine(judge, safety_net=False)
    first = e.handle(pay(1, 100))
    n = e.memory.cards[1].n if 1 in e.memory.cards else 0
    assert e.handle(pay(1, 100)) is first
    assert (e.memory.cards[1].n if 1 in e.memory.cards else 0) == n


def test_a_late_payment_doesnt_scramble_the_memory():
    ps = [pay(i, i * 3600.0, 10 + i) for i in range(20)]
    a, b = Memory(), Memory()
    for p in ps:
        a.learn(p)
    for p in ps[:10] + ps[11:] + ps[10:11]:
        b.learn(p)
    now = a.describe(pay(99, 20 * 3600.0)), b.describe(pay(99, 20 * 3600.0))
    same = [f for f, x, y in zip(FIELDS, *now, strict=True) if abs(x - y) > 1e-9]
    assert not set(same) & {"paid_1h", "paid_24h", "spent_24h", "minutes_since_last", "miles_from_last", "speed"}


def test_switching_off_halfway_loses_nothing(h, judge, tmp_path):
    ps = [h.w.payments[i] for i in np.flatnonzero(h.day >= 60)[:600]]
    memory, _ = live.warm(h, 60)
    one, two = Engine(judge, copy.deepcopy(memory)), Engine(judge, memory)
    a = [one.handle(p).action for p in ps]
    b = [two.handle(p).action for p in ps[:300]]
    two.save(tmp_path / "state")
    three = Engine(judge)
    three.load(tmp_path / "state")
    b += [three.handle(p).action for p in ps[300:]]
    assert a == b


def test_saying_yes_makes_the_next_one_look_normal():
    m = Memory()
    for i in range(30):
        m.learn(pay(i, i * DAY))
    trip = {"lat": 25.8, "lon": -80.2}
    p, far = pay(50, 31 * DAY, **trip), FIELDS.index("miles_from_home")
    assert m.describe(p)[far] > 800
    m.learn(p)
    m.confirm(p)
    assert m.describe(pay(51, 32 * DAY, **trip))[far] < 5
    assert m.describe(pay(52, 60 * DAY, **trip))[far] > 800  # trust runs out


def test_a_yes_for_a_payment_nobody_asked_about_is_ignored(judge):
    e = Engine(judge)
    e.answer(12345, True)
    assert not e.memory.cards


def test_the_shop_alarm(judge):
    e = Engine(judge)
    for i in range(20):
        e.memory.learn(pay(i, i * 60.0, card=i + 10, shop=7))
        if i < 3:
            e.memory.report(pay(i, i * 60.0, card=i + 10, shop=7))
    d = e.decide(pay(100, 2000.0, 9.0, shop=7))
    assert d.action != "approve"
    assert "3 customers" in " ".join(d.reasons)


def test_it_picks_the_cheapest_thing_to_do():
    act = choose(np.array([0.0001, 0.05, 0.99, 0.02]), np.array([20.0, 200.0, 900.0, 5.0]))
    assert list(act) == [0, 1, 2, 0]
    never_ask = choose(np.array([0.05]), np.array([200.0]), Costs(ask=1000))
    assert never_ask[0] != 1


def test_straightening_makes_chances_mean_what_they_say():
    rng = np.random.default_rng(0)
    s = rng.normal(-3, 2, 200_000)
    y = rng.random(len(s)) < 1 / (1 + np.exp(-s))
    slope, shift = straighten(40 * s + 900, y)
    assert abs(slope * 40 - 1) < 0.05 and abs(slope * 900 + shift) < 0.05


def test_reasons_use_the_real_numbers(h, judge):
    risky = np.argsort(-judge.chance(h.x[h.day >= 60]))[:200]
    rows = np.flatnonzero(h.day >= 60)[risky]
    said = 0
    for i in rows:
        v = dict(zip(FIELDS, h.x[i], strict=True))
        for r in judge.why(h.x[i]):
            said += 1
            if "never used" in r:
                assert v["new_device"] == 1
            if "times what" in r:
                assert f"{v['times_usual']:.0f} times" in r
            if "reported fraud at this shop" in r:
                assert r.startswith(f"{v['shop_reports']:.0f} ")
    assert said > 200


def test_saving_and_loading(judge, h, tmp_path):
    judge.save(tmp_path)
    assert np.allclose(Judge.load(tmp_path).chance(h.x[:500]), judge.chance(h.x[:500]))


def test_stopping_a_thief_ends_the_spree(h, judge):
    log = live.run(h, 60, judge, retrain=False)
    s, nothing = live.score(h, log), live.nothing(h, 60)
    assert log.never_happened > 0
    assert s["money_lost"] < nothing["money_lost"]
    assert s["fraud_tried"] + s["never_happened"] == int((h.fraud & (h.day >= 60)).sum())


def test_rivals_and_equal_bother(h):
    rows = h.between(60, 90)
    for make_one in (rules, simple_statistics):
        c = make_one(h, 60).chance(h.x[rows])
        assert np.isfinite(c).all() and c.min() >= 0 and c.max() <= 1
        act = top(c, h.fraud[rows], 5)
        assert 1000 * act[~h.fraud[rows]].mean() <= 5.01


def test_the_real_data_check_works_on_stand_in_numbers():
    rng = np.random.default_rng(1)
    y = rng.random(20_000) < 0.01
    x = rng.normal(size=(20_000, 5)).astype(np.float32)
    x[y] += 3
    r = check(x, y)
    assert r["Tripwire's learner"]["caught"] > 0.5 * r["fraud"]


def test_same_seed_same_world():
    a, b = make(customers=30, days=20, new_tactic_day=15, seed=9), make(customers=30, days=20, new_tactic_day=15, seed=9)
    assert a.payments == b.payments
