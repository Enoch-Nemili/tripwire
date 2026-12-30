"""The full test: several made-up worlds nobody tuned on, every version, one table."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from . import live
from .evaluate import History, honest_chances, over_time, rules, score, simple_statistics, top, weekly
from .judge import choose
from .tables import build
from .world import make

START, END, BOTHER = 130, 180, 10.0
WORLDS = (1, 2, 3, 4, 5)  # settings were chosen on worlds 101 and 102, never on these

VERSIONS: dict[str, dict[str, bool]] = {
    "Tripwire": {},
    "without the shop alarm": {"safety_net": False},
    "without remembering yes": {"trust": False},
    "never retrained": {"retrain": False},
}


def one(seed: int, days: int = END, customers: int = 2500) -> dict[str, Any]:
    w = make(customers=customers, days=days, new_tactic_day=START, seed=seed)
    h = History(w, build(w))
    rows = h.between(START, days)
    y, tactic, day = h.fraud[rows], h.tactic[rows], h.day[rows]
    fixed, fresh = over_time(h, START)
    chances = {"Tripwire": fresh, "never retrained": fixed, "logistic regression": weekly(h, START, simple_statistics), "rules": weekly(h, START, rules)}
    same = {}
    for name, c in chances.items():
        act = top(c[rows], y, BOTHER)
        s = score(h, rows, c[rows], act)
        s["drip_by_week"] = [
            float(act[(tactic == "slow drip") & (day >= a) & (day < a + 7)].mean()) if ((tactic == "slow drip") & (day >= a) & (day < a + 7)).any() else 0.0 for a in range(START, days, 7)
        ]
        same[name] = s
    own = score(h, rows, fresh[rows], choose(fresh[rows], h.amount[rows]))
    judge, out = h.train(START), {}
    for name, how in VERSIONS.items():
        out[name] = live.score(h, live.run(h, START, judge, **how))
    out["rules"] = live.score(h, live.run(h, START, rules(h, START), retrain=False, safety_net=False))
    return {
        "seed": seed, "payments": len(w.payments), "tested": int(rows.sum()), "fraud_rate": float(h.fraud.mean()), "same_bother": same, "own_choice": own,
        "honest_chances": honest_chances(fresh[rows], y), "live": out, "nothing": live.nothing(h, START),
    }  # fmt: skip


def span(values: list[float]) -> str:
    big = max(abs(v) for v in values) >= 1000
    f = (lambda v: f"{v:,.0f}") if big else (lambda v: f"{v:.3g}")
    return f"{f(float(np.mean(values)))} ({f(min(values))} to {f(max(values))})"


def table(runs: list[dict[str, Any]]) -> str:
    lines = [f"{len(runs)} worlds. Each number is the average, with the lowest and highest world in brackets.", "", f"Same bother ({BOTHER:.0f} honest payments in 1,000 checked):", ""]
    lines += ["| | Fraud payments caught, % | Fraud dollars caught, % | New tactic caught, % |", "|---|---|---|---|"]
    for name in runs[0]["same_bother"]:
        r = [x["same_bother"][name] for x in runs]
        drip = [100 * x["by_tactic"]["slow drip"][0] / max(1, x["by_tactic"]["slow drip"][1]) for x in r]
        lines.append(f"| {name} | {span([100 * x['caught'] for x in r])} | {span([100 * x['dollars_caught'] for x in r])} | {span(drip)} |")
    lines += [
        "",
        "Live, where stopping a thief ends the spree:",
        "",
        "| | Lost to fraud, $ | Total cost, $ | Honest payments checked, per 1,000 | Honest payments refused, per 1,000 |",
        "|---|---|---|---|---|",
    ]
    lines.append(f"| no checks at all | {span([x['nothing']['money_lost'] for x in runs])} | {span([x['nothing']['cost'] for x in runs])} | 0 | 0 |")
    for name in runs[0]["live"]:
        r = [x["live"][name] for x in runs]
        lines.append("| " + " | ".join([name, *(span([x[k] for x in r]) for k in ("money_lost", "cost", "asked_per_1000", "blocked_per_1000"))]) + " |")
    ours = [x["live"]["Tripwire"] for x in runs]
    lines += ["", "Honest payments checked per 1,000, by what was going on:", ""] + [f"- {k}: {span([x['asked_by_life'][k] for x in ours])}" for k in ours[0]["asked_by_life"]]
    lines += ["", "Time to decide, millionths of a second:", ""] + [f"- {q}% are faster than {span([x['micros'][q] for x in ours])}" for q in ours[0]["micros"]]
    said = [np.array([c[:2] for c in x["honest_chances"]]) for x in runs if len(x["honest_chances"]) == 6]
    if said:
        lines += ["", "When it says a chance, how often it really is fraud:", ""] + [f"- says {100 * a:.1f}%, really {100 * b:.1f}%" for a, b in np.mean(said, axis=0)]
    return "\n".join(lines)


def save(run: dict[str, Any], folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"world-{run['seed']}.json").write_text(json.dumps(run, indent=1))


def load(folder: Path) -> list[dict[str, Any]]:
    return [json.loads(p.read_text()) for p in sorted(folder.glob("world-*.json"))]
