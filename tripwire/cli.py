from __future__ import annotations

from pathlib import Path

import click

HERE = Path(__file__).resolve().parent.parent


@click.group()
def main() -> None:
    """Scores card payments as they arrive, and says why."""


@main.command()
@click.option("--world", default=7, help="Which made-up world to watch.")
@click.option("--show", default=20, help="How many decisions to print.")
def watch(world: int, show: int) -> None:
    """Teaches a model on 130 days, then runs the next ten live and prints what it stops."""
    from . import live
    from .evaluate import History
    from .tables import build
    from .world import make

    click.echo("Making a world of payments and learning from its first 130 days. About a minute.")
    w = make(seed=world, days=140)
    h = History(w, build(w))
    log = live.run(h, 130, h.train(130))
    action = dict(zip(log.id, log.action, strict=True))
    for i in list(log.reasons)[:: max(1, len(log.reasons) // show)][:show]:
        p, t = w.payments[i], w.truth[i]
        truth = f"really was fraud ({t.tactic})" if t.fraud else f"honest{f' ({t.life})' if t.life else ''}"
        click.echo(f"\n{action[i].upper():6} ${p.amount:,.2f} {p.kind}, {truth}")
        for r in log.reasons[i]:
            click.echo(f"       {r}")
    s = live.score(h, log)
    click.echo(
        f"\n{s['payments']:,} payments. Lost to fraud ${s['money_lost']:,.0f}, against ${live.nothing(h, 130)['money_lost']:,.0f} with no checks. Half were decided in under {s['micros']['50']:.0f} millionths of a second."
    )


@main.command()
@click.option("--worlds", default="1,2,3,4,5")
@click.option("--out", default=str(HERE / "results"), type=click.Path(path_type=Path))
def test(worlds: str, out: Path) -> None:
    """The full test. About ten minutes a world. Finished worlds are kept."""
    from . import report

    for seed in map(int, worlds.split(",")):
        if not (out / f"world-{seed}.json").exists():
            click.echo(f"World {seed}...")
            report.save(report.one(seed), out)
    text = report.table(report.load(out))
    (out / "RESULTS.md").write_text(text + "\n")
    click.echo(text)


@main.command()
@click.option("--out", default=str(HERE / "results"), type=click.Path(path_type=Path))
def real(out: Path) -> None:
    """Checks the learner on real payments. Downloads about 150 MB the first time."""
    import json

    from .real import check, fetch

    click.echo("Downloading 284,807 real payments from OpenML...")
    r = check(*fetch())
    out.mkdir(exist_ok=True)
    (out / "real.json").write_text(json.dumps(r, indent=1))
    click.echo(f"\n{r['payments']:,} later payments, {r['fraud']} of them fraud. Checking 1 honest payment in 1,000:")
    for name in ("Tripwire's learner", "logistic regression"):
        click.echo(f"  {name}: caught {r[name]['caught']} of {r['fraud']}, ranking score {r[name]['ranking']:.3f}")
