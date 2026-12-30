# Tripwire

Checks every card payment as it arrives, stops the bad ones, and says why in plain words.

**[Try to rob a customer](https://enoch-nemili.github.io/tripwire/).** The same engine runs in your browser, rewritten in JavaScript.

```
BLOCK  $1,200.00 electronics, online
       It came from a device this customer has never used.
       It's 36 times what this customer usually spends.
       They've never paid this shop before.
```

## Why it's hard

Catching fraud in a spreadsheet of old payments is easy. Doing it live isn't:

- **Honest people look suspicious.** They go on holiday, buy a new phone and treat themselves.
- **You find out late.** Customers report fraud days or weeks afterwards, so the newest data is always partly wrong.
- **Thieves change.** A new trick looks like nothing the model has seen.

So I built a made-up city with all three in it, about 625,000 payments from 2,500 people over 180 days. On day 130 a gang starts a trick nothing has seen before.

## Results

Five cities the settings were never tuned on, 50 days each. The brackets show the lowest and highest city. Stopping a thief cancels the card, so the rest of that spree never happens.

| | Lost to fraud | Total cost, with mistakes and texts | Honest payments checked, per 1,000 |
|---|---|---|---|
| No checks | $167,101 (155,791 to 175,193) | $181,165 | 0 |
| Hand-written rules | $19,907 (16,367 to 23,167) | $40,793 | 57 |
| Tripwire, never retrained | $11,337 (9,520 to 13,454) | $18,516 | 11 |
| **Tripwire** | **$6,463** (4,845 to 7,756) | **$13,588** | 19 |

With every method allowed to bother the same number of honest customers (10 in 1,000):

| | Fraud dollars caught | The gang's new trick |
|---|---|---|
| Hand-written rules | 34% | 0% |
| Logistic regression, retrained weekly | 63% | 41% |
| Tripwire, never retrained | 88% | 0.1% |
| **Tripwire, retrained weekly** | **96%** | **79%** |

**Everything misses the new trick for three weeks,** because no customer has noticed yet. Tripwire catches 87% of it in week four and nearly all after that.

Half of the decisions take under 0.1 milliseconds, and 99 in 100 take under 1.5. That's the decision only, on one cloud processor, without a network or a database.

## On real payments, it's a tie

I also tried the same learner on [284,807 real card payments](https://www.openml.org/d/1597) from Europe in 2013, learning from the earlier ones and testing on the last 56,962. Checking 1 honest payment in 1,000:

| | Fraud caught, of 75 | Ranking score (1 is perfect) |
|---|---|---|
| Tripwire's learner | 60 | 0.797 |
| Logistic regression | 62 | 0.776 |

With only 75 frauds, that gap is too small to call a winner. The bank hid what each column means and which customer paid, so Tripwire's memory, reasons and weekly retraining couldn't be used. In my made-up cities those are what put it ahead, so its lead there isn't proven on real payments.

## How it works

1. **Remember.** [`memory.py`](tripwire/memory.py) keeps a small summary of each customer and shop. Training and live use share this code, so they can't drift apart.
2. **Compare.** It turns the payment into 36 numbers, such as "miles from home".
3. **Weigh.** [`judge.py`](tripwire/judge.py) uses gradient-boosted trees (LightGBM) to get a chance of fraud.
4. **Choose.** It picks whichever costs least on average: approve, ask "is this you?", or block.
5. **Explain.** It finds which numbers mattered most and puts them in a sentence.

[`engine.py`](tripwire/engine.py) handles the untidy parts: the same payment sent twice, payments that arrive late, and being switched off halfway.

**Learning from late reports.** If only half of last week's fraud has been reported so far, each report counts twice. That's worked out from how long older reports took.

## Run it

```bash
bash run.sh          # watch ten live days (about 3 minutes)
bash run.sh real     # check the learner on 284,807 real payments
bash run.sh test     # the full test (an hour or more)
```

`real` downloads about 150 MB the first time.

## Limits

- **The cities are made up, and I wrote both sides:** the thieves and the detector. On real payments its learner only tied with a simpler method.
- **It bothers people with new phones.** The first payment from a new phone is checked about 1 time in 3. On holiday it's 1 in 7, and in ordinary life 1 in 75.
- **A thief holding the customer's own phone does better.** On the website, a $1,200 order from Maya's phone goes straight through.
- **It's too modest.** When it says 10%, the truth is nearer 30%. The order is right but the numbers are low.
- **One idea didn't help.** Trusting a place or device after a customer says "that's me" made no real difference to the cost.
- **The costs are guesses:** $15 of paperwork for each missed fraud, 50 cents for a text, $20 for refusing an honest customer. They're in [`judge.py`](tripwire/judge.py).

## Checks

The tests check that live and training numbers match, nothing peeks at the future, repeats count once, and a restart loses nothing. [`parity.mjs`](tests/parity.mjs) checks that the website's JavaScript gives the same answers as the Python.

MIT licence.
