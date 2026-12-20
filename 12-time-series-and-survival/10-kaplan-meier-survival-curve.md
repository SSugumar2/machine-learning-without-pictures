# Kaplan-Meier survival curve

- **Category**: Time series and survival
- **Graphs used**: one. x is months, y the share still subscribed. Given step by step.
- **Prerequisites**: [Probability by counting people](../00-foundations/16-probability-by-counting.md)
- **Code file**: [10-kaplan-meier-survival-curve.py](../code/12-time-series-and-survival/10-kaplan-meier-survival-curve.py)

## The idea in plain words

**Survival analysis** studies how long until something happens: a customer cancels, a machine breaks, a patient recovers. The difficulty is **censoring**: for some people, the event has not happened yet when we stop watching. We know only that they lasted **at least** that long.

Dropping them would be wrong, and so would counting their time as an event. The **Kaplan-Meier** curve uses them correctly. At each time an event happens, it asks: of the people still being watched, what share had the event now? It multiplies the shares that survived.

The **log-rank test** compares the curves of two groups.

## The example we will use

Customers of a music service, with months until they cancelled. A plus sign means still subscribed when we last looked: censored.

- **Basic plan:** 2, 3, 3+, 5, 6, 8+
- **Premium plan:** 4, 6+, 7, 9+, 10, 12+

## The equation, piece by piece

At each time t when at least one cancellation happens:

```
n = customers still at risk just before t   (not cancelled, not censored earlier)
d = cancellations at t
S(t) = S(previous) * (1 - d / n)
```

A censored customer is at risk up to their time, then leaves the count without being an event.

### Log-rank

At each event time, the expected cancellations in group 1 if both groups were the same:

```
expected = d * (group 1 at risk) / (all at risk)
variance = (group 1 at risk)(group 2 at risk) d (n - d) / (n^2 (n - 1))
statistic = (observed - expected)^2 / variance
```

It is compared with a chi-squared distribution with 1 degree of freedom.

## The graph, step by step

The basic plan's curve starts at 1 at month 0.

1. Flat at **1** until month 2.
2. At month 2, steps down to **0.833**.
3. At month 3, steps down to **0.667**.
4. At month 5, steps down to **0.444**.
5. At month 6, steps down to **0.222**.
6. Flat at 0.222 until month 8, where the last customer is censored, and the curve ends.

Shape in one sentence: a staircase that only goes down, with a step at each cancellation.

## The derivation

Why multiply:

1. To still be subscribed after month 5, a customer must survive month 2, and month 3, and month 5.
2. Each is a chance given survival so far: the share of those at risk who did not cancel.
3. The chance of all of them is the product. This is the chain rule of probability.
4. Censored customers count in every "at risk" while they are watched, so their information is used, but never counted as cancellations.

## Walkthrough with numbers

### Basic plan

- **Month 2:** at risk 6, cancelled 1. S = 1 times 5/6 = **0.833**.
- **Month 3:** at risk 5, cancelled 1. S = 0.833 times 4/5 = **0.667**. One customer is censored at 3 too; they leave after this step.
- **Month 5:** at risk 3, cancelled 1. S = 0.667 times 2/3 = **0.444**.
- **Month 6:** at risk 2, cancelled 1. S = 0.444 times 1/2 = **0.222**.

### The wrong way

Dropping the censored customers would give 4 customers with 2 cancellations by month 3, so 0.5 still subscribed. Counting censored as cancelled would give 0.5 too. Kaplan-Meier gives **0.667**, using what is known.

### Premium plan

- **Month 4:** at risk 6. **0.833**.
- **Month 7:** at risk 4. **0.625**.
- **Month 10:** at risk 2. **0.312**.

### Median survival

The first time the curve reaches 0.5 or below: **5 months** for basic, **10 months** for premium.

### Log-rank test

At each cancellation time, the observed and expected basic cancellations:

- Month 2: 12 at risk, 6 basic. 1 basic cancelled; expected **0.5**.
- Month 3: 11 at risk, 5 basic. 1 cancelled; expected **0.455**.
- Month 4: 9 at risk, 3 basic. 0 cancelled; expected **0.333**.
- Month 5: 8 at risk, 3 basic. 1 cancelled; expected **0.375**.
- Month 6: 7 at risk, 2 basic. 1 cancelled; expected **0.286**.
- Month 7: 5 at risk, 1 basic. 0 cancelled; expected **0.2**.
- Month 10: 2 at risk, 0 basic. Expected **0**.

Observed basic cancellations: **4**. Expected: **2.149**. Variance: **1.319**.

Statistic: (4 - 2.149)^2 / 1.319 = **2.599**. p-value **0.107**.

Basic customers cancel more, but with only 12 customers, this could still be chance at the usual 5 percent level. The package lifelines gives the same curve and test.

## The code

```python
def km(data):
    times = sorted({t for t, e in data if e == 1})
    s, out = 1.0, []
    for t in times:
        at_risk = sum(1 for u, e in data if u >= t)
        died = sum(1 for u, e in data if u == t and e == 1)
        s *= 1 - died / at_risk
        out.append((t, at_risk, died, s))
    return out


def median(curve):
    return next(t for t, n, d, s in curve if s <= 0.5)
```

With lifelines: `KaplanMeierFitter().fit(durations, events)`, `.survival_function_`, `.median_survival_time_`, and `lifelines.statistics.logrank_test`.

## What the sighted picture shows

Two staircase lines starting at 1 on the left and stepping down to the right, one per plan. Small tick marks on the lines show censored customers. The premium line stays higher for longer.

## When it goes wrong

- **Censoring linked to the outcome.** If customers about to cancel stop being tracked, the curve is too optimistic.
- **Few at risk at the end.** The last steps are big and unreliable.
- **Crossing curves.** The log-rank test is weak when the curves cross.
- **Comparing groups that differ in other ways.** Use [Cox proportional hazards](11-cox-proportional-hazards.md) to adjust for other columns.

## The most important line

```python
s *= 1 - died / at_risk
```

Survive each step, given you survived the ones before.

## Mental model to keep

### As a picture

A group of hikers on a long trail. At each point where someone turns back, the guide counts who is still walking and notes the share who kept going. Hikers who leave the trail by a side path are not counted as turning back; they simply stop being counted. Multiplying the shares gives the chance of reaching each point.

### As a rule, without a picture

At each event time: multiply by (1 - events / at risk). Censored people count as at risk until their time, never as events. Median: first time the curve is 0.5 or below. Log-rank: observed against expected events, squared, over the variance.

## If you get confused, explore it by touch

Stand six coins in a row for the basic customers. At each cancellation month, lay one coin flat, and divide the standing coins by those standing just before. Remove censored coins without laying them flat.

## Check yourself

1. 10 at risk, 1 event; then 8 at risk, 2 events. What is the survival after both?
2. Why are censored customers not simply dropped?
3. What does a log-rank p-value of 0.107 tell you?

### Answers

1. 0.9 times 0.75 = 0.675.
2. They tell us they lasted at least that long; dropping them makes the curve too pessimistic.
3. The difference might be chance; it is not significant at the 5 percent level.

## Try next

- [Cox proportional hazards](11-cox-proportional-hazards.md)
