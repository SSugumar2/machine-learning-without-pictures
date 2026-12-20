# Cox proportional hazards

- **Category**: Time series and survival
- **Graphs used**: none.
- **Prerequisites**: [Kaplan-Meier survival curve](10-kaplan-meier-survival-curve.md), [Maximum likelihood](../00-foundations/18-maximum-likelihood.md), [Second-order methods](../05-gradient-descent-and-optimisers/11-second-order-methods.md)
- **Code file**: [11-cox-proportional-hazards.py](../code/12-time-series-and-survival/11-cox-proportional-hazards.py)

## The idea in plain words

Kaplan-Meier compares groups. The **Cox model** asks how much each column changes the risk of the event, like a regression for survival data, and it handles censoring.

The **hazard** is the risk of the event right now, for someone who has not had it yet. The Cox model says:

```
hazard of a person = baseline hazard over time * e^(beta * x)
```

The baseline can have any shape over time; it is never estimated. Only beta is. **e^beta** is the **hazard ratio**: how many times higher the risk is when x goes up by 1.

"Proportional" means that the ratio between two people's hazards stays the same at every moment.

## The example we will use

The customers from [Kaplan-Meier survival curve](10-kaplan-meier-survival-curve.md). One column: **premium**, 1 for premium and 0 for basic.

- Basic: 2, 3, 3+, 5, 6, 8+
- Premium: 4, 6+, 7, 9+, 10, 12+

## The equation, piece by piece

### Partial likelihood

At each cancellation time, the chance that it was **this** customer who cancelled, among everyone at risk:

```
e^(beta * x of the one who cancelled) / sum over everyone at risk of e^(beta * x)
```

Multiply these over all cancellation times, take logs, and find the beta that makes it largest.

### Newton's method

```
beta = beta - slope / curvature
```

The slope at each cancellation is x of the person minus the weighted average x of those at risk. The curvature is minus the weighted variance of x among those at risk.

## The derivation

Why the baseline cancels:

1. Person i's hazard at time t is h0(t) e^(beta x_i).
2. The chance that the event at t happens to i, given that it happens to someone at risk, is h0(t) e^(beta x_i) divided by the sum of h0(t) e^(beta x_j).
3. h0(t) appears on top and on every bottom term, and cancels.
4. So beta can be found without knowing anything about the baseline's shape.

Censored customers appear in the "at risk" sums while they are watched, but never on top.

## Walkthrough with numbers

### At beta = 0

Everyone has weight e^0 = 1. At month 2, all 12 are at risk, so the chance that it was this basic customer who cancelled is **1/12 = 0.0833**.

The log partial likelihood at beta = 0: **-13.408**. Its slope is **-1.8514**: lowering beta raises it. A nudge test gives the same slope.

### Newton's method

Starting from 0, the steps: **-1.4041, -1.3404, -1.341, -1.341** and so on. It settles at **beta = -1.341**, with a slope of **0**. The log partial likelihood is now **-12.1739**.

### The hazard ratio

e^-1.341 = **0.262**. At any moment, a premium customer is about a quarter as likely to cancel as a basic customer who is still subscribed.

### How sure

The standard error of beta is **0.887**. A 95 percent range for the hazard ratio: from **0.046** to **1.487**. It includes 1, so with 12 customers we cannot be sure that premium really lowers the risk. This agrees with the log-rank test's p-value of 0.107.

The package lifelines gives the same beta, **-1.341**, and hazard ratio, **0.262**.

## The code

```python
import math


def log_partial(beta):
    total = 0.0
    for t, e, x in ALL:
        if e == 1:
            risk = sum(math.exp(beta * xx) for u, ee, xx in ALL if u >= t)
            total += beta * x - math.log(risk)
    return total


def slope(beta):
    s = 0.0
    for t, e, x in ALL:
        if e == 1:
            rs = [(math.exp(beta * xx), xx) for u, ee, xx in ALL if u >= t]
            s += x - sum(w * xx for w, xx in rs) / sum(w for w, xx in rs)
    return s


def curve(beta):
    c = 0.0
    for t, e, x in ALL:
        if e == 1:
            rs = [(math.exp(beta * xx), xx) for u, ee, xx in ALL if u >= t]
            m = sum(w * xx for w, xx in rs) / sum(w for w, xx in rs)
            c -= sum(w * xx * xx for w, xx in rs) / sum(w for w, xx in rs) - m * m
    return c
```

With lifelines: `CoxPHFitter().fit(df, duration_col="t", event_col="e")`, then `.summary`, `.hazard_ratios_` and `.check_assumptions(df)` to test proportional hazards.

## What the sighted picture shows

A table of columns with their hazard ratios and confidence ranges, often drawn as a forest plot: one row per column, a dot at the hazard ratio, a horizontal line for its range, and a vertical line at 1. Rows whose line crosses 1 are not clearly different from no effect.

## When it goes wrong

- **Hazards that are not proportional.** If premium only helps in the first months, one ratio cannot describe it. Check with Schoenfeld residuals.
- **Ties.** When several events share a time, approximations such as Breslow or Efron are used. This example has none.
- **Few events.** About 10 events per column is a common minimum.
- **Hazard ratio as a probability.** 0.262 is a ratio of risks at each moment, not "26 percent will cancel".

## The most important line

```python
total += beta * x - math.log(risk)
```

At each event, how likely was it to be this person rather than anyone else still at risk.

## Mental model to keep

### As a picture

A lottery held at every month when someone cancels. Everyone still subscribed holds tickets: one ticket each for basic customers, and e^beta tickets each for premium customers. The Cox model finds the number of premium tickets that best explains who was drawn each time.

### As a rule, without a picture

Hazard = baseline times e^(beta x). Partial likelihood: product over events of the person's weight over the weights of all at risk. Maximise with Newton. Hazard ratio = e^beta. The baseline cancels out.

## If you get confused, explore it by touch

At each cancellation month, put a token in a bag for every customer still subscribed, using a different token shape for premium. Feel how often the drawn shape matches who really cancelled.

## Check yourself

1. beta = -0.693. What is the hazard ratio?
2. beta = 0.405. What is the hazard ratio?
3. Why does the baseline hazard not need to be estimated?

### Answers

1. e^-0.693 = 0.5.
2. e^0.405 = 1.5.
3. It multiplies every term in each ratio, so it cancels.

## Try next

- The next category: neural network basics
