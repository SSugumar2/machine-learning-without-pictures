# ACF and PACF

- **Category**: Time series and survival
- **Graphs used**: two bar graphs, read lag by lag.
- **Prerequisites**: [Covariance and correlation](../00-foundations/15-covariance-and-correlation.md), [Stationarity and differencing](05-stationarity-and-differencing.md)
- **Code file**: [06-acf-and-pacf.py](../code/12-time-series-and-survival/06-acf-and-pacf.py)

## The idea in plain words

How strongly is a value linked to the value 1 step earlier, 2 steps earlier, and so on? These links are the **autocorrelations**. Listed lag by lag, they form the **autocorrelation function**, ACF.

The **partial autocorrelation function**, PACF, asks a sharper question: how strongly is a value linked to the value k steps back, **after removing** what the steps in between already explain?

They are the main tools for choosing ARMA models:

- An **AR** model shows a PACF that stops after p lags, and an ACF that fades.
- An **MA** model shows an ACF that stops after q lags, and a PACF that fades.

## The example we will use

A short series of 12 values, made by the AR(1) rule y(t) = 0.7 y(t - 1) + shock:

**1, 1.2, 1.64, 0.948, 0.064, -0.855, -0.899, -0.229, 0.54, 0.578, -0.096 and -0.867**.

And two long series of 2000 values: an AR(1) with phi 0.7, and an MA(1) with theta 0.6.

## The equation, piece by piece

```
ACF at lag k = sum over t of (y(t) - mean)(y(t - k) - mean) / sum over t of (y(t) - mean)^2
```

The PACF at lag k is the last coefficient when y(t) is regressed on its k previous values.

A bar that reaches beyond **plus or minus 1.96 / square root of n** is unlikely to be just chance.

## The graph, step by step

The ACF bar graph has lag on x and the autocorrelation on y, from -1 to 1, with dashed lines at the 1.96 band.

For the 12-value series:

1. Lag 1: **0.622**, above the band of **0.566**.
2. Lag 2: **0.056**, near zero.
3. Lag 3: **-0.334**, below zero, inside the band.
4. Lag 4: **-0.315**, inside the band.

Shape in one sentence: one tall bar at lag 1, then small bars inside the band.

## The derivation

Why the ACF of an AR(1) is phi^k:

1. y(t) = phi y(t - 1) + e(t), with the shock unlinked to the past.
2. Multiply by y(t - k) and take averages: the link at lag k is phi times the link at lag k - 1.
3. Starting from 1 at lag 0: phi, phi^2, phi^3 and so on. It fades away gradually.

Why its PACF stops after lag 1: once y(t - 1) is known, y(t - 2) adds nothing, because the rule only uses one step back.

Why the ACF of an MA(1) stops after lag 1: y(t) = e(t) + theta e(t - 1) shares a shock with y(t - 1), but none with y(t - 2). The lag 1 value is theta / (1 + theta^2).

## Walkthrough with numbers

### By hand

The lag 1 value multiplies each value's distance from the mean by the previous value's distance, adds these up, and divides by the sum of squared distances. The result, **0.622**, matches statsmodels.

The PACF for lags 1 to 3: **0.622, -0.538 and -0.121**. With only 12 values, the lag 2 PACF looks large; but 12 values are very few, and the band is wide.

### Long AR(1), phi 0.7

- ACF lags 1 to 4: **0.7, 0.49, 0.35 and 0.24**. Theory, 0.7^k: 0.7, 0.49, 0.34, 0.24. A gradual fade.
- PACF lags 1 to 3: **0.7, 0.01 and 0.01**. Cut off after lag 1.

### Long MA(1), theta 0.6

- ACF lags 1 to 3: **0.43, 0 and 0.02**. Theory for lag 1: 0.6 / 1.36 = **0.44**. Cut off after lag 1.
- PACF lags 1 to 3: **0.43, -0.23 and 0.16**. Fading, with alternating signs.

The band for 2000 values is only **0.044**, so small links can be seen.

## The code

```python
def acf_hand(y, k):
    m = sum(y) / len(y)
    top = sum((y[t] - m) * (y[t - k] - m) for t in range(k, len(y)))
    return top / sum((v - m) ** 2 for v in y)
```

With statsmodels: `acf(y, nlags=10)`, `pacf(y, nlags=10)`, and `plot_acf` and `plot_pacf` for the bar graphs.

## What the sighted picture shows

Two bar charts, one above the other, with lag along the bottom. Each bar rises from zero up or down. A shaded band around zero marks the range that could be chance. An AR(1) ACF looks like a row of bars shrinking step by step; its PACF has one tall bar and then nothing.

## When it goes wrong

- **Non-stationary series.** A trend makes the ACF fade very slowly from near 1. Difference first.
- **Short series.** The band is wide, and patterns are unreliable.
- **Season.** A peak at lag 4 or 12 shows a season, which needs seasonal terms.
- **Mixed ARMA.** Both functions fade, and neither cuts off cleanly. Use AIC to choose.

## The most important line

```python
top = sum((y[t] - m) * (y[t - k] - m) for t in range(k, len(y)))
```

A correlation of the series with itself, shifted k steps.

## Mental model to keep

### As a picture

An echo in a valley. The ACF is how loud the echo is after one second, two seconds, three seconds: an AR echo fades gradually. The PACF asks how much of each echo is new sound, not just the echo of an echo.

### As a rule, without a picture

ACF: correlation with lag k. PACF: correlation with lag k after removing lags in between. AR(p): PACF cuts off after p. MA(q): ACF cuts off after q. Band: 1.96 / square root of n.

## If you get confused, explore it by touch

Write the 12 values on cards in a row. Lay a second copy of the row underneath, shifted one card to the right. Pairs above and below that are both high or both low make the lag 1 autocorrelation positive.

## Check yourself

1. An AR(1) has phi 0.5. What is its ACF at lag 3?
2. What is the band for 100 values?
3. Which function cuts off for an MA(2) model?

### Answers

1. 0.125.
2. 0.196.
3. The ACF, after lag 2.

## Try next

- [AR, MA and ARMA](07-ar-ma-and-arma.md)
