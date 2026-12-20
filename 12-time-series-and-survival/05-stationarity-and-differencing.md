# Stationarity and differencing

- **Category**: Time series and survival
- **Graphs used**: none. Values are given quarter by quarter.
- **Prerequisites**: [Parts of a time series](01-parts-of-a-time-series.md), [Simple linear regression](../06-regression-models/01-simple-linear-regression.md)
- **Code file**: [05-stationarity-and-differencing.py](../code/12-time-series-and-survival/05-stationarity-and-differencing.py)

## The idea in plain words

A series is **stationary** if its behaviour does not change over time: the same mean, the same spread, and the same pattern of links between nearby values, whether you look at the start or the end.

Many methods, such as ARMA models, assume stationarity. Most real series are not stationary: they have trends and seasons. The usual fix is **differencing**: model the changes instead of the values.

- **First difference:** this value minus the previous one. Removes a trend.
- **Seasonal difference:** this value minus the value one season back. Removes a season.

The **augmented Dickey-Fuller** test, ADF, checks whether a series behaves like a random walk, which is the classic non-stationary case.

## The example we will use

The shop's sales, 117 to 190 over 16 quarters. And a random walk of 200 steps: each value is the last one plus a random step.

## The equation, piece by piece

```
first difference:    d(t) = y(t) - y(t - 1)
seasonal difference: d(t) = y(t) - y(t - m)
```

### ADF, in its simplest form

```
change(t) = a + gamma * y(t - 1) + noise
```

- If **gamma = 0**, the series has a **unit root**: a random walk. Changes do not depend on where you are.
- If **gamma < 0**, the series is pulled back towards a mean: stationary.

The test computes the t value of gamma and compares it with special critical values, about **-2.88** at 5 percent. Below that, reject the random walk.

The augmented test adds past changes to the right-hand side to soak up short-term patterns.

## The derivation

Why a random walk is not stationary:

1. y(t) = y(t - 1) + e(t). So y(t) = y(0) + e(1) + e(2) + ... + e(t).
2. Its variance is t times the variance of one step: it grows without limit.
3. The spread at the end is much larger than at the start, so the behaviour changes.

Why differencing fixes it: the first difference is just e(t), which is the same random step every time.

## Walkthrough with numbers

### First differences of sales

**-13, -4, 31, 2, -7, -6, 29, 7, -11, -7, 34, 3, -9, -7 and 31**. The trend is gone, but a jump of about 30 into every quarter 4 remains: the season.

### Seasonal differences, lag 4

**16, 22, 20, 18, 23, 19, 18, 23, 19, 21, 21 and 18**. Both trend and season are gone: each value is the yearly growth, about 20.

The sales' mean is **122.5** in the first half and **162.62** in the second. The seasonal differences' mean is **19.67** and **20**: steady.

### Seasonal, then first differences

**6, -2, -2, 5, -4, -1, 5, -4, 2, 0 and -3**: small values bouncing around 0.

### The ADF test

- **Random walk:** statistic **-1.67**, p-value **0.45**. Not below -2.88. Cannot reject the random walk.
- **Its differences:** statistic **-13.45**, p-value **0**. Clearly stationary.

By hand, regressing the change on the previous value gives gamma = **-0.0253** with a t value of **-1.67**: the same statistic.

## The code

```python
def diff(v, lag=1):
    return [b - a for a, b in zip(v[:-lag], v[lag:])]
```

The code file computes the ADF statistic both by hand and with statsmodels: `adfuller(y, maxlag=0, regression="c", autolag=None)` for the simple version, or `adfuller(y)` for the augmented one with automatic lags. Its partner, the KPSS test, `kpss(y)`, assumes stationarity and tests against it.

## What the sighted picture shows

The original series as a rising zigzag; below it, the differenced series as a flat band wobbling around a horizontal line. A random walk looks like a wandering line that drifts far from where it started.

## When it goes wrong

- **Too much differencing.** Differencing a stationary series adds a pattern of its own. Difference only as much as needed.
- **Low power.** With short series, the ADF test often fails to reject a random walk even when the series is stationary.
- **Ordinary t tables.** The ADF statistic needs its own critical values.
- **Structural breaks.** A sudden jump can look like a unit root.

## The most important line

```python
return [b - a for a, b in zip(v[:-lag], v[lag:])]
```

Model the change, not the level.

## Mental model to keep

### As a picture

A walker on a long staircase. Their height keeps changing, so "how high are they" never settles. But "how much did they climb this step" is always about the same. Differencing switches from watching the height to watching the steps.

### As a rule, without a picture

Stationary: same mean, spread and links over time. First difference removes trend; seasonal difference removes season. ADF: regress change on the last value; a t value below about -2.88 rejects the random walk.

## If you get confused, explore it by touch

Stack coins for 8 quarters of rising sales. Then make a second row where each stack is the difference between neighbours in the first row. The first row climbs; the second stays at about the same height.

## Check yourself

1. What are the first differences of 3, 5, 9 and 15?
2. What does gamma = 0 mean in the ADF regression?
3. Why does a random walk's variance grow?

### Answers

1. 2, 4, 6.
2. A unit root: the series behaves like a random walk.
3. It is a sum of more and more random steps.

## Try next

- [ACF and PACF](06-acf-and-pacf.md)
