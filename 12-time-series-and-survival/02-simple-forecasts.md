# Simple forecasts

- **Category**: Time series and survival
- **Graphs used**: none. Values are given quarter by quarter.
- **Prerequisites**: [Parts of a time series](01-parts-of-a-time-series.md), [Regression metrics](../04-measuring-a-model/01-regression-metrics.md)
- **Code file**: [02-simple-forecasts.py](../code/12-time-series-and-survival/02-simple-forecasts.py)

## The idea in plain words

Before using a clever forecasting method, try the simplest ones. They are fast, easy to explain, and often hard to beat. A clever method that cannot beat them is not worth using.

- **Naive:** tomorrow will be like today.
- **Seasonal naive:** next quarter 1 will be like the last quarter 1.
- **Moving average:** the average of the last few values.
- **Drift:** continue the straight line from the first value to the last.

## The example we will use

The shop's sales from [Parts of a time series](01-parts-of-a-time-series.md). Train on the first 12 quarters and forecast the last 4, whose true values are **175, 166, 159 and 190**.

The last year of training is **156, 145, 138 and 172**.

## The equation, piece by piece

With the last training value y_T and h steps ahead:

```
naive:          y_T
seasonal naive: the value one season back, y_(T + h - m)
moving average: average of the last k values
drift:          y_T + h * (y_T - y_1) / (T - 1)
```

- **m** is the season length, 4 quarters here.

## The derivation

Why the naive forecast is the best guess for a **random walk**:

1. In a random walk, each value is the last one plus an unpredictable step with mean 0.
2. The expected next value is the last value plus 0.
3. So no method can do better on average. Stock prices are often close to this.

## Walkthrough with numbers

### The four forecasts

- **Naive:** 172 for all four quarters.
- **Seasonal naive:** **156, 145, 138 and 172**, last year again.
- **Moving average of the last 4:** **152.75** for all four.
- **Drift:** **177, 182, 187 and 192**. The line from 117 to 172 over 11 steps rises 5 a quarter.

### How wrong, as mean absolute error

- Naive: **10**
- Seasonal naive: **19.75**
- Moving average: **19.75**
- Drift: **12**

Seasonal naive repeats the right shape, but last year's level, which is 20 too low. The moving average removes the season and also lags behind the trend.

### Combining two ideas

Seasonal naive plus one year of growth: last year's values plus the average yearly increase of the training data. That gives **175.875, 164.875, 157.875 and 191.875**, with a mean absolute error of only **1.25**.

The best simple forecast used both the season and the trend. Any further method must beat **1.25** to be worth it.

## The code

```python
naive = [TRAIN[-1]] * 4
snaive = TRAIN[-4:]
ma4 = [sum(TRAIN[-4:]) / 4] * 4
drift = [TRAIN[-1] + h * (TRAIN[-1] - TRAIN[0]) / 11 for h in range(1, 5)]
```

 In statsmodels and other libraries these are rarely needed as functions; the package sktime has `NaiveForecaster(strategy="last")`, `"mean"` and `"drift"`.

## What the sighted picture shows

The training data as a line, then four forecast lines extending to the right: a flat line for naive, a copy of last year's zigzag for seasonal naive, a lower flat line for the moving average, and a rising straight line for drift. The true values are drawn as dots for comparison.

## When it goes wrong

- **Judging methods on the training data.** Always test on later values the method did not see.
- **One test period.** A single year can be unusual. Use several, with a rolling origin.
- **Forgetting the baselines.** Reports of complex models without a naive comparison are hard to trust.

## The most important line

```python
sdrift = [TRAIN[-4 + h] + 4 * (sum(TRAIN[-4:]) - sum(TRAIN[:4])) / 4 / 8 for h in range(4)]
```

Last year's shape, lifted by the usual yearly growth.

## Mental model to keep

### As a picture

A weather forecaster with four simple rules: tomorrow will be like today; this week will be like the same week last year; it will be about the average of recent days; it will keep warming at the rate it has been. Each rule is a yardstick for any better method.

### As a rule, without a picture

Naive: last value. Seasonal naive: last season's value. Moving average: mean of the last k. Drift: line from first to last. Always compare new methods against these.

## If you get confused, explore it by touch

Lay the 12 training stacks of coins in a row. For each forecast rule, build four more stacks to the right. Compare each new row with the four true stacks.

## Check yourself

1. The last three values are 10, 12 and 11. What is the moving average of 3?
2. A quarterly series had 12 in quarter 2 last year. What is the seasonal naive forecast for quarter 2?
3. Why compare with naive forecasts?

### Answers

1. 11.
2. 12.
3. A complex method is only worth using if it does better than these.

## Try next

- [Exponential smoothing](03-exponential-smoothing.md)
