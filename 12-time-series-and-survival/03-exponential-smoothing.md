# Exponential smoothing

- **Category**: Time series and survival
- **Graphs used**: none. Values are given quarter by quarter.
- **Prerequisites**: [Simple forecasts](02-simple-forecasts.md)
- **Code file**: [03-exponential-smoothing.py](../code/12-time-series-and-survival/03-exponential-smoothing.py)

## The idea in plain words

The moving average treats the last few values equally and ignores everything older. **Exponential smoothing** weighs all past values, with weights that shrink the further back they are.

- **Simple exponential smoothing:** a level only. For data without trend or season.
- **Holt:** a level and a trend.
- **Holt-Winters:** a level, a trend and a season, additive or multiplicative.

Each part is updated after every new value with a smoothing setting between 0 and 1: alpha for the level, beta for the trend, gamma for the season.

## The example we will use

The shop's 12 training quarters, from 117 to 172, and the 4 test quarters, **175, 166, 159 and 190**.

## The equation, piece by piece

### Simple

```
level = alpha * new value + (1 - alpha) * old level
forecast = level
```

### Holt

```
level = alpha * value + (1 - alpha) * (old level + old trend)
trend = beta * (level - old level) + (1 - beta) * old trend
forecast h steps ahead = level + h * trend
```

### Holt-Winters, additive

```
level  = alpha * (value - season m back) + (1 - alpha) * (old level + old trend)
trend  = beta * (level - old level) + (1 - beta) * old trend
season = gamma * (value - level) + (1 - gamma) * season m back
forecast = level + h * trend + the matching season
```

In the multiplicative version, the season divides and multiplies instead of subtracting and adding.

## The derivation

Why the weights are exponential:

1. Expand the simple update: level = alpha y_t + (1 - alpha) level_(t-1).
2. Replace level_(t-1) by its own update: alpha y_t + alpha (1 - alpha) y_(t-1) + (1 - alpha)^2 level_(t-2).
3. Keep going: the weight on the value k steps back is **alpha (1 - alpha)^k**.
4. Each step back, the weight is multiplied by 1 - alpha: an exponential decay.

With alpha 0.5, the last four values get weights **0.5, 0.25, 0.125 and 0.0625**.

## Walkthrough with numbers

### Simple, alpha 0.5

Starting at the first value, the one-step guesses for quarters 1 to 6: **117, 117, 110.5, 105.25, 118.12 and 125.56**.

For quarter 3: 0.5 times 104 + 0.5 times 117 = **110.5**.

After 12 quarters, the forecast is **156.87** with alpha 0.5, but only **132.51** with alpha 0.1, which remembers too much of the old, lower values. Either way, simple smoothing gives a flat forecast and cannot follow a trend.

### Holt, alpha 0.5, beta 0.3

After 12 quarters: level **160.85**, trend **6.23** a quarter.

Forecasts for quarters 13 to 16: **167.08, 173.3, 179.53 and 185.75**. A rising line, but with no season. Mean absolute error **10**.

### Holt-Winters, alpha 0.5, beta 0.3, gamma 0.3

Starting values from the first two years:

- Level: the first year's mean, **113**.
- Trend: the change between the first two years' means, per quarter: **4.75**.
- Seasons: the first year minus 113: **4, -9, -13 and 18**.

After 12 quarters: level **158.05**, trend **4.414**, seasons **7.05, -7.98, -14.97 and 15.57**.

Forecasts for quarters 13 to 16: **169.51, 158.89, 156.32 and 191.28**. The true values are 175, 166, 159 and 190. Mean absolute error **4.14**.

Better than Holt, but not better than the simple "seasonal naive plus growth" of [Simple forecasts](02-simple-forecasts.md), at 1.25. The settings here were chosen by hand; libraries fit them to the data.

## The code

```python
def ses(y, a):
    level = y[0]
    out = []
    for v in y:
        out.append(level)
        level = a * v + (1 - a) * level
    return out, level


def holt(y, a, b):
    level, trend = y[0], y[1] - y[0]
    for v in y[1:]:
        prev = level
        level = a * v + (1 - a) * (level + trend)
        trend = b * (level - prev) + (1 - b) * trend
    return level, trend


def holt_winters(y, a, b, g, m=4):
    level = sum(y[:m]) / m
    trend = (sum(y[m:2 * m]) - sum(y[:m])) / m / m
    season = [v - level for v in y[:m]]
    for t in range(m, len(y)):
        s = season[t % m]
        prev = level
        level = a * (y[t] - s) + (1 - a) * (level + trend)
        trend = b * (level - prev) + (1 - b) * trend
        season[t % m] = g * (y[t] - level) + (1 - g) * s
    return level, trend, season
```

With statsmodels: `SimpleExpSmoothing`, `Holt` and `ExponentialSmoothing(y, trend="add", seasonal="add", seasonal_periods=4)`, whose `fit()` chooses alpha, beta and gamma. With the same start and alpha, `SimpleExpSmoothing` gives the same forecast, **156.87**.

## What the sighted picture shows

The data as dots and the smoothed level as a line that follows them with a slight delay. With a small alpha, the line is smooth and slow; with a large alpha, it jumps with each dot.

## When it goes wrong

- **Wrong model.** Simple smoothing on trending data always lags.
- **Starting values.** With short series they matter a lot.
- **Damping.** Holt's trend continues forever. A damped trend, `damped_trend=True`, flattens it for long forecasts.
- **Settings near 1.** The model chases noise.

## The most important line

```python
level = a * v + (1 - a) * level
```

A little of the new value, and the rest from memory.

## Mental model to keep

### As a picture

A thermostat that does not jump at every draught. Each new reading moves its idea of the room temperature only part of the way. Holt adds a sense of whether the room is warming or cooling, and Holt-Winters remembers that afternoons are always warmer.

### As a rule, without a picture

New level = alpha times the new value + (1 - alpha) times the old forecast. Weights on the past decay by (1 - alpha) per step. Add a trend with beta, a season with gamma.

## If you get confused, explore it by touch

Fill a glass half with cold water. Each step, pour out half and fill up with water at the new temperature. Feel how the glass follows the new temperatures, but remembers a little of each earlier one.

## Check yourself

1. alpha 0.2, old level 40, new value 50. What is the new level?
2. What weight does the value two steps back get with alpha 0.2?
3. Why can simple exponential smoothing not forecast a trend?

### Answers

1. 42.
2. 0.2 times 0.8^2 = 0.128.
3. Its forecast is a flat line at the last level.

## Try next

- [Regression forecasts](04-regression-forecasts.md)
