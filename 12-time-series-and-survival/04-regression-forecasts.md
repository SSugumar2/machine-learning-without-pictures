# Regression forecasts

- **Category**: Time series and survival
- **Graphs used**: none. Values are given quarter by quarter.
- **Prerequisites**: [Multiple linear regression](../06-regression-models/02-multiple-linear-regression.md), [Turning categories into numbers](../01-data-preparation/05-turning-categories-into-numbers.md)
- **Code file**: [04-regression-forecasts.py](../code/12-time-series-and-survival/04-regression-forecasts.py)

## The idea in plain words

A time series can be forecast with ordinary regression: use **time** as an input for the trend, and **quarter of the year** as category columns for the season.

- **Linear trend:** a straight line in time.
- **Quadratic trend:** a gently curving line.
- **Exponential trend:** growth by a fixed percentage. Fit a line to the log of the values.
- **Additive season:** a fixed amount added for each quarter.
- **Multiplicative season:** a fixed percentage. Fit on the log of the values.

## The example we will use

The shop's sales, training on quarters 1 to 12 and testing on 13 to 16: **175, 166, 159 and 190**.

The season columns are three yes-or-no columns: "is it quarter 2", "quarter 3", "quarter 4". Quarter 1 is the baseline.

## The equation, piece by piece

```
linear:       y = a + b t
quadratic:    y = a + b t + c t^2
exponential:  ln y = a + b t,     so y = e^a * (e^b)^t
with season:  y = a + b t + c2 Q2 + c3 Q3 + c4 Q4
multiplicative season: ln y = a + b t + c2 Q2 + c3 Q3 + c4 Q4
```

- **Q2** is 1 in quarter 2 and 0 otherwise, and so on.
- **e^b** is the growth factor per quarter in the exponential model.

## The derivation

Why take logs for a multiplicative model:

1. Multiplicative: y = trend times season factor.
2. The log of a product is a sum: ln y = ln trend + ln season factor.
3. So on the log scale, it is an ordinary additive regression.
4. Turn the fitted parts back with e^: each quarter's factor is e^(its part).

## Walkthrough with numbers

### Trends only

- **Linear:** y = **100.924 + 4.871 t**.
- **Quadratic:** 104.8864 + 3.1726 t + 0.1306 t^2.
- **Exponential:** y = **103.1 times 1.0376^t**: about 3.8 percent growth per quarter.

The linear trend's forecasts for quarters 13 to 16: **164.24, 169.11, 173.98 and 178.85**. A smooth line through the middle of the zigzag. Mean absolute error **10**.

### Trend plus season

The fitted parts: start **110.49**, slope **4.969** per quarter, quarter 2 **-15.302**, quarter 3 **-25.938**, quarter 4 **0.427**, all compared with quarter 1.

So quarter 1 sits about 15 above quarter 2 and about 26 above quarter 3, close to the true differences of 15 and 25.

Forecasts for quarters 13 to 16: **175.08, 164.75, 159.08 and 190.42**. Mean absolute error **0.46**. The best of all the methods so far. This series really is a line plus a fixed season, so this model matches how it was made.

### Multiplicative season

On the log scale, the quarter factors become **0.887, 0.816 and 0.994** for quarters 2 to 4, compared with quarter 1. The forecasts: 182.07, 167.79, 160.28 and 202.85. Too high at the end: this series is additive, and the multiplicative model makes the swings grow.

## The code

The code file fits each model with NumPy's least squares. With statsmodels, the formula `ols("y ~ t + C(quarter)", data)` does the same.

## What the sighted picture shows

The data with a straight fitted line through them for the trend model, and a zigzag fitted line for the trend plus season model, extending into the forecast quarters.

## When it goes wrong

- **Extrapolating a curve.** A quadratic trend can turn sharply beyond the data.
- **Ignoring correlated errors.** Errors in time series are often linked from one period to the next, which makes the usual standard errors too small. See [ARIMA family](08-arima-family.md) for forecasting on residuals.
- **Changing trends.** A single line assumes the past growth continues.
- **Additive or multiplicative.** Check whether the swings grow with the level.

## The most important line

```python
fs = b_s[0] + b_s[1] * tt + D[TR:] @ b_s[2:]
```

A trend line plus a fixed amount for each quarter.

## Mental model to keep

### As a picture

A tailor making a long zigzag scarf. The pattern repeats every four rows, while the scarf slowly widens. Regression learns how much it widens per row and how much each row in the pattern sticks out.

### As a rule, without a picture

Time as a number for the trend; quarters as yes-or-no columns for the season. Logs for exponential trends and multiplicative seasons. Least squares as usual.

## If you get confused, explore it by touch

Lay a ruler across the tops of 12 coin stacks so it touches them on average: that is the trend line. Then for each quarter of the year, measure how far those stacks usually stick above or below the ruler.

## Check yourself

1. y = 100 + 5 t, and quarter 3 adds -15. What is the forecast for quarter 20, if it is a quarter 3?
2. A growth factor of 1.05 per period. What is the slope on the log scale?
3. Why are there only three season columns for four quarters?

### Answers

1. 100 + 100 - 15 = 185.
2. ln 1.05 = 0.0488.
3. Quarter 1 is the baseline, absorbed into the start value.

## Try next

- [Stationarity and differencing](05-stationarity-and-differencing.md)
