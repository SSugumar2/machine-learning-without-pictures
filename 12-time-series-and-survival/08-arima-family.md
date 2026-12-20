# ARIMA family

- **Category**: Time series and survival
- **Graphs used**: none. Values are given quarter by quarter.
- **Prerequisites**: [AR, MA and ARMA](07-ar-ma-and-arma.md), [Stationarity and differencing](05-stationarity-and-differencing.md)
- **Code file**: [08-arima-family.py](../code/12-time-series-and-survival/08-arima-family.py)

## The idea in plain words

**ARIMA** is ARMA on a differenced series. The I stands for integrated: after forecasting the differences, they are added back up.

ARIMA(p, d, q):

- **p:** the number of AR terms
- **d:** how many times to difference
- **q:** the number of MA terms

**SARIMA** adds seasonal parts: SARIMA(p, d, q)(P, D, Q, m), with the same letters for the season, and m the season length.

The orders can be chosen **automatically**, by trying several and keeping the one with the lowest AIC.

A related idea, **forecasting on residuals**: fit a regression for trend and season, then an ARMA model to what is left.

## The example we will use

The shop's sales: train on quarters 1 to 12, test on 13 to 16, which are **175, 166, 159 and 190**.

## The equation, piece by piece

```
ARIMA(0, 1, 1):        change(t) = e(t) + theta * e(t - 1)
SARIMA(0,0,0)(0,1,0,4) with constant:  y(t) - y(t - 4) = c + e(t)
```

The second says: this quarter equals the same quarter last year, plus a constant yearly growth.

```
AIC = 2 * (number of parameters) - 2 * ln(likelihood)
```

Lower is better.

## The derivation

Why the SARIMA above is "seasonal naive plus growth":

1. The forecast for y(t) - y(t - 4) is c, the average seasonal difference.
2. So y(t) = y(t - 4) + c: last year's value plus the average growth over a year.
3. That is exactly the best simple forecast of [Simple forecasts](02-simple-forecasts.md).

Why the forecast for ARIMA(0, 1, 1) is flat: beyond one step, the future shocks are guessed as 0, so the forecast change is 0, and the forecast stays at one level.

## Walkthrough with numbers

### ARIMA(0, 1, 1)

statsmodels estimates theta = **-0.39**. The forecasts: **160, 160, 160 and 160**. Mean absolute error **13**. It knows nothing about the season.

### SARIMA(0,0,0)(0,1,0,4) with a constant

Forecasts: **175.88, 164.88, 157.88 and 191.88**. Mean absolute error **1.25**.

By hand, last year plus the average yearly growth: **175.875, 164.875, 157.875 and 191.875**. The same, as the derivation says.

### Automatic choice

Keeping the seasonal difference and a constant, try p and q of 0 or 1. AIC:

- (0, 0): **40.8**
- (0, 1): **37.1**
- (1, 0): **39.5**
- (1, 1): **44.4**

The best is **p = 0, q = 1**. The package pmdarima's `auto_arima` does such a search over many orders.

### Forecasting on residuals

Fit trend plus quarter columns, as in [Regression forecasts](04-regression-forecasts.md), on quarters 1 to 12. The residuals have a lag 1 link of **-0.548**, and the last residual is **1.458**.

Add an AR(1) forecast of the residual, 1.458 times (-0.548)^h, to the regression forecast:

**174.28, 165.19, 158.84 and 190.55**. Mean absolute error **0.56**.

## The code

The code file fits the models with statsmodels: `ARIMA(y, order=(0, 1, 1))`, `SARIMAX(y, order=(0, 0, 0), seasonal_order=(0, 1, 0, 4), trend="c")`, and `.aic` to compare. The regression and residual parts are written out with NumPy.

## What the sighted picture shows

The training series, then forecast lines for the last year, each with a shaded fan around it showing the uncertainty, which widens the further ahead it goes.

## When it goes wrong

- **Too much differencing.** d or D too high adds noise and widens the fan.
- **Few data.** 12 quarters are very few for seasonal models; with so little data, simpler models win.
- **AIC with different d.** Models with different differencing are fitted on different data, so their AICs are not comparable.
- **Structural change.** A sudden shift, such as a new shop opening, breaks all of these.

## The most important line

```python
f = Xf @ b + np.array([res[-1] * phi ** h for h in range(1, 5)])
```

The regression gives the shape, and the residual model adds the short-term correction.

## Mental model to keep

### As a picture

ARIMA first straightens a slope into flat steps (differencing), then studies the rhythm of the steps (ARMA), then stacks the forecast steps back up into a slope. SARIMA does the same with whole years.

### As a rule, without a picture

ARIMA(p, d, q): difference d times, ARMA(p, q), add back. SARIMA adds a seasonal version with period m. Choose orders by AIC on the same d. Or: regression for trend and season, ARMA on the residuals.

## If you get confused, explore it by touch

Stack coins for 12 quarters. Make a row of the differences between each stack and the one four places earlier: they are all about the same height. Forecast that height again, and add it onto last year's stacks.

## Check yourself

1. Last value 100, previous 90. A forecast of the change equal to the last change. What is the next forecast?
2. The same, but the forecast change is half the last change?
3. Why can't you compare the AIC of ARIMA(1,1,0) with ARIMA(1,0,0)?

### Answers

1. 110.
2. 105.
3. They are fitted to different series: the differences and the values.

## Try next

- [Prophet](09-prophet.md)
