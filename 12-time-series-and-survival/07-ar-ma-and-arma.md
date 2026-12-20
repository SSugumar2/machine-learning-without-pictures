# AR, MA and ARMA

- **Category**: Time series and survival
- **Graphs used**: none. Values are given step by step.
- **Prerequisites**: [ACF and PACF](06-acf-and-pacf.md)
- **Code file**: [07-ar-ma-and-arma.py](../code/12-time-series-and-survival/07-ar-ma-and-arma.py)

## The idea in plain words

Three classic models for stationary series:

- **AR**, autoregressive: today is a fraction of yesterday, plus a new random **shock**. A shock fades slowly over many steps.
- **MA**, moving average: today is today's shock plus a fraction of yesterday's shock. A shock is forgotten after a fixed number of steps.
- **ARMA:** both together.

The "moving average" here is not the moving average of [Simple forecasts](02-simple-forecasts.md). It is a weighted sum of recent shocks.

## The example we will use

The same five shocks drive all three models, then nothing more:

**1, -0.5, 0.8, -1.2, 0.3, 0, 0, 0**

With **phi = 0.6** for the AR part and **theta = 0.5** for the MA part.

## The equation, piece by piece

```
AR(1):     y(t) = phi * y(t - 1) + e(t)
MA(1):     y(t) = e(t) + theta * e(t - 1)
ARMA(1,1): y(t) = phi * y(t - 1) + e(t) + theta * e(t - 1)
```

AR(p) and MA(q) use p and q steps back.

## The derivation

### The variance of an AR(1)

1. In a stationary series, the variance v is the same at every step.
2. y(t) = phi y(t - 1) + e(t), with the shock independent of the past.
3. So v = phi^2 v + variance of e.
4. **v = variance of e / (1 - phi^2)**. This only works if |phi| < 1; otherwise the series grows without limit.

### Forecasts from an AR(1)

The best guess for the next shock is 0. So the forecast h steps ahead is **phi^h times the last value**, measured from the mean. It decays towards the mean.

## Walkthrough with numbers

### AR(1)

1. 1
2. 0.6 times 1 - 0.5 = **0.1**
3. 0.6 times 0.1 + 0.8 = **0.86**
4. 0.6 times 0.86 - 1.2 = **-0.684**
5. 0.6 times -0.684 + 0.3 = **-0.1104**
6. No more shocks: **-0.0662**, **-0.0397**, **-0.0238**

The last shock's effect keeps going, shrinking by 0.6 each step, never quite reaching zero.

### MA(1)

1. 1
2. -0.5 + 0.5 times 1 = **0**
3. 0.8 + 0.5 times -0.5 = **0.55**
4. -1.2 + 0.5 times 0.8 = **-0.8**
5. 0.3 + 0.5 times -1.2 = **-0.3**
6. 0 + 0.5 times 0.3 = **0.15**
7. Then **0, 0**

One step after the last shock, everything is forgotten.

### ARMA(1,1)

**1, 0.6, 0.91, -0.254, -0.4524, -0.1214, -0.0729 and -0.0437**. It starts like the MA, then fades like the AR.

### Forecasts

From the AR's last value, -0.0238, the next three forecasts are **-0.01431, -0.00858 and -0.00515**.

For an AR(1) around a mean of 10, with a last value of 14: forecasts **12.4, 11.44 and 10.864**. Each time, the distance to 10 shrinks by 0.6.

### Variances, with shock variance 1

- AR(1), phi 0.6: 1 / (1 - 0.36) = **1.5625**
- MA(1), theta 0.5: 1 + 0.25 = **1.25**
- The ARMA(1,1) lag 1 autocorrelation: **0.773**

With phi = 1.1, after 10 steps an old value would have grown 1.1^10 = **2.594** times: unstable.

### Fitting

From 3000 values made by the ARMA(1,1) rule, statsmodels estimates phi = **0.6** and theta = **0.51**.

## The code

```python
ar.append(PHI * ar[-1] + e)
ma = [E[0]] + [E[t] + THETA * E[t - 1] for t in range(1, len(E))]
arma.append(PHI * arma[-1] + E[t] + THETA * E[t - 1])
```

Each AR and ARMA line runs inside a loop over the shocks. With statsmodels: `ARIMA(y, order=(1, 0, 1)).fit()`, where the order is (p, d, q) and d = 0 means no differencing.

## What the sighted picture shows

Three line charts reacting to the same shocks: the AR line keeps wiggling and slowly calms down; the MA line reacts sharply and returns to zero right after the shocks stop; the ARMA line does a bit of both.

## When it goes wrong

- **Non-stationary data.** Difference first, see [Stationarity and differencing](05-stationarity-and-differencing.md).
- **|phi| of 1 or more.** The model explodes or wanders.
- **Too many terms.** Choose p and q with AIC or BIC.
- **Long forecasts.** They return to the mean, so far-ahead ARMA forecasts are just the mean.

## The most important line

```python
arma.append(PHI * arma[-1] + E[t] + THETA * E[t - 1])
```

Some of yesterday's value, and some of yesterday's surprise.

## Mental model to keep

### As a picture

AR: a swing given a push. It keeps swinging, each time a bit less. MA: a door bell that rings for exactly one second after each press, then stops. ARMA: a swing that is also nudged by the last push for one more step.

### As a rule, without a picture

AR(1): phi times yesterday plus shock; effects fade by phi each step. MA(1): shock plus theta times yesterday's shock; effects last q steps. ARMA: both. Stable only with |phi| < 1.

## If you get confused, explore it by touch

Push a pendulum or a hanging key once and count how many swings it takes to stop: that is AR. Tap a table once and feel the single knock: that is MA.

## Check yourself

1. An AR(1) with phi 0.6, last value 2, and a new shock of 1. What is the new value?
2. An MA(1) with theta 0.5, new shock 1, last shock 2. What is the value?
3. Why must |phi| be below 1?

### Answers

1. 2.2.
2. 2.
3. Otherwise old values grow instead of fading, and the series has no fixed mean or spread.

## Try next

- [ARIMA family](08-arima-family.md)
