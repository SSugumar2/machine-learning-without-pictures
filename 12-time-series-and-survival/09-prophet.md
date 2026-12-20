# Prophet

- **Category**: Time series and survival
- **Graphs used**: none. Values are given quarter by quarter.
- **Prerequisites**: [Regression forecasts](04-regression-forecasts.md), [Functions and their shapes](../00-foundations/05-functions-and-their-shapes.md)
- **Code file**: [09-prophet.py](../code/12-time-series-and-survival/09-prophet.py)

## The idea in plain words

Prophet is a forecasting library made by Meta. It treats a time series as a sum of separate, readable parts:

- a **trend** that can bend at chosen or automatic points, called **changepoints**
- **seasons**, each built from sine and cosine waves, called **Fourier terms**
- **holidays** and special events, each with its own effect
- noise

It is a regression model, like [Regression forecasts](04-regression-forecasts.md), with flexible parts and sensible defaults, designed to be used without deep time series knowledge.

## The example we will use

The shop's sales: train on quarters 1 to 12 and test on 13 to 16, which are **175, 166, 159 and 190**. Time is measured in years: 0, 0.25, 0.5, and so on.

## The equation, piece by piece

```
y(t) = g(t) + s(t) + h(t) + noise
```

- **g(t):** the trend, a line whose slope can change at changepoints.
- **s(t):** the season. For a yearly season of order N:

```
s(t) = sum over n = 1 to N of ( a_n * cos(2 pi n t) + b_n * sin(2 pi n t) )
```

- **h(t):** a holiday effect: an extra amount on the holiday dates.

## The derivation

Why sines and cosines can make any yearly shape:

1. A sine and a cosine of the same frequency together make a wave of any height and any starting point.
2. Adding waves of 1, 2, 3 and more cycles per year adds finer and finer detail.
3. With quarterly data, there are only four points per year, so the first wave and half of the second are enough to reach any four values: 4 numbers, one for the level and three for the season.

That is why, for quarterly data, Fourier terms of order 2 and quarter columns give the same fit.

## Walkthrough with numbers

### The waves at the four quarters

The sine and cosine of 2 pi t at t = 0, 0.25, 0.5 and 0.75:

- sine: **0, 1, 0, -1**
- cosine: **1, 0, -1, 0**

The cosine of 4 pi t, two cycles per year: **1, -1, 1, -1**. Its sine is 0 at all four quarters, so it adds nothing here.

### A hand-made Prophet-style model

Fit a line plus the first sine, the first cosine and the second cosine, by least squares:

- start **105.26**, growth **19.87** per year
- sine part **-7.86**, cosine part **12.97**, second cosine **-2.77**

The season for quarters 1 to 4: **10.2, -5.1, -15.73 and 10.63**.

Forecasts for quarters 13 to 16: **175.08, 164.75, 159.08 and 190.42**, with a mean absolute error of **0.46**. Exactly the same as the regression with quarter columns.

### Prophet itself

With a yearly season of order 2 and no weekly or daily season:

- Forecasts: **174, 165, 159 and 191**
- Mean absolute error: about **1**
- Trend: about **106** at quarter 1 and **180** at quarter 16

Prophet's forecast is exactly the trend plus the seasonal part: the difference is **0**. Its numbers differ a little from the hand model because it adds gentle penalties and possible changepoints.

### A holiday

Suppose six quarters with values 150, 151, 163, 150, 149 and 162, where the third and sixth contain a festival. A column that is 1 in festival quarters and 0 otherwise gets a fitted effect of **12.5** on top of a base of **150**.

Prophet does this for every holiday in a list you give it, and can also spread the effect over a few days before and after.

## The code

The code file builds the hand model with NumPy and fits Prophet:

```python
m = Prophet(yearly_seasonality=2, weekly_seasonality=False, daily_seasonality=False, seasonality_mode="additive")
m.fit(df.iloc[:12])
fc = m.predict(df[["ds"]])
```

The data frame must have a date column called `ds` and a value column called `y`. Holidays are passed as `Prophet(holidays=table)`, and changepoints are tuned with `changepoint_prior_scale`.

## What the sighted picture shows

Prophet's component plot: one panel for the trend as a mostly straight line with gentle bends, one for each season as a repeating wave, and one for holidays as spikes on their dates. The forecast plot shows the data as dots and the forecast as a line with a shaded uncertainty band.

## When it goes wrong

- **Short series.** Prophet's defaults are designed for daily data over years.
- **Too many changepoints.** The trend follows noise. Lower `changepoint_prior_scale`.
- **Multiplicative seasons.** Set `seasonality_mode="multiplicative"` if swings grow with the level.
- **Treating it as magic.** It is a regression; it cannot foresee events not in its past or its holiday list.

## The most important line

```python
cols = lambda tt: np.column_stack([np.ones(len(tt)), tt, np.sin(2 * np.pi * tt), np.cos(2 * np.pi * tt), np.cos(4 * np.pi * tt)])
```

A season is a few waves added to a line.

## Mental model to keep

### As a picture

A musician building a song from separate tracks: a steady bass line that slowly rises (trend), a repeating melody (season), and a few drum hits on special days (holidays). Prophet records each track separately and plays them together.

### As a rule, without a picture

y = trend + season + holidays + noise. Trend: a line with changepoints. Season: sines and cosines. Holidays: an extra amount on given dates. Fitted as one regression.

## If you get confused, explore it by touch

Lay a ruler at a slight slope for the trend. Along it, place coins higher or lower in a repeating pattern of four for the season. Put an extra coin on two chosen positions for the holidays. The height at each position is the sum.

## Check yourself

1. What is sin(2 pi t) at t = 0.25?
2. Trend 120, season +8, holiday -3. What is the forecast?
3. Why do Fourier terms of order 2 match quarter columns for quarterly data?

### Answers

1. 1.
2. 125.
3. Both give exactly enough freedom to fit any four seasonal values that add to zero.

## Try next

- [Kaplan-Meier survival curve](10-kaplan-meier-survival-curve.md)
