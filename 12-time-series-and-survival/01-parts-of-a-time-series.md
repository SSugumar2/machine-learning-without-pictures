# Parts of a time series

- **Category**: Time series and survival
- **Graphs used**: one. x is the quarter, y the sales. Values are given quarter by quarter.
- **Prerequisites**: [The graph picture in your mind](../00-foundations/02-the-graph-picture-in-your-mind.md), [Describing data with numbers](../00-foundations/14-describing-data-with-numbers.md)
- **Code file**: [01-parts-of-a-time-series.py](../code/12-time-series-and-survival/01-parts-of-a-time-series.py)

## The idea in plain words

A **time series** is a list of values in time order: sales each quarter, temperature each day. Its values are usually made of four parts:

- **Level:** where the values sit.
- **Trend:** the slow rise or fall of the level.
- **Season:** a pattern that repeats every fixed period, such as every year.
- **Noise:** what is left, the small random wobbles.

They can combine in two ways:

- **Additive:** value = trend + season + noise. The seasonal swing is the same size every year.
- **Multiplicative:** value = trend times season times noise. The swing grows as the trend grows.

Separating the parts is called **decomposition**. It shows what is going on, and most forecasting methods are built on it.

## The example we will use

A shop's sales over four years, 16 quarters:

- Year 1: **117, 104, 100, 131**
- Year 2: **133, 126, 120, 149**
- Year 3: **156, 145, 138, 172**
- Year 4: **175, 166, 159, 190**

The series was made as 100 + 5 times the quarter number, plus a season of +10, -5, -15 and +10 for quarters 1 to 4, plus small noise. The decomposition should find that again.

## The equation, piece by piece

### The trend, by a centred moving average

```
trend at t = ( 0.5 y(t-2) + y(t-1) + y(t) + y(t+1) + 0.5 y(t+2) ) / 4
```

It averages exactly one year, so the seasonal ups and downs cancel. Half weights at both ends make it centred on t, because 4 is even.

### The season

```
sales minus trend, for each quarter of the year, averaged over the years
then shift these averages so they add up to 0
```

### The remainder

```
remainder = sales - trend - season
```

## The graph, step by step

1. The line starts at **117** in quarter 1, dips to **104** and **100**, then jumps to **131** in quarter 4.
2. Year 2 repeats the shape, higher: **133, 126, 120, 149**.
3. Every year: high in quarter 1, lower in 2, lowest in 3, highest in 4.
4. By quarter 16 the line has climbed to **190**.

Shape in one sentence: a zigzag with the same yearly pattern, riding on a line that climbs about 5 per quarter.

## The derivation

Why a one-year average removes the season:

1. The four seasonal parts add up to 0 over a year: +10 - 5 - 15 + 10 = 0.
2. An average over any four consecutive quarters contains each seasonal part once.
3. So the seasonal parts cancel and only the trend and some averaged noise remain.

## Walkthrough with numbers

### The trend

The centred moving average for quarters 3 to 14: **115, 119.75, 125, 129.75, 134.88, 140.12, 144.75, 149.88, 155.12, 160.12, 165.38 and 170.25**. It climbs by about 5 a quarter, as made. The first two and last two quarters have no full year around them, so they get no trend value.

For quarter 3: (0.5 times 117 + 104 + 100 + 131 + 0.5 times 133) / 4 = **115**.

### The season

Sales minus trend, for quarters 3 to 14: -15, 11.25, 8, -3.75, -14.88, 8.88, 11.25, -4.88, -17.12, 11.88, 9.62 and -4.25.

Averaging by quarter of the year: **9.625, -4.292, -15.667 and 10.667**. They add up to 0.333, so take 0.083 off each:

**Season: 9.542, -4.375, -15.75 and 10.583.** Close to the true +10, -5, -15 and +10. statsmodels gives exactly these.

### The remainder

For quarters 3 to 14: 0.75, 0.67, -1.54, 0.62, 0.88, -1.71, 1.71, -0.5, -1.38, 1.29, 0.08 and 0.12. Small: the trend and season explain nearly everything.

### Multiplicative

Now take sales = (100 + 5 t) times (1 + season / 100):

- Year 1: 115.5, 104.5, 97.75, 132
- Year 4: 181.5, 161.5, 148.75, 198

The quarter 1 boost is **10.5** above the trend in year 1, but **16.5** in year 4. The swing grows with the level. The multiplicative decomposition finds seasonal factors of **1.102, 0.952, 0.849 and 1.098**: quarter 1 is about 10 percent above trend, every year.

## The code

```python
detr = [None if c is None else y - c for y, c in zip(Y, cma)]
raw = [sum(detr[i] for i in range(q, 16, 4) if detr[i] is not None) / sum(detr[i] is not None for i in range(q, 16, 4)) for q in range(4)]
adj = [v - sum(raw) / 4 for v in raw]
rem = [None if c is None else r(y - c - adj[i % 4], 2) for i, (y, c) in enumerate(zip(Y, cma))]
```

`cma` is the centred moving average, shown under "The most important line". With statsmodels: `seasonal_decompose(y, period=4, model="additive")` or `model="multiplicative"`. A more flexible method is STL, `statsmodels.tsa.seasonal.STL`.

## What the sighted picture shows

Four stacked line charts sharing one time axis: the data at the top, then the smooth trend, then the repeating seasonal wave, then the noise as a flat, wobbly line near zero.

## When it goes wrong

- **Wrong period.** Using 3 instead of 4 leaves the season mixed into the trend.
- **Additive on growing swings.** The season looks wrong at both ends. Use multiplicative, or take the log first.
- **Ends are missing.** Centred averages lose half a year at each end.
- **Changing seasons.** Classical decomposition assumes the season never changes. STL allows it to drift.

## The most important line

```python
cma = [None, None] + [(0.5 * Y[i - 2] + Y[i - 1] + Y[i] + Y[i + 1] + 0.5 * Y[i + 2]) / 4 for i in range(2, 14)] + [None, None]
```

Average one full year, and the season cancels out.

## Mental model to keep

### As a picture

A person walking up a long gentle slope while bouncing on every step. The slope is the trend, the bounce is the season, and the small stumbles are noise. Measure the average height over one full bounce, and you see only the slope.

### As a rule, without a picture

Trend: centred moving average over one period. Season: average of value minus trend for each position in the period, shifted to sum to 0. Remainder: what is left. Multiplicative when swings grow with the level.

## If you get confused, explore it by touch

Stack coins for each quarter's sales, one coin per 10. Feel the pattern of tall, short, shortest, tallest repeating every four stacks, while all stacks slowly grow taller.

## Check yourself

1. Values 10, 20, 30, 40, 50 with a period of 4. What is the centred moving average at the middle value?
2. A trend of 200 and a seasonal factor of 1.1. What is the multiplicative value, ignoring noise?
3. Why must the seasonal parts add up to 0 in the additive model?

### Answers

1. (5 + 20 + 30 + 40 + 25) / 4 = 30.
2. 220.
3. Otherwise part of the level would be counted as season.

## Try next

- [Simple forecasts](02-simple-forecasts.md)
