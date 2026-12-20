# Checking a linear regression

- **Category**: Regression models
- **Graphs used**: residual plots, given as lists. x is the input or the prediction, and y is what was left over.
- **Prerequisites**: [Multiple linear regression](02-multiple-linear-regression.md)
- **Code file**: [03-checking-a-linear-regression.py](../code/06-regression-models/03-checking-a-linear-regression.py)

## The idea in plain words

The computer will always give you a line, even when a line makes no sense. A high R squared does not prove that the model is right.

A sighted analyst looks at a few plots of the **residuals**, the parts that the model could not explain. If the model is good, nothing is left in them but noise. If you find a pattern there, the model has missed something. All of these plots can be replaced by short lists and numbers, and here is how.

## The example we will use

- **A curve:** x = 1, 2, 3, 4, 5 with y = 1, 4, 9, 16, 25.
- **A far point:** x = 1, 2, 3, 4, 10 with y = 2, 4, 5, 8, 12.
- **The four auto rides** from simple linear regression.

## The equation, piece by piece

### Residual

```
residual_i = y_i - y_pred_i
```

**Read aloud:** "the residual is real minus predicted." This is the usual direction for this word. Positive means that the point is above the line.

### Leverage: how unusual is the x of a point?

```
h_i = 1/n + (x_i - mean_x)^2 / sum of (x_j - mean_x)^2
```

Between 0 and 1. A point far from the average x has a long arm, like a person at the end of a seesaw.

### Cook's distance: how much does one point change the whole model?

```
D_i = residual_i^2 * h_i / (k * s^2 * (1 - h_i)^2)
```

k is the number of weights, here 2, and s^2 is the variance of the residuals. Values above about 1 deserve a look.

### VIF: does one input repeat the others?

```
VIF = 1 / (1 - R2 of this input, predicted from the others)
```

The name is "variance inflation factor".

## The derivation

Where does the VIF come from?

1. The uncertainty of one weight depends on how much its input varies **by itself**, with the other inputs held still.
2. Predict this input from the others. The share that they explain is R2. What remains its own is `1 - R2`.
3. The variance of the weight is divided by this remaining part. If only a tenth of the variation is its own, the variance becomes ten times as large.
4. So the factor is **`1 / (1 - R2)`**.

With R2 of 0, 0.5, 0.8, 0.9 and 0.99, the VIF is 1, 2, 5, 10 and 100. Many people begin to worry at 5 or 10.

## Walkthrough with numbers

### Check 1: is the relation really straight?

Fit a line to the curve. It is `y = 6x - 7`, with an R squared of **0.963**. That sounds excellent.

Now the residuals, from left to right: **2, -1, -2, -1, 2**.

Read the signs: plus, minus, minus, minus, plus. They are high, low, high. If only noise were left, plus and minus would be mixed without order. Here the leftovers form a valley, so the truth is bent and the line is not.

**The rule:** write the residuals in order of x and look at the signs. Long runs of the same sign mean that something was missed.

### Check 2: are neighbours connected?

If the data come in order of time, one error may follow from the one before. The Durbin-Watson number tests this:

- Differences between neighbours, squared and added: 20.
- Residuals, squared and added: 14.
- 20 divided by 14 = **1.43**.

Near 2 means no connection. Towards 0, neighbours are alike. Towards 4, they keep changing sides.

### Check 3: is the spread the same everywhere?

Cut the data into a lower and an upper half by predicted value, and compare the spread of the residuals in both. If the upper half is, say, 4 times as spread out, the model is much less sure for large values than it claims. Sighted people call this shape a **funnel**. The formal name is heteroscedasticity. Taking the log of y often cures it.

### Check 4: are the residuals roughly normal?

This matters for p-values and ranges, less for the predictions themselves. Use skewness and kurtosis, or a Shapiro-Wilk test. The plot that sighted people use is the Q-Q plot. It compares the sorted residuals with the values expected from a normal curve.

### Check 5: does one point rule everything?

Take the far point data. The leverages are **0.38, 0.28, 0.22, 0.20, 0.92**. They always add up to the number of weights, 2. The last point alone has almost half of it.

- The line with all points: slope 1.06, intercept 1.96.
- The line without the last: slope **1.9**, intercept 0.

One point has nearly halved the slope. And look at the residuals: -1.02, -0.08, -0.14, 1.8, **-0.56**. The guilty point has a small one! It has pulled the line towards itself. Measured from the line of the other four, it would be 7 below.

So residuals alone do not find such a point. Cook's distance does: 0.33, 0, 0, 0.33, **14.64**.

That does not mean that the point is wrong. It means that your conclusion rests on it. Check it, and report the result with and without it.

### Check 6: how sure are the weights?

For the four auto rides:

- Slope: **15**
- Standard error: **3.873**. If we repeated the study with new rides, the slope would typically differ by about this much.
- t: 15 divided by 3.873 = **3.873**. The slope is almost 4 standard errors away from 0.
- p-value: **0.061**. If the true slope were 0, we would see something this extreme in about 6 of 100 studies.
- 95 percent range for the slope: from **-1.7 to 31.7**.

Four rides are very few, so the range is enormous. This is how to read the summary table of statsmodels. Each row is one input, and the columns are: the weight, its standard error, t, the p-value, and the two ends of the range.

### The assumptions, together

1. The relation is straight, in the weights.
2. The errors are independent of each other.
3. The errors have the same spread everywhere.
4. The errors are roughly normal, for tests and ranges.
5. No input can be calculated from the others.

## The code

```python
import math


def line(xs, ys):
    n = len(xs)
    mx, my = sum(xs) / n, sum(ys) / n
    m = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum((x - mx) ** 2 for x in xs)
    return m, my - m * mx


def residuals(xs, ys):
    m, c = line(xs, ys)
    return [y - (m * x + c) for x, y in zip(xs, ys)]


def leverage(xs):
    n = len(xs)
    mean = sum(xs) / n
    spread = sum((x - mean) ** 2 for x in xs)
    return [1 / n + (x - mean) ** 2 / spread for x in xs]


def cooks_distance(xs, ys):
    res, lev = residuals(xs, ys), leverage(xs)
    s2 = sum(e * e for e in res) / (len(xs) - 2)
    return [e * e * h / (2 * s2 * (1 - h) ** 2) for e, h in zip(res, lev)]


def slope_report(xs, ys):
    """Slope, its standard error, and t."""
    n = len(xs)
    m, _ = line(xs, ys)
    s2 = sum(e * e for e in residuals(xs, ys)) / (n - 2)
    mean = sum(xs) / n
    error = math.sqrt(s2 / sum((x - mean) ** 2 for x in xs))
    return m, error, m / error


def vif(r_squared):
    return 1 / (1 - r_squared)
```

statsmodels does all of this: `OLS(y, X).fit().summary()`, `OLSInfluence`, and `variance_inflation_factor`.

## What the sighted picture shows

- **Residual plot:** dots around a level line at 0. Good: a shapeless cloud. Bad: a banana (a missed curve) or a funnel (unequal spread).
- **Q-Q plot:** dots along a rising diagonal. If the ends bend away, the tails are too heavy.
- **Leverage plot:** one dot far out on the right, away from all others.

## When it goes wrong

- **Trusting R squared.** The curve had 0.963 with a wrong model.
- **Deleting every outlier.** An outlier can be the most interesting case in the data. Find out what happened first.
- **A high VIF, and only predictions are needed.** Then it may not matter. It spoils the meaning of the single weights, not the sum of them.
- **A p-value taken as the size of an effect.** With enough data, a tiny and useless effect also gets a tiny p-value.

## The most important line

```python
return [y - (m * x + c) for x, y in zip(xs, ys)]
```

The leftovers. All the checks in this file are questions about this list.

## Mental model to keep

### As a picture

You have strained tea through a sieve, and now you feel what remains in it. Only fine dust means that the sieve did its work. If you find a whole ginger root, you know exactly what was missed. And leverage is the person at the far end of a seesaw: even a light one decides how the board stands.

### As a rule, without a picture

Order the residuals by x and read the signs. Runs mean a missed shape. Compare the spread in both halves. Find points with a large Cook's distance. Check the VIF of every input. Only then read the weights.

## If you get confused, explore it by touch

Balance a ruler on your finger with a coin on it, close to the finger. Move the coin to the end of the ruler: the same coin now tips it over. Leverage is distance from the middle, not weight.

## Check yourself

1. An input can be predicted from the others with an R squared of 0.75. What is its VIF?
2. The residuals in order of x are: plus, plus, plus, minus, minus, minus, plus, plus, plus. What do you suspect?
3. A point has a tiny residual. Can it still be dangerous?

### Answers

1. 1 divided by 0.25 = 4.
2. A curve that the straight model has missed.
3. Yes. With high leverage, it may have pulled the line to itself.

## Try next

- [Polynomial regression](04-polynomial-regression.md), which repairs the missed curve
