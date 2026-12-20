# Poisson regression

- **Category**: Regression models
- **Graphs used**: one. x is the number of advertising boards, and y is the number of calls.
- **Prerequisites**: [Generalised linear models](13-generalised-linear-models.md), [Count losses](../03-loss-and-cost-functions/11-count-losses.md)
- **Code file**: [14-poisson-regression.py](../code/06-regression-models/14-poisson-regression.py)

## The idea in plain words

How many calls will come, how many accidents will happen, how many goals will be scored? These are **counts**. They are never negative. And when the mean is large, they also scatter more.

Poisson regression is made for them. It predicts the mean count, and each unit of x **multiplies** this mean by a fixed factor, where linear regression would add a fixed amount.

## The example we will use

A repair shop puts up advertising boards and counts the calls per day:

- 0 boards: 1 call
- 1 board: 3 calls
- 2 boards: 2 calls
- 3 boards: 7 calls
- 4 boards: 9 calls

## The equation, piece by piece

```
mean = e^(w * x + b)
```

**Read aloud:** "the mean equals e to the power w times x plus b."

The same thing, seen from the other side: `log(mean) = w*x + b`. So the **log** of the mean lies on a straight line.

- **b** = 0.237. With no boards, the mean is e^0.237 = **1.27** calls.
- **w** = 0.502. Each board multiplies the mean by e^0.502 = **1.65**.

e^w is called the **rate ratio**. 1 means no effect. Above 1 means more, and below 1 means fewer. 1.65 is read as "65 percent more for each board".

LaTeX: `\log \mu = w x + b`

## The graph, step by step

x is the number of boards, and y is the mean number of calls.

- (0, 1.27)
- (1, 2.09)
- (2, 3.46)
- (3, 5.72)
- (4, 9.45)

It rises more and more steeply. The changes are 0.83, 1.37, 2.26 and 3.73, and each mean is 1.65 times the one before. It is the exponential shape, and it stays above the x axis everywhere.

## How it learns

The cost for each day is `mean - y * log(mean)`, as in [Count losses](../03-loss-and-cost-functions/11-count-losses.md). The gradients:

```
gradient for w = average of (mean_i - y_i) * x_i
gradient for b = average of (mean_i - y_i)
```

## The derivation

1. The loss for one day, with the score z: `e^z - y*z`.
2. Its slope for z: `e^z - y`, which is `mean - y`.
3. The slope of z for w is x, and for b it is 1.
4. Chain rule: **`(mean - y) * x`** and **`mean - y`**.

One nice result follows. At the best weights the gradient for b is 0. So the sum of the predicted means equals the sum of the real counts. Here both are **22**.

### Why does one more x multiply?

`e^(w*(x + 1) + b) = e^(w*x + b) * e^w`. Adding in the exponent is multiplying outside.

## Walkthrough with numbers

### The first step

Start with w = 0, b = 0, and a rate of 0.02.

1. Every mean is e^0 = 1.
2. The errors, mean minus real: 0, -2, -1, -6, -8.
3. Gradient for w: (0 - 2 - 2 - 18 - 32) / 5 = **-10.8**.
4. Gradient for b: -17 / 5 = **-3.4**.
5. New w: **0.216**. New b: **0.068**.

After many steps: w = 0.502 and b = 0.237.

### Compared with a straight line

Least squares gives 2 calls per board, plus 0.4.

- At 4 boards: 8.4. Poisson says 9.45.
- At 6 boards: 12.4. Poisson says **25.8**.
- If the line is followed to the left, to x = -1, it gives **-1.6** calls. That is impossible. Poisson can never be negative.

Neither has seen 6 boards, so both are guesses there. The exponential one grows very fast, so be careful with predictions outside the data.

### Different lengths of time: the offset

Shop A had 12 calls in 4 days, and shop B 10 calls in 2 days. B has fewer calls, but the higher **rate**: 5 per day against 3.

Tell the model how long each one was observed:

```
log(mean) = w*x + b + log(days)
```

`log(days)` is called the **offset**. It is added with a fixed weight of 1 and is not learned. For A with a rate of 3: e^(log(4) + log(3)) = 12. Use offsets for days, for numbers of inhabitants, for kilometres driven.

### How good is it?

- Deviance of our model: **1.423**
- Deviance of a model that always predicts the average: **10.966**
- So the boards explain about **87 percent** of it.

### The most important test

Poisson believes that the variance equals the mean. Check it: for each day take the squared error divided by the mean, add them up, and divide by the number of days minus the number of weights. Here it is **0.46**.

- Near 1: fine.
- Far above 1, such as 3 or 5: the counts scatter more than Poisson allows. This is **overdispersion**. The weights may still be useful, but their standard errors are too small, and you will believe in effects that do not exist.
- Below 1, as here: less scatter than expected. With only five days, it may be chance.

## The code

```python
import math


def mean_count(x, w, b):
    return math.exp(w * x + b)


def cost(w, b):
    return sum(mean_count(x, w, b) - y * (w * x + b) for x, y in zip(BOARDS, CALLS)) / len(CALLS)


def gradient(w, b):
    errors = [mean_count(x, w, b) - y for x, y in zip(BOARDS, CALLS)]
    n = len(CALLS)
    return sum(e * x for e, x in zip(errors, BOARDS)) / n, sum(errors) / n


def fit(rate=0.02, steps=50000):
    w, b = 0.0, 0.0
    for _ in range(steps):
        grad_w, grad_b = gradient(w, b)
        w = w - rate * grad_w
        b = b - rate * grad_b
    return w, b
```

In Python: `GLM` with the Poisson family in statsmodels, and `PoissonRegressor` in scikit-learn. The second one has a penalty by default. Set `alpha=0` to switch it off.

## What the sighted picture shows

Dots that rise from left to right, and a curve that bends upward through them. Often small bar graphs are drawn standing at each x: narrow and low on the left, and wider on the right, because larger means scatter more.

## When it goes wrong

- **Overdispersion.** The most common problem. Use the negative binomial.
- **Too many zeros.** Use a zero-inflated model.
- **The offset is forgotten**, and large towns seem dangerous only because more people live there.
- **w is read as an added amount.** 0.502 is not "half a call more". It is a factor of 1.65.

## The most important line

```python
return math.exp(w * x + b)
```

Always positive, and every step of x multiplies.

## Mental model to keep

### As a picture

Rumours. One person tells the news. With each market day, every person who knows it brings in a fixed share of new ones. The number does not grow by a fixed amount. It is multiplied. And it can never be less than nobody.

### As a rule, without a picture

The log of the mean is a line. One more x multiplies the mean by e^w. Gradient: mean minus real, times the input. Check that the variance is near the mean.

## If you get confused, explore it by touch

Put 2 beans in the first cup. For each next cup, take one and a half times as many as before, rounded up: 3, then 5, then 8, then 12. Lift each cup. The weight grows slowly at first and then quickly.

## Check yourself

1. w is 0.1. By which factor does one more unit of x change the mean?
2. w is 0.7. About what does one more unit do?
3. Region A had 50 accidents among 1 million people, and region B had 20 among 200000. How do you compare them in the model?

### Answers

1. e^0.1 = 1.105, about 10.5 percent more.
2. e^0.7 is about 2.01. It doubles the mean.
3. With the log of the number of inhabitants as an offset. B has the higher rate.

## Try next

- [Negative binomial and zero-inflated regression](15-negative-binomial-and-zero-inflated-regression.md)
