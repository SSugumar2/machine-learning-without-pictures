# Robust and quantile regression

- **Category**: Regression models
- **Graphs used**: lines, given by coordinates. x is the distance in km, and y is the fare or the minutes.
- **Prerequisites**: [Simple linear regression](01-simple-linear-regression.md), [Absolute losses](../03-loss-and-cost-functions/03-absolute-losses.md), [In-between losses](../03-loss-and-cost-functions/04-in-between-losses.md)
- **Code file**: [08-robust-and-quantile-regression.py](../code/06-regression-models/08-robust-and-quantile-regression.py)

## The idea in plain words

One wrong number can ruin a least squares line. **Robust regression** is a group of methods that do not let a few bad points decide.

**Quantile regression** answers another kind of question. Not "what is the average delivery time?" but "what time will 9 out of 10 deliveries keep?" It draws a line for any share you want.

Types in this file:

- **Huber regression:** points far from the line get a smaller vote.
- **RANSAC:** try many lines, and keep the one with the most friends.
- **Theil-Sen:** the median of all slopes between two points.
- **Quantile lines**, including the median line.

## The example we will use

**Robust:** six rides. The last fare was typed wrong, 220 in place of 120.

- 1 km: 46
- 2 km: 59
- 3 km: 76
- 4 km: 89
- 5 km: 106
- 6 km: **220**

**Quantile:** twelve deliveries, three at each distance, in minutes.

- 1 km: 14, 15, 17
- 2 km: 18, 20, 24
- 3 km: 22, 25, 31
- 4 km: 26, 30, 38

## The equation, piece by piece

### Huber, as a weighted line

```
vote_i = 1               if |error_i| <= limit
vote_i = limit / |error_i|   otherwise
```

Fit a line with these votes, calculate the errors again, set new votes, and repeat. This is called iteratively reweighted least squares.

### RANSAC

The name stands for "random sample consensus".

1. Choose two points by chance, and draw the line through them.
2. Count the points near this line. They are called **inliers**.
3. Repeat many times, and keep the line with the most inliers.
4. Fit an ordinary line to these inliers only.

### Quantile line

Make the sum of the pinball losses as small as possible: each minute above the line costs q, and each minute below it costs 1 - q.

## The derivation

Why is Huber the same as giving votes?

1. The gradient of least squares for the slope is the sum of `error_i * x_i`. An error of 100 pulls 100 times as hard as an error of 1.
2. The gradient of the Huber loss uses the error itself up to the limit, and after that only `limit`, with the sign of the error.
3. Write this as `vote_i * error_i`. For a large error we need `vote * error = limit`, so `vote = limit / |error|`.
4. For a small error the vote is 1.
5. So the Huber gradient is the least squares gradient with votes. If the votes are known, the best line is a weighted least squares line.
6. The votes depend on the line and the line on the votes. So we go back and forth until both stop changing.

## Walkthrough with numbers

### The wrong fare

How to read this table: each row is one method, and the columns give the slope and the intercept it found. The first row says: least squares with all six rides gives a slope of 29.26 and an intercept of -3.07.

| method | slope | intercept |
|---|---|---|
| least squares, all six | 29.26 | -3.07 |
| least squares without the wrong one | 15.00 | 30.20 |
| Huber, limit 5 | 16.50 | 26.70 |
| RANSAC | 15.00 | 30.20 |
| median line | 15.00 | 31.00 |

The true meter is 15 per km and 30 to start.

- **Least squares** has almost doubled the slope because of one point.
- **Huber** is much better, but still pulled a little. The votes are 1 for the first five rides and **0.053** for the last. It is small, but not 0, and the point stands at the end, where it has a long arm.
- **RANSAC** found five friends, rides 1 to 5, and threw out the sixth completely.
- **Theil-Sen** takes the slopes of all 15 pairs and their median: **15.67**. Only 5 of the 15 pairs contain the wrong ride.

### The delivery times

The three quantile lines:

- q = 0.1: 4 minutes per km, plus 10
- q = 0.5: 5 minutes per km, plus 10
- q = 0.9: 7 minutes per km, plus 10

At 1 km they give 14, 15 and 17 minutes. At 4 km they give 26, 30 and 38.

So the three lines start together and **open like a fan**. The spread grows with the distance: 3 minutes at 1 km, and 12 at 4 km. A single average line would hide this completely.

Now you can tell a customer at 4 km: "usually about 30 minutes, and almost always within 38".

## The code

```python
def weighted_line(xs, ys, w):
    total = sum(w)
    mx = sum(a * x for a, x in zip(w, xs)) / total
    my = sum(a * y for a, y in zip(w, ys)) / total
    m = sum(a * (x - mx) * (y - my) for a, x, y in zip(w, xs, ys)) / sum(a * (x - mx) ** 2 for a, x in zip(w, xs))
    return m, my - m * mx


def huber_line(xs, ys, limit, rounds=500):
    weights = [1.0] * len(xs)
    for _ in range(rounds):
        m, c = weighted_line(xs, ys, weights)
        errors = [abs(y - m * x - c) for x, y in zip(xs, ys)]
        weights = [1.0 if e <= limit else limit / e for e in errors]
    return m, c, weights


def ransac_line(xs, ys, near):
    best = []
    for i, j in combinations(range(len(xs)), 2):
        m = (ys[j] - ys[i]) / (xs[j] - xs[i])
        c = ys[i] - m * xs[i]
        friends = [k for k in range(len(xs)) if abs(ys[k] - m * xs[k] - c) <= near]
        if len(friends) > len(best):
            best = friends
    m, c = weighted_line([xs[k] for k in best], [ys[k] for k in best], [1] * len(best))
    return m, c, best


def theil_sen_slope(xs, ys):
    slopes = sorted((ys[j] - ys[i]) / (xs[j] - xs[i]) for i, j in combinations(range(len(xs)), 2))
    k = len(slopes)
    return (slopes[(k - 1) // 2] + slopes[k // 2]) / 2


def quantile_line(xs, ys, level):
    """A best quantile line passes through two of the points, so try every pair."""
    best = None
    for i, j in combinations(range(len(xs)), 2):
        if xs[i] == xs[j]:
            continue
        m = (ys[j] - ys[i]) / (xs[j] - xs[i])
        c = ys[i] - m * xs[i]
        total = sum(max(level * (y - m * x - c), (level - 1) * (y - m * x - c)) for x, y in zip(xs, ys))
        if best is None or total < best[0] - 1e-9:
            best = (total, m, c)
    return best[1], best[2]
```

Our `ransac_line` tries every pair, because there are only 15. With many points, real programs try random pairs. Our `quantile_line` uses the fact that a best line passes through two of the points. Libraries use a faster method: `QuantileRegressor` in scikit-learn and `QuantReg` in statsmodels. scikit-learn also has `HuberRegressor`, `RANSACRegressor` and `TheilSenRegressor`.

Sometimes more than one quantile line is equally good, and two programs may then return different ones with the same total cost.

## What the sighted picture shows

Dots along a rising line, and one dot high above the others on the right. The least squares line is tilted upward towards it, and misses the rest. The robust lines pass through the good dots and ignore the lonely one. For the deliveries, three lines spread out from the left like an open fan, with most dots between the outer two.

## When it goes wrong

- **Outliers in x.** Huber looks only at the error in y. A point with an extreme x and high leverage can still fool it. RANSAC and Theil-Sen are safer there.
- **The "outliers" are a second group.** If a third of the rides are at night with another price, they are not mistakes. Add the time of day as an input.
- **RANSAC with a badly chosen distance.** Too small, and good points are thrown out. Too large, and bad ones come in. Choose it from the usual noise.
- **Quantile lines that cross.** Each line is fitted alone, so outside the data the 0.9 line may come to lie below the 0.5 line. That makes no sense. Do not use them there.

## The most important line

```python
weights = [1.0 if e <= limit else limit / e for e in errors]
```

Everyone may vote, but whoever shouts from far away counts less.

## Mental model to keep

### As a picture

A group decides where to meet. Least squares gives more influence to those who live further away, so one person in another city moves the meeting place out of town. Huber lets the far person speak, but quietly. RANSAC looks for the place that suits the most people and forgets the rest. Theil-Sen asks every pair and takes the middle answer.

### As a rule, without a picture

A few bad points: Huber. Many bad points: RANSAC. A simple method without settings: Theil-Sen. A promise for a share of cases: quantile regression.

## If you get confused, explore it by touch

Fasten rubber bands from five nails in a row to a stick, and one more from a nail far away. The far band turns the stick. Now replace that band with a thin thread that tears when it is pulled too hard. The stick goes back to the five. That is RANSAC.

## Check yourself

1. The Huber limit is 5 and an error is 50. What is the vote?
2. Which quantile line lies above 9 out of 10 points, roughly?
3. The lines for q = 0.1 and q = 0.9 are parallel. What does this say about the spread?

### Answers

1. 5 divided by 50 = 0.1.
2. The one with q = 0.9.
3. It is the same at every x.

## Try next

- [Bayesian linear regression](09-bayesian-linear-regression.md)
