# Scaling

- **Category**: Data preparation
- **Graphs used**: none.
- **Prerequisites**: [Vectors](../00-foundations/10-vectors.md), [Describing data with numbers](../00-foundations/14-describing-data-with-numbers.md)
- **Code file**: [04-scaling.py](../code/01-data-preparation/04-scaling.py)

## The idea in plain words

One column holds distances from 1 to 10 km. Another holds incomes from 20000 to 50000 rupees. To a method that measures distance between rows, a difference of 1 rupee looks as big as a difference of 1 km. So the income decides everything, only because its numbers are large.

Scaling brings every column to a **comparable size**. It changes the unit, not the information.

Methods that need it: nearest neighbours, k-means, support vector machines, PCA, ridge and lasso, and anything trained by gradient descent. Trees do not.

## The example we will use

Five people:

- Person 1: 1 km, income 20000
- Person 2: 2 km, income 35000
- Person 3: 3 km, income 30000
- Person 4: 4 km, income 50000
- Person 5: 10 km, income 40000

## The equation, piece by piece

```
min-max:     (x - min) / (max - min)
standard:    (x - mean) / standard deviation
robust:      (x - median) / IQR
max-abs:     x / largest size
unit length: row / length of the row
```

- **Min-max** puts every value between 0 and 1.
- **Standard** gives the column a mean of 0 and a standard deviation of 1. These are z-scores.
- **Robust** is like standard, but with the median and the interquartile range, so outliers pull less.
- **Max-abs** keeps 0 at 0 and puts every value between -1 and 1. It keeps zeros, which matters for data that are mostly zeros.
- **Unit length** works on a **row**, not a column. It makes each row a vector of length 1, so that only its direction counts.

## The derivation

Why does standard scaling give a mean of 0 and a standard deviation of 1?

1. Subtract the mean from every value. The new mean is the old mean minus the mean: **0**.
2. Subtracting a number does not change the distances between values, so the spread is unchanged.
3. Divide every value by the standard deviation s. Every distance from the mean becomes s times smaller.
4. The variance is an average of squared distances, so it becomes s^2 times smaller: s^2 / s^2 = **1**.

Why does min-max give values from 0 to 1? The smallest value gives (min - min) / range = 0, and the largest gives (max - min) / range = 1. Everything else lies between.

## Walkthrough with numbers

### Before scaling

The straight-line distance from person 1 to person 2 is **15000**. From person 1 to person 5 it is **20000**. The km hardly matter: person 5 is 9 km further away, but the 15000 rupees decide almost everything.

### Min-max

- km: 0, 0.111, 0.222, 0.333, **1**
- income: 0, 0.5, 0.333, 1, 0.667

Now the distance from person 1 to 2 is **0.512**, and to 5 it is **1.202**. Both columns take part.

### Standard

- km: mean 4, standard deviation 3.162
- scaled km: -0.95, -0.63, -0.32, 0, **1.9**

### Robust

- km: median 3, IQR 2
- scaled km: -1, -0.5, 0, 0.5, **3.5**

The robust version shows clearly that 10 km is unusual. In min-max, that one large value squeezed the other four into the range from 0 to 0.333.

### Max-abs and unit length

- Max-abs of -4, 2, 8: **-0.5, 0.25, 1**
- Unit length of the row (3, 4): **(0.6, 0.8)**. Of (1, 1): (0.707, 0.707).

### Learn on the training data only

Learn the scaling from the training rows, and apply the same numbers to new rows. Training km 1, 2, 3, 4 have mean 2.5 and standard deviation 1.118. A new person with 10 km becomes (10 - 2.5) / 1.118 = **6.71**. A large number, which correctly says "this is far outside what we have seen".

If you learned the mean from all five rows, it would be 4. The training rows would then contain information about the new row. This is called **leakage**, and it makes test scores too good.

## The code

```python
import math


def min_max(v):
    lo, hi = min(v), max(v)
    return [(a - lo) / (hi - lo) for a in v]


def standard(v):
    m = sum(v) / len(v)
    sd = math.sqrt(sum((a - m) ** 2 for a in v) / len(v))
    return [(a - m) / sd for a in v]


def robust(v):
    s = sorted(v)
    q = lambda p: s[int((len(s) - 1) * p)] + ((len(s) - 1) * p % 1) * (s[min(int((len(s) - 1) * p) + 1, len(s) - 1)] - s[int((len(s) - 1) * p)])
    return [(a - q(0.5)) / (q(0.75) - q(0.25)) for a in v]


def max_abs(v):
    top = max(abs(a) for a in v)
    return [a / top for a in v]


def unit_length(row):
    size = math.sqrt(sum(a * a for a in row))
    return [a / size for a in row]
```

With scikit-learn: `MinMaxScaler`, `StandardScaler`, `RobustScaler`, `MaxAbsScaler` and `Normalizer`. Use `fit` on the training data, then `transform` on both. A `Pipeline` does this for you inside cross-validation.

## What the sighted picture shows

A scatter plot that is very wide and very flat, because one axis runs to 50000 and the other to 10. After scaling, the same points fill a square. Nothing has moved relative to its neighbours along each axis; only the axes were stretched.

## When it goes wrong

- **Scaling before splitting.** Leakage, as shown above.
- **Min-max with outliers.** One extreme value squeezes all the others together. Use robust scaling.
- **Scaling the one-hot columns.** They are already 0 and 1. Scaling them can make the model harder to read.
- **Forgetting to undo it.** If you scaled the target, turn the predictions back into rupees before reporting them.

## The most important line

```python
return [(a - m) / sd for a in v]
```

Measure every column in "how many usual distances from its own middle".

## Mental model to keep

### As a picture

A sports team picks players by speed and weight. Speed is measured in seconds, and weight in grams. Without scaling, the coach only hears the grams. Scaling is like giving each measurement a score out of 10, so that both are heard at the same loudness.

### As a rule, without a picture

Min-max: 0 to 1. Standard: mean 0, spread 1. Robust: median 0, IQR 1. Max-abs: keeps zeros. Unit length: per row. Learn on training rows, apply to all.

## If you get confused, explore it by touch

Lay a 30 cm ruler and a 15 cm ruler side by side. Mark the middle of each. Saying "a quarter of the way along" now means the same place on both rulers, even though the lengths differ. That is min-max scaling.

## Check yourself

1. Min-max scale 10, 20 and 30.
2. A value is below the mean. Is its standard score positive or negative?
3. Which methods do not need scaling at all?

### Answers

1. 0, 0.5 and 1.
2. Negative.
3. Decision trees and the ensembles built from them.

## Try next

- [Turning categories into numbers](05-turning-categories-into-numbers.md)
