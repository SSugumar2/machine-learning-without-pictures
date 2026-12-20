# Regression tree

- **Category**: Trees and ensembles
- **Graphs used**: one. x is the size of a flat, and y the price.
- **Prerequisites**: [Decision tree for classification](02-decision-tree-for-classification.md), [Squared losses](../03-loss-and-cost-functions/02-squared-losses.md)
- **Code file**: [03-regression-tree.py](../code/08-trees-and-ensembles/03-regression-tree.py)

## The idea in plain words

A regression tree predicts a number. Its leaves hold the **mean** of the training values that reach them. Questions are chosen to make the squared error after the split as small as possible.

The result is a prediction made of **flat steps**: the same value over a whole range of inputs, then a jump to another value.

## The example we will use

Eight flats, with their sizes and prices:

- Sizes: 1, 2, 3, 4, 5, 6, 7, 8
- Prices: 5, 6, 5, 7, 15, 16, 14, 15

Small flats cost about 5 to 7, large ones about 14 to 16.

## The equation, piece by piece

```
leaf value = mean of the y values in the leaf
SSE        = sum of (y - leaf value)^2
best cut   = the cut that makes SSE(left) + SSE(right) smallest
```

- **SSE** is the sum of squared errors.

## The graph, step by step

The finished tree with two levels predicts:

1. From the smallest size up to 3.5: **5.333**.
2. From 3.5 to 4.5: **7**.
3. From 4.5 to 6.5: **15.5**.
4. Above 6.5: **14.5**.

Shape in one sentence: a flat step near 5, a short step up to 7, a big jump to 15.5, and a small step down to 14.5. Nothing is ever diagonal. Before size 1 and after size 8, the outer steps simply continue.

## The derivation

Why the mean is the right leaf value:

1. A leaf gives one number c to all its examples. Its error is the sum of (y - c)^2.
2. The slope with respect to c is -2 times the sum of (y - c).
3. Setting it to zero: the sum of y equals n times c, so **c is the mean**.

Making SSE after the cut as small as possible is the same as making the variance drop as large as possible, as in [How a split is chosen](01-how-a-split-is-chosen.md).

## Walkthrough with numbers

### The first question

All eight prices have a mean of **10.375** and an SSE of **175.875**.

Try each cut. The SSE after each, from 1.5 up to 7.5: 142.857, 112.5, 53.867, **4.75**, 73.2, 130.5 and 151.429.

The best cut is at **4.5**, with an SSE of 4.75. The left leaf has a mean of **5.75**, the right **15**.

In variance per flat: from 21.984 down to 0.594, a drop of **21.391**.

### The second level

- Inside the left part (sizes 1 to 4), the best cut is **3.5**, leaving an SSE of 0.667.
- Inside the right part (sizes 5 to 8), the best cut is **6.5**, leaving an SSE of 1.

### The tree

**Node 1**, all 8 flats, asks: is the size at most 4.5?

- Yes: **node 2**, sizes 1 to 4. It asks: is the size at most 3.5?
  - Yes: **node 3**, a leaf: **5.333**, from prices 5, 6 and 5.
  - No: **node 4**, a leaf: **7**, from size 4 alone.
- No: **node 5**, sizes 5 to 8. It asks: is the size at most 6.5?
  - Yes: **node 6**, a leaf: **15.5**.
  - No: **node 7**, a leaf: **14.5**.

The training SSE falls from 175.875 to 4.75 with one question, and to **1.667** with three.

### Predictions

- Size 0: 5.333. Size 3.9: 7. Size 4.6: 15.5. Size 100: 14.5.

A tree never predicts outside the range of its training values. A size of 100 gets the same price as a size of 8.

## The code

```python
def mean(v):
    return sum(v) / len(v)


def sse(v):
    m = mean(v)
    return sum((y - m) ** 2 for y in v)


def best_cut(xs, ys):
    """Try every cut between neighbouring x values; return (cut, sse after)."""
    pairs = sorted(zip(xs, ys))
    best = None
    for i in range(1, len(pairs)):
        cut = (pairs[i - 1][0] + pairs[i][0]) / 2
        left = [y for x, y in pairs if x <= cut]
        right = [y for x, y in pairs if x > cut]
        total = sse(left) + sse(right)
        if best is None or total < best[1] - 1e-12:
            best = (cut, total)
    return best
```

With scikit-learn: `DecisionTreeRegressor(max_depth=2)`. It finds the same cuts, 3.5, 4.5 and 6.5, and the same leaf values.

## What the sighted picture shows

The eight points, with the tree's prediction drawn as a staircase line: level stretches joined by vertical jumps at 3.5, 4.5 and 6.5.

## When it goes wrong

- **Too deep.** With one flat per leaf, the tree copies every price, noise included.
- **Trends.** A straight rising pattern becomes a staircase of many small steps.
- **Predicting outside the data.** A tree cannot continue a trend. It stays at the last step.
- **A leaf with one example.** Its value is that one price, however unusual.

## The most important line

```python
total = sse(left) + sse(right)
```

Every cut is judged by the error left on both sides.

## Mental model to keep

### As a picture

A staircase cut to follow a hillside. Each tread is level, at the average height of the ground beneath it. The tree decides where to put each step, so that the treads stay as close as possible to the ground.

### As a rule, without a picture

Leaf value = mean. Best cut = smallest total SSE after the cut. Repeat in each part. The prediction is flat steps and never goes beyond the training values.

## If you get confused, explore it by touch

Stack coins on a ruler at the eight sizes: 5 coins at 1, 6 at 2, and so on. Lay a flat card on the small stacks and another on the tall stacks. Each card rests at about the average height of its stacks.

## Check yourself

1. A leaf holds the values 10 and 20. What does it predict, and what is its SSE?
2. Can this tree predict a price of 20?
3. Why is the leaf value the mean, and not the median?

### Answers

1. 15, and an SSE of 50.
2. No. Its largest leaf value is 15.5.
3. The mean makes the squared error smallest. A median would fit an absolute error.

## Try next

- [Pruning](04-pruning.md)
