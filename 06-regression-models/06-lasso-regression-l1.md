# Lasso regression (L1)

- **Category**: Regression models
- **Graphs used**: one, as a list. x is the strength of the penalty, and y is the weight.
- **Prerequisites**: [Ridge regression (L2)](05-ridge-regression-l2.md), [Coordinate, subgradient, proximal and projected descent](../05-gradient-descent-and-optimisers/10-coordinate-subgradient-proximal-and-projected-descent.md)
- **Code file**: [06-lasso-regression-l1.py](../code/06-regression-models/06-lasso-regression-l1.py)

## The idea in plain words

Ridge makes weights small. Lasso can make them **exactly 0**. An input with weight 0 is out of the model. So lasso does two things at once: it fits, and it **chooses** which inputs are worth keeping.

Only one thing is different. The price of a weight is its **size**, and not its square.

## The example we will use

- **The four auto rides**, with one input.
- **The five rides with km and waiting** from [Multiple linear regression](02-multiple-linear-regression.md), with both inputs scaled to a spread of 1.

## The equation, piece by piece

```
objective = (1 / (2n)) * sum of (y_pred_i - y_i)^2 + lambda * sum of |w_j|
```

**Read aloud:** "one over two n, times the sum of the squared errors, plus lambda times the sum of the sizes of the weights."

- **|w_j|** is the size of the weight, without its sign.
- The factor `1/(2n)` is how scikit-learn writes it. The 2 cancels later, and it makes the formulas shorter. So a lambda here is not the same as a lambda in the ridge walkthrough.
- The intercept is again not punished.

LaTeX: `\frac{1}{2n} \sum_i (\hat{y}_i - y_i)^2 + \lambda \sum_j |w_j|`

## The graph, step by step

The four rides. x is lambda, and y is the slope.

- (0, 15)
- (5, 11)
- (10, 7)
- (15, 3)
- (18.75, 0)
- (25, 0)

It is a straight falling line that reaches the x axis at 18.75 and stays on it. Each unit of lambda takes away the same amount, 0.8.

Ridge, written with the same factors, goes 15, 3, 1.67, 1.15, 0.94, 0.71 at the same places. It falls quickly at first and then levels off. It never arrives at 0.

## The derivation

For one input, with x and y measured from their averages.

1. Two quantities are needed. The **pull** of the data: `(1/n) * sum of x_i*y_i`. For the rides this is 75 / 4 = **18.75**. The **size** of the input: `(1/n) * sum of x_i^2`, which is 5 / 4 = **1.25**.
2. The slope of the error part is `size * m - pull`.
3. The slope of the penalty is `lambda` if m is positive, and `-lambda` if m is negative.
4. For a positive m: `size * m - pull + lambda = 0`, so `m = (pull - lambda) / size`.
5. This makes sense only if the pull is larger than lambda.
6. For a negative m, in the same way: `m = (pull + lambda) / size`.
7. If the pull is between -lambda and lambda, neither is possible. The bottom of the valley is at the corner, **m = 0**.

Together, this is the soft threshold: **`m = soft_threshold(pull, lambda) / size`**.

Check with lambda = 5: (18.75 - 5) / 1.25 = **11**.

### Why ridge never reaches 0, and lasso does

Think of a weight that is already tiny, such as 0.01. The ridge penalty has the slope 2 times lambda times 0.01: almost nothing. It has no strength left to remove the weight. The lasso penalty has the slope lambda, just as strong as for a weight of 100. It pushes all the way to 0.

## Walkthrough with numbers

### Many inputs: one at a time

With several inputs, go round them in turn. For input j:

1. Take away from y what all the **other** inputs explain.
2. Calculate the pull of input j on what is left.
3. Set the weight to the soft threshold of the pull, divided by the size.
4. Go to the next input. Repeat until nothing changes.

This is coordinate descent.

### The path

Both inputs are scaled, so their sizes are 1 and their weights can be compared. The pulls are 13.42 for the km and 8.94 for the waiting.

How to read this table: each row is one strength of the penalty, and the columns give the two weights. The second row says: with lambda 4, the weight of km is 9.42 and the weight of waiting is 4.94.

| lambda | weight of km | weight of waiting |
|---|---|---|
| 0 | 13.42 | 8.94 |
| 4 | 9.42 | 4.94 |
| 8 | 5.42 | 0.94 |
| 8.95 | 4.47 | 0 |
| 12 | 1.42 | 0 |
| 14 | 0 | 0 |

The waiting time leaves the model first, at about 8.94, and the km last, at about 13.42. An input leaves when lambda is larger than its pull. The order of leaving shows which inputs matter more.

This simple picture, in which both weights lose the same amount, holds because the two inputs are not connected. If they are, a weight can even grow for a while when another one leaves.

### Choosing lambda

Use cross-validation, as for ridge. `LassoCV` tries many values. Many people then take a somewhat larger lambda than the best one, if the cost is nearly the same, because the model becomes simpler.

## The code

```python
def soft_threshold(value, amount):
    if value > amount:
        return value - amount
    if value < -amount:
        return value + amount
    return 0.0


def lasso(X, y, strength, rounds=200):
    """Coordinate descent. X and y are centred. Cost: squares / (2n) + strength * sizes."""
    n, k = len(X), len(X[0])
    w = [0.0] * k
    for _ in range(rounds):
        for j in range(k):
            # what is left for input j when the others have had their say
            left = [v - sum(w[i] * row[i] for i in range(k) if i != j) for row, v in zip(X, y)]
            pull = sum(row[j] * e for row, e in zip(X, left)) / n
            size = sum(row[j] ** 2 for row in X) / n
            w[j] = soft_threshold(pull, strength) / size
    return w
```

With scikit-learn: `Lasso(alpha=5)`.

## What the sighted picture shows

**The path plot:** lambda on the x axis, one line for each weight. The lines run down to 0, one after another, and stay there.

**The diamond picture:** the two weights on the two axes. The penalty is a square standing on its corner, with its corners on the axes. The oval rings of the errors grow until they touch it. They often touch it first at a **corner**, and at a corner one of the weights is exactly 0. With ridge there was a circle, and a circle has no corners.

## When it goes wrong

- **Unscaled inputs.** A weight in large units is cheap, and in small units expensive. Scale first.
- **Groups of similar inputs.** Lasso keeps one of them and drops the others, almost by chance. With slightly different data it may keep another one. Do not conclude that the dropped ones are unimportant. The elastic net is better here.
- **More inputs than examples.** Lasso can then keep at most as many inputs as there are examples.
- **The remaining weights are too small.** The penalty shrinks the good ones too. Some people use lasso only to choose, and then fit an ordinary regression on the chosen inputs.

## The most important line

```python
w[j] = soft_threshold(pull, strength) / size
```

If the data pull less than the penalty, the weight is exactly 0.

## Mental model to keep

### As a picture

You pack a suitcase, and the airline charges a fixed fee for every item, however small. A comb that is hardly ever used is not worth the fee, so you leave it at home. With ridge, the fee grows with the size of the item, so a comb costs almost nothing. You take everything, but only in travel size.

### As a rule, without a picture

Pull of the data minus lambda. If nothing remains, the weight is 0. Ridge shrinks by a share, lasso by a fixed amount.

## If you get confused, explore it by touch

Make three stacks of coins: 13, 9 and 2. Take 4 coins from each: 9, 5 and 0. The last stack is gone. That is lasso. Now begin again and take away half of each stack: 6 or 7, 4 or 5, and 1. All three are still there. That is ridge.

## Check yourself

1. The pull is 6, lambda is 2 and the size is 2. What is the weight?
2. The pull is 1.5 and lambda is 2. What is the weight?
3. You have 500 inputs and believe that about 10 matter. Ridge or lasso?

### Answers

1. (6 - 2) / 2 = 2.
2. 0.
3. Lasso.

## Try next

- [Elastic net](07-elastic-net.md)
