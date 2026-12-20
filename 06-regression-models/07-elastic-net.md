# Elastic net

- **Category**: Regression models
- **Graphs used**: none.
- **Prerequisites**: [Ridge regression (L2)](05-ridge-regression-l2.md), [Lasso regression (L1)](06-lasso-regression-l1.md)
- **Code file**: [07-elastic-net.py](../code/06-regression-models/07-elastic-net.py)

## The idea in plain words

Ridge shares the work between similar inputs but never removes any. Lasso removes inputs, but among similar ones it keeps one and throws the others away, almost by chance.

The elastic net uses **both penalties at once**. It can remove useless inputs, and it keeps similar ones together as a group.

## The example we will use

The four auto rides, with three inputs:

- **Input 1:** the distance, measured from its average
- **Input 2:** an exact copy of input 1, a twin
- **Input 3:** something that has nearly nothing to do with the fare

## The equation, piece by piece

```
objective = (1 / (2n)) * sum of (y_pred_i - y_i)^2
            + lambda * share * sum of |w_j|
            + lambda * (1 - share) / 2 * sum of w_j^2
```

**Read aloud:** "the error part, plus lambda times the share times the sizes of the weights, plus lambda times one minus the share, over two, times the squared weights."

- **lambda** is the total strength, `alpha` in scikit-learn.
- **share** says how the strength is divided. 1 is pure lasso, and 0 is pure ridge. In scikit-learn it is `l1_ratio`.

LaTeX: `\frac{1}{2n} \|Xw - y\|^2 + \lambda \rho \|w\|_1 + \frac{\lambda (1 - \rho)}{2} \|w\|_2^2`

## The derivation

For one input, with the same two quantities as in lasso: the **pull** and the **size**.

1. The slope of the error part: `size * w - pull`.
2. The slope of the L1 part, for a positive w: `lambda * share`.
3. The slope of the L2 part: `lambda * (1 - share) * w`.
4. Add them and set the sum to 0: `w * (size + lambda*(1 - share)) = pull - lambda*share`.
5. Together with the corner at 0:

```
w = soft_threshold(pull, lambda * share) / (size + lambda * (1 - share))
```

The top is lasso: take away a fixed amount, and perhaps nothing remains. The bottom is ridge: divide by something larger.

### Why twins get equal weights

1. Two identical inputs: only the **sum** of their weights affects the predictions. Let the sum be 8.
2. The L1 price is 8, however you divide it: 8 + 0, 6 + 2 or 4 + 4. Lasso does not care.
3. The L2 price is 64 for 8 and 0, 40 for 6 and 2, and **32** for 4 and 4.
4. So as soon as there is a little L2, equal sharing is the cheapest.

## Walkthrough with numbers

### One input, lambda = 5

The pull is 18.75 and the size is 1.25. With a share of 0.5:

- Top: 18.75 - 2.5 = **16.25**
- Bottom: 1.25 + 2.5 = **3.75**
- Weight: **4.333**

With other shares:

- share 0, ridge: 3
- share 0.25: 3.5
- share 0.5: 4.333
- share 0.75: 6
- share 1, lasso: 11

### The twins and the useless input, lambda = 5

How to read this table: each row is one method, and the columns give the weights of the three inputs. The first row says: lasso gives all the weight, 11, to the first twin, and nothing to the others.

| share | input 1 | input 2, its twin | input 3, useless |
|---|---|---|---|
| 1, lasso | 11 | 0 | 0 |
| 0.5, elastic net | 3.25 | 3.25 | 0 |
| 0, ridge | 2.5 | 2.5 | -0.42 |

- **Lasso** chose the first twin only because the method looked at it first. It removed the useless input.
- **Ridge** shared fairly, but it kept the useless one, with -0.42.
- **The elastic net** did both things right.

### Choosing the two numbers

Use cross-validation over a small table: some shares, such as 0.1, 0.5, 0.9 and 1, and for each of them many values of lambda. `ElasticNetCV` does it.

## The code

```python
def soft_threshold(value, amount):
    if value > amount:
        return value - amount
    if value < -amount:
        return value + amount
    return 0.0


def elastic_net(X, y, strength, share, rounds=2000):
    """share 1 is lasso, share 0 is ridge. X and y are centred."""
    n, k = len(X), len(X[0])
    w = [0.0] * k
    for _ in range(rounds):
        for j in range(k):
            left = [v - sum(w[i] * row[i] for i in range(k) if i != j) for row, v in zip(X, y)]
            pull = sum(row[j] * e for row, e in zip(X, left)) / n
            size = sum(row[j] ** 2 for row in X) / n
            w[j] = soft_threshold(pull, strength * share) / (size + strength * (1 - share))
    return w
```

## What the sighted picture shows

The two weights on the two axes, and the penalty as a closed shape around the origin. For ridge it is a circle and for lasso a square on its corner. The elastic net lies between them: a square with sides that bulge outward. It still has corners on the axes, so weights can become 0. Its sides are round, so twins share.

## When it goes wrong

- **Unscaled inputs**, as with the other two.
- **The shrinking is doubled.** Both penalties pull at the same time, so the weights can become smaller than necessary. Choose lambda again when you change the share. Do not carry it over from lasso.
- **The method does not converge.** scikit-learn warns about this. Scale the inputs, or raise `max_iter`.
- **You have only a few inputs that are not connected.** Then you gain little. Take the simpler ridge or lasso.

## The most important line

```python
w[j] = soft_threshold(pull, strength * share) / (size + strength * (1 - share))
```

Lasso above the line, ridge below it.

## Mental model to keep

### As a picture

A village elects helpers. Lasso chooses one person from each family and sends the rest home. Ridge takes everyone and gives each a little work, even those who cannot help. The elastic net sends home the families who cannot help, and lets a useful family come together and share the work.

### As a rule, without a picture

Take away lambda times share, then divide by size plus lambda times the rest. Share 1 is lasso, share 0 is ridge. Use it when useful inputs come in groups.

## If you get confused, explore it by touch

Take a strong thread and a rubber band, and tie a ring to a nail with both. The band pulls back more and more the further you go: that is L2. The thread is a fixed loss of length that has to be overcome before anything moves at all: that is L1.

## Check yourself

1. The pull is 10, the size 2, lambda 4 and the share 0.5. What is the weight?
2. Which share gives pure ridge?
3. Why does lasso not mind how twins share the work?

### Answers

1. (10 - 2) / (2 + 2) = 2.
2. 0.
3. The sum of the sizes is the same for every way of sharing.

## Try next

- [Robust and quantile regression](08-robust-and-quantile-regression.md)
