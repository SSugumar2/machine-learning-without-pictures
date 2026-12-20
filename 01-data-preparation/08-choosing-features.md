# Choosing features

- **Category**: Data preparation
- **Graphs used**: none.
- **Prerequisites**: [Covariance and correlation](../00-foundations/15-covariance-and-correlation.md), [Lasso regression (L1)](../06-regression-models/06-lasso-regression-l1.md)
- **Code file**: [08-choosing-features.py](../code/01-data-preparation/08-choosing-features.py)

## The idea in plain words

More columns are not always better. Useless columns add noise, copies confuse the weights, and every extra column needs more data. **Feature selection** keeps the columns that help and drops the rest.

There are three families of methods:

- **Filter:** score each column on its own, before any model. Fast.
- **Wrapper:** try models with different sets of columns, and keep the best set. Slow but direct.
- **Embedded:** a model that chooses while it learns, such as lasso.

## The example we will use

Six rows and four columns:

- x1: 1, 2, 3, 4, 5, 6
- x2: 2, 1, 4, 3, 6, 5
- x3: 1.1, 2.0, 2.9, 4.2, 4.9, 6.1. Almost a copy of x1.
- x4: 5, 5, 5, 5, 5, 5. It never changes.
- y: 5, 6, 11, 12, 17, 18

The truth, which the methods do not know, is **y = 1 + 2 times x1 + x2**.

## The equation, piece by piece

### Filters

- **Variance:** a column that never changes carries no information.
- **Correlation with y:** how strongly the column alone goes with the target.

### Forward selection, a wrapper

```
start with no columns
repeat: add the column that makes the error smallest
```

### Lasso, embedded

It makes the weights of unhelpful columns exactly 0.

### Recursive feature elimination, another wrapper

```
fit a model with all columns
repeat: drop the column with the smallest weight
```

The columns should be on the same scale for this, or the weights cannot be compared.

## The derivation

Why can a filter choose a bad pair?

1. A filter scores each column **alone**.
2. Two columns that are near copies get nearly the same score.
3. So if one of them is good, both get to the top of the list.
4. But together they carry hardly more than one of them alone.
5. A wrapper scores the **set**, so it notices that the second copy adds almost nothing.

The opposite can happen too: a column that looks weak alone can be very useful together with another. A filter never sees this.

## Walkthrough with numbers

### Filter: variance

The variances are 2.917, 2.917, 2.929 and **0**. Drop x4.

### Filter: correlation with y

- x1: **0.981**
- x2: 0.922
- x3: **0.971**
- x4: 0

Choosing the top two gives x1 and x3. But x1 and x3 correlate with each other at **0.998**. They are near copies, and x2, which is truly needed, is left out.

### Wrapper: forward selection

The squared error with no columns, that is always predicting the mean, is **145.5**.

1. **Round 1.** With x1 alone the error is 5.486. With x2 alone, 21.943. With x3 alone, 8.314. Add **x1**.
2. **Round 2.** Try adding each of the others to x1. With x2, the error becomes **0**. Add **x2**.
3. **Round 3.** Adding x3 changes nothing. Stop.

The weights with x1 and x2 are exactly 1, 2 and 1: the truth.

### Embedded: lasso

With a strength of 0.5, the weights are **1.91 for x1, 0.91 for x2, and 0 for x3**. Lasso dropped the copy.

### Recursive elimination

Asked to keep two columns, it keeps **x1 and x2** and drops x3.

### The cost of trying everything

With 10 columns there are 2 to the power 10 = **1024** possible sets. With 30 columns there are over a billion. That is why wrappers add or remove one column at a time.

## The code

```python
import math


def corr(a, b):
    n = len(a)
    ma, mb = sum(a) / n, sum(b) / n
    top = sum((x - ma) * (y - mb) for x, y in zip(a, b))
    sa = math.sqrt(sum((x - ma) ** 2 for x in a))
    sb = math.sqrt(sum((y - mb) ** 2 for y in b))
    return top / (sa * sb) if sa and sb else 0.0


def leftover(names):
    """Squared errors of a linear regression on these columns."""
    rows = [[1] + [COLS[k][i] for k in names] for i in range(len(Y))]
    k = len(rows[0])
    w = solve([[sum(a[i] * a[j] for a in rows) for j in range(k)] for i in range(k)], [sum(a[i] * y for a, y in zip(rows, Y)) for i in range(k)])
    return sum((sum(a * b for a, b in zip(row, w)) - y) ** 2 for row, y in zip(rows, Y))


def forward(names, steps):
    chosen, path = [], []
    for _ in range(steps):
        best = min((k for k in names if k not in chosen), key=lambda k: leftover(chosen + [k]))
        chosen.append(best)
        path.append((best, round(leftover(chosen), 3)))
    return path
```

With scikit-learn: `VarianceThreshold`, `SelectKBest`, `SequentialFeatureSelector`, `RFE`, and `SelectFromModel` together with `Lasso`.

## What the sighted picture shows

A bar graph of importance scores, one bar per column, sorted from tallest to shortest, often with a line where the cut is made. Or a curve: the number of columns on x, and the validation score on y. It rises quickly, flattens, and may fall a little at the end.

## When it goes wrong

- **Choosing on all the data, then testing.** The choice has seen the test rows. Do the selection inside each cross-validation fold.
- **Trusting one run.** With few rows, a different sample may choose different columns. Repeat and see which columns are chosen every time.
- **Calling a dropped column useless.** Lasso drops one of two copies almost at random. The dropped one may be just as meaningful.
- **Selecting too hard.** Removing columns that help a little can cost more than it saves.

## The most important line

```python
best = min((k for k in names if k not in chosen), key=lambda k: leftover(chosen + [k]))
```

Judge a column by what it adds to the ones already chosen.

## Mental model to keep

### As a picture

Picking a cricket team. A filter ranks players by their own batting average and takes the top eleven, which might give eleven batsmen and no bowler. A wrapper builds the team one player at a time, each time asking "who makes this team better now?". Lasso is a coach who pays every player a fee and drops anyone not worth it.

### As a rule, without a picture

Filters: fast, one column at a time, blind to copies. Wrappers: slow, judge sets. Embedded: lasso or tree importance. Do it inside cross-validation.

## If you get confused, explore it by touch

Fill two cups with water from the same bottle, and a third with juice. Tasting one of the first two tells you everything about both. Choosing both teaches you nothing new; choosing one water and the juice teaches you everything.

## Check yourself

1. How many possible sets of columns are there with 10 columns?
2. Two columns have a correlation of -1 with each other. Should a model keep both?
3. Why might a filter miss a useful column?

### Answers

1. 1024.
2. No. Each one can be calculated from the other.
3. It may be weak alone and strong together with another column.

## Try next

- [Splitting and cross-validation](09-splitting-and-cross-validation.md)
