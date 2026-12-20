# Feature importance

- **Category**: Explaining models, AutoML and graph networks
- **Graphs used**: lines given as points (x, y).
- **Prerequisites**: [Multiple linear regression](../06-regression-models/02-multiple-linear-regression.md), [Random forest](../08-trees-and-ensembles/06-random-forest.md)
- **Code file**: [01-feature-importance.py](../code/22-explaining-models-automl-and-graph-networks/01-feature-importance.py)

## The idea in plain words

Which features does a model rely on, and how does each one change its answer? Three tools that work with any model:

- **Permutation importance:** shuffle one column so it no longer matches its rows, and see how much worse the model gets. A big drop means the model relied on it.
- **Partial dependence**, PD: set one feature to a value for every row, average the predictions, and repeat for a range of values. It shows how the answer moves with that feature on average.
- **ICE**, individual conditional expectation: the same, but one line per row instead of the average. It shows whether rows behave differently.

## The example we will use

### For importance

500 rows with three features. The answer is y = 2 x1 + x2 + a little noise; x3 does nothing. A linear model is fitted.

### For PD and ICE

A known model f(x1, x2) = x1^2 + x1 x2, and four rows: (-1, 2), (0, -1), (1, 0), (2, 1). We vary x1 over -1, 0, 1, 2.

## The equation, piece by piece

```
importance of j = error with column j shuffled - error without shuffling
PD(v) = average over rows i of f(v, other features of row i)
ICE line for row i = f(v, other features of row i), for each v
```

## The graph, step by step

The x axis is x1, the y axis the prediction.

### ICE lines

- Row 1, with x2 = 2: points (-1, -1), (0, 0), (1, 3), (2, 8).
- Row 2, with x2 = -1: (-1, 2), (0, 0), (1, 0), (2, 2).
- Row 3, with x2 = 0: (-1, 1), (0, 0), (1, 1), (2, 4).
- Row 4, with x2 = 1: (-1, 0), (0, 0), (1, 2), (2, 6).

### Partial dependence

The average of the four: (-1, 0.5), (0, 0), (1, 1.5), (2, 5).

The whole shape: a U-shaped curve with its bottom at (0, 0), rising more steeply to the right. The ICE lines all pass through (0, 0) but fan out: their slopes differ, because x1 works together with x2.

## The derivation

### Expected permutation importance for a linear model

1. With column j shuffled, each prediction is off by c_j (shuffled x_j - real x_j).
2. Two independent values of the same column differ with variance 2 var(x_j).
3. So the error rises by about **2 c_j^2 var(x_j)**.

### PD for this model

Averaging f(v, x2) over the rows: v^2 + v times the average of x2. The average of x2 is 0.5, so PD(v) = v^2 + 0.5 v.

## Walkthrough with numbers

### Permutation importance

- Fitted slopes: **2, 1, 0.01**.
- Error with nothing shuffled: **0.0106**.
- Rise in error when each column is shuffled, averaged over 10 shuffles: **7.76, 1.85, 0**.
- The formula predicts **7.71, 1.84, 0**.
- scikit-learn's permutation_importance gives **7.9, 1.86, 0**, with its own shuffles.

x1 matters most, x3 not at all.

### PD and ICE

PD at -1, 0, 1, 2: **0.5, 0, 1.5, 5**. The formula v^2 + 0.5 v gives the same.

### A forest

A random forest trained on y = x1^2. scikit-learn's partial dependence at x1 = **-1.8, -0.9, 0, 0.9, 1.8** gives **3.2, 0.8, 0, 0.8, 3.1**, close to the true x1^2: the forest learned the U shape.

## The code

```python
def perm_imp(j, repeats=10):
    out = []
    for k in range(repeats):
        Xs = X.copy()
        Xs[:, j] = np.random.default_rng(k).permutation(Xs[:, j])
        out.append(mse(m.predict(Xs), y) - base)
    return float(np.mean(out))
```

With scikit-learn: `permutation_importance(model, X, y)` and `PartialDependenceDisplay.from_estimator(model, X, [0], kind="both")` for PD with ICE.

## What the sighted picture shows

A bar chart of importances, one long bar, one shorter, one almost nothing. A PD plot: one thick curve, with thin ICE lines around it, fanning out.

## When it goes wrong

- **Correlated features:** shuffling one creates impossible rows, and importance is shared or misleading.
- **PD hides differences** between rows; check ICE.
- **Importance on training data** can reward overfitting; use held-out data.

## The most important line

```python
Xs[:, j] = np.random.default_rng(k).permutation(Xs[:, j])
```

Break the link between one feature and the answer, and measure the damage.

## Mental model to keep

### As a picture

Removing one ingredient from a recipe at a time and tasting how much worse the dish gets.

### As a rule, without a picture

Importance = error after shuffling - error before. PD = average prediction with one feature set to v. ICE = one line per row.

## If you get confused, explore it by touch

Write three columns of numbers on cards, one card per row. Shuffle one column's cards only, and check how far the rows' totals move.

## Check yourself

1. Slope 3, variance 1. About how much does the error rise when shuffled?
2. ICE values at one point are 1 and 4. What is the PD there?
3. Why might ICE lines fan out?

### Answers

1. 2 times 9 = 18.
2. 2.5.
3. The feature's effect depends on another feature.

## Try next

- [LIME](02-lime.md)
