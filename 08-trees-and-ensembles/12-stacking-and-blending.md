# Stacking and blending

- **Category**: Trees and ensembles
- **Graphs used**: none.
- **Prerequisites**: [Voting and averaging](11-voting-and-averaging.md), [Splitting and cross-validation](../01-data-preparation/09-splitting-and-cross-validation.md)
- **Code file**: [12-stacking-and-blending.py](../code/08-trees-and-ensembles/12-stacking-and-blending.py)

## The idea in plain words

Voting gives each model a fixed weight that we choose. **Stacking** lets another model learn how to combine them. The base models make predictions, and a **meta-model** learns from those predictions which base model to trust, and how much.

The danger is that a base model's predictions on its own training rows are too good. The meta-model would learn to trust whichever model overfits the most. So the meta-model must learn from **out-of-fold** predictions: predictions for rows that the base model did not train on.

- **Stacking** gets out-of-fold predictions for every row, with cross-validation.
- **Blending** is simpler: train the base models on one part of the data, and the meta-model on their predictions for a separate hold-out part.

## The example we will use

The eight flats: sizes 1 to 8, prices 5, 6, 5, 7, 15, 16, 14 and 15. Two base models:

- **Line:** a straight line fitted by least squares.
- **Step:** a stump, one cut.

The meta-model is a weighted sum of the two predictions, with no intercept, fitted by least squares.

## The equation, piece by piece

```
1. cut the rows into k folds
2. for each fold: train each base model on the other folds and predict this fold
3. now every row has one out-of-fold prediction per base model
4. fit the meta-model: price ~ w1 * line prediction + w2 * step prediction
5. retrain each base model on all rows
6. to predict: base predictions, then the meta-model combines them
```

## The derivation

Why out-of-fold predictions:

1. A model's error on its training rows is smaller than its error on new rows. For a full-depth tree, it is 0.
2. The meta-model's job is to combine predictions for **new** rows.
3. So it must learn from predictions that behave like predictions on new rows.
4. Out-of-fold predictions are exactly that: every row is predicted by models that never saw it.

The final base models are retrained on all rows, because more data makes them better. The meta-model assumes they behave like the fold models, which is close enough when the folds are large.

## Walkthrough with numbers

### Four folds

The folds are rows (0, 1), (2, 3), (4, 5) and (6, 7).

Out-of-fold predictions of the **line**: 2.74, 4.8, 8.87, 10.48, 9.98, 11.56, 17.4 and 19.8.

Out-of-fold predictions of the **step**: 6, 6, 5.5, 15, 5.75, 14.5, 15.5 and 15.5.

The step is badly wrong for size 4, predicted 15, and size 5, predicted 5.75. Without the rows near the jump, it puts the jump in the wrong place.

Out-of-fold mean squared error: line **14.137**, step **19.445**.

### The meta-model

Least squares on the out-of-fold predictions gives weights **0.731 for the line and 0.187 for the step**.

The stacked out-of-fold error is **12.41**, below both. That number is a little optimistic, because the weights were fitted on the same predictions. A fair score needs another level of cross-validation around everything. scikit-learn's `StackingRegressor` with the same folds gives the same weights.

The two weights add up to 0.918, not 1. Nothing forces them to: the meta-model only looks for the mix with the smallest error.

### Predicting

The final line, fitted on all rows, is **2.286 + 1.798 x**. The final stump cuts at **4.5**, with values **5.75** and **15**.

- At size 4.5: 0.731 times the line, plus 0.187 times the step: **8.66**.
- At size 9: **16.3**.

### Blending

Train both base models on the even rows, 0, 2, 4 and 6, and predict the odd rows, 1, 3, 5 and 7.

- Line predictions: 6.05, 9.75, 13.45 and 17.15.
- Step predictions: 5, 5, 14.5 and 14.5.

The meta-model fitted on those four rows: weights **0.208 for the line and 0.862 for the step**.

Very different from stacking. With four rows for the meta-model, the weights are unstable. Blending is simpler and avoids any leakage, but wastes data, so it needs large data sets.

## The code

```python
def line(xs, ys):
    n = len(xs)
    sx, sy = sum(xs), sum(ys)
    sxx, sxy = sum(x * x for x in xs), sum(x * y for x, y in zip(xs, ys))
    b = (n * sxy - sx * sy) / (n * sxx - sx * sx)
    return (sy - b * sx) / n, b


def step(xs, ys):
    cut, _ = best_cut(xs, ys)
    return cut, mean([y for x, y in zip(xs, ys) if x <= cut]), mean([y for x, y in zip(xs, ys) if x > cut])
```

With scikit-learn: `StackingRegressor(estimators, final_estimator=LinearRegression(), cv=5)` and `StackingClassifier`, which by default passes predicted probabilities to the meta-model. `passthrough=True` also gives it the original columns.

## What the sighted picture shows

A diagram with two layers: several boxes in a row for the base models, all fed by the data; arrows from each down to a single box, the meta-model; and one arrow out of it, the final prediction. A second diagram shows the folds as a staircase, as in cross-validation.

## When it goes wrong

- **Meta-model trained on in-fold predictions.** It trusts the most overfitted base model.
- **A complex meta-model.** On a few columns of predictions, a simple linear or logistic model is usually best.
- **Similar base models.** There is little to combine. Use different kinds of model.
- **Little data.** The extra layer adds variance, as the blending weights here show.

## The most important line

```python
train = [i for i in range(8) if i not in test]
```

Every prediction the meta-model learns from comes from a model that never saw that row.

## Mental model to keep

### As a picture

A manager with two advisers. To learn whom to trust, she checks their past advice on cases they had not studied in advance, not on the cases they had already been told the answers to. Then she learns how much weight to give each, and uses that mix for new decisions.

### As a rule, without a picture

Base models make out-of-fold predictions. A simple meta-model learns to combine them. Retrain the base models on all rows. Blending: one hold-out set instead of folds, simpler but wasteful.

## If you get confused, explore it by touch

Lay eight cards in four pairs. Turn one pair face down, and make each adviser's guess for it from the face-up cards only. Turn it back, move to the next pair, and repeat until every card has a guess made without seeing it.

## Check yourself

1. The meta-model's weights are 0.3 and 0.7. The base models predict 10 and 20. What is the stacked prediction?
2. Why not train the meta-model on the base models' training predictions?
3. What is the main cost of blending compared with stacking?

### Answers

1. 3 + 14 = 17.
2. Those predictions are too good, especially for models that overfit.
3. The meta-model's hold-out rows are not used to train the base models.

## Try next

- The next category: clustering, reduction and patterns
