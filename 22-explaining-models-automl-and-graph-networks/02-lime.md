# LIME

- **Category**: Explaining models, AutoML and graph networks
- **Graphs used**: a surface near one point, given by slopes.
- **Prerequisites**: [Feature importance](01-feature-importance.md), [Multiple linear regression](../06-regression-models/02-multiple-linear-regression.md), [Partial derivatives and gradients](../00-foundations/09-partial-derivatives-and-gradients.md)
- **Code file**: [02-lime.py](../code/22-explaining-models-automl-and-graph-networks/02-lime.py)

## The idea in plain words

A complex model may be curved everywhere, but close to one example it is almost flat. **LIME**, local interpretable model-agnostic explanations, explains one prediction by fitting a **simple line** to the model's answers near that example:

1. Make many slightly changed copies of the example.
2. Ask the model about each.
3. Give copies closer to the example more weight.
4. Fit a weighted straight line. Its slopes are the explanation.

## The example we will use

A black box f(x1, x2) = sin(x1) + x2^2. We explain its answer at **(1, 1)**. 500 copies, each feature changed by random amounts with spread 0.3. Kernel width **0.25**.

## The equation, piece by piece

```
weight of a copy = e^( - distance^2 / width^2 )
fit: minimise sum of weight * (f(copy) - line(copy))^2
line = a + b1 (x1 - 1) + b2 (x2 - 1)
```

## The derivation

Weighted least squares: put a column of 1s and the shifts into a table A, the weights on a diagonal W, and the answers in y. The best line solves (A^T W A) beta = A^T W y, the same as ordinary least squares with each row counted by its weight.

Why the slopes approximate the true local slopes: near (1, 1), f is almost a + (slope 1)(x1 - 1) + (slope 2)(x2 - 1), by the definition of the slope. Copies far away, where the curve bends, get little weight.

## Walkthrough with numbers

### The truth

f(1, 1) = **1.8415**. True slopes: cos 1 = **0.5403** for x1, and **2** for x2.

### Weights

The first three copies are **0.055, 0.195 and 0.194** away, with weights **0.953, 0.545 and 0.548**.

### The fitted line

Value at (1, 1): **1.853**. Slopes: **0.532** and **1.993**. scikit-learn's Ridge with the same weights gives the same.

So LIME's explanation: near this example, x2 pushes the answer about four times harder than x1. That matches the truth.

### Width matters

- With a very wide kernel, 3, but the same nearby copies: slopes **0.543, 2.008**. Still close, because the copies were nearby anyway.
- With copies spread widely (spread 2) and no weights: **0.107, 1.864**. The line now describes the whole surface, not the neighbourhood, and the x1 slope is badly wrong.

## The code

```python
w = np.exp(-d2 / 0.25 ** 2)
A = np.column_stack([np.ones(len(Z)), Z - x0])
beta = np.linalg.solve(A.T @ np.diag(w) @ A, A.T @ np.diag(w) @ yz)
```

With the lime package: `LimeTabularExplainer(X_train).explain_instance(row, model.predict_proba)`.

## What the sighted picture shows

A curved coloured background showing the model's answers, a bold dot at the example, smaller dots around it sized by weight, and a straight dashed line through the bold dot. Explanations are often shown as horizontal bars, one per feature, pointing left or right.

## When it goes wrong

- **Kernel width:** the explanation can change a lot with it.
- **Random copies:** a different run gives a slightly different explanation.
- **Impossible copies:** changing features independently can make rows that never occur.

## The most important line

```python
w = np.exp(-d2 / 0.25 ** 2)
```

Only nearby opinions count.

## Mental model to keep

### As a picture

Standing on a curved hillside and laying a flat board on the ground under your feet. The board's tilt tells you which way is uphill here, though not across the whole hill.

### As a rule, without a picture

Copies near the example, weighted by closeness, model asked about each, weighted line fitted. Slopes = local explanation.

## If you get confused, explore it by touch

Press a ruler flat against a curved bowl at one spot. It touches well near that spot and leaves a gap further away.

## Check yourself

1. A copy at distance 0.25 with width 0.25. What is its weight?
2. A copy at distance 0.5 with width 0.25?
3. Why does LIME weight copies?

### Answers

1. e^-1 = 0.368.
2. e^-4 = 0.0183.
3. So the line describes the model near the example, not everywhere.

## Try next

- [SHAP](03-shap.md)
