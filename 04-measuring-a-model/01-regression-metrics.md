# Regression metrics

- **Category**: Measuring a model
- **Graphs used**: none.
- **Prerequisites**: [Squared losses](../03-loss-and-cost-functions/02-squared-losses.md), [Absolute losses](../03-loss-and-cost-functions/03-absolute-losses.md)
- **Code file**: [01-regression-metrics.py](../code/04-measuring-a-model/01-regression-metrics.py)

## The idea in plain words

A loss is what the model learns from. A **metric** is what we report to people. Sometimes they are the same, often not. For a model that predicts numbers, a few metrics answer different questions:

- **MAE:** how many units wrong, on average?
- **RMSE:** the same, but large mistakes count more.
- **MAPE:** how many percent wrong, on average?
- **R squared:** what share of the variation did the model explain?
- **Adjusted R squared, AIC, BIC:** the same idea, with a fine for extra inputs.

## The example we will use

The delivery app from the loss walkthroughs. Real and predicted minutes:

- Order 1: real 10, predicted 12
- Order 2: real 20, predicted 18
- Order 3: real 30, predicted 33
- Order 4: real 40, predicted 30

## The equation, piece by piece

```
MAE      = (1/n) * sum of |error|
RMSE     = square root of (1/n) * sum of error^2
MAPE     = (100/n) * sum of |error| / |real|
R2       = 1 - (sum of error^2) / (sum of (real - mean of real)^2)
adjusted = 1 - (1 - R2) * (n - 1) / (n - k - 1)
AIC      = n * log(RSS / n) + 2 * p
BIC      = n * log(RSS / n) + p * log(n)
```

- **RSS** is the sum of squared errors.
- **k** is the number of inputs, and **p** the number of learned numbers, including the intercept.
- In AIC and BIC, smaller is better. They are only useful for comparing models on the **same** data.

The AIC and BIC above are the short forms for linear regression with normal errors. Full forms add a constant that does not change which model wins.

## The derivation

### R squared compares with the lazy model

1. The laziest model predicts the mean of the real values for everyone.
2. Its sum of squared errors is the total spread of the data: `sum of (real - mean)^2`.
3. Our model leaves `sum of error^2`.
4. The share that is **left** is the second divided by the first. The share **explained** is 1 minus that.

So R squared is 1 for a perfect model, 0 for the lazy model, and **negative** for a model that is worse than the lazy one. It is not a square of anything in that case, despite the name.

### Why adjusted R squared falls with useless inputs

1. `1 - R2` is the unexplained share.
2. It is multiplied by `(n - 1) / (n - k - 1)`, which grows with k.
3. A new input must reduce the unexplained share by more than this factor raises it, or the adjusted value falls.

## Walkthrough with numbers

The errors are 2, -2, 3 and -10.

- **MAE:** 17 / 4 = **4.25 minutes**
- **MSE:** 117 / 4 = 29.25, so **RMSE = 5.41 minutes**
- **MAPE:** 20, 10, 10 and 25 percent, average **16.25 percent**
- **Total spread:** the mean is 25, and the squared distances add up to **500**
- **R squared:** 1 - 117 / 500 = **0.766**
- **Adjusted R squared** with 1 input: 1 - 0.234 times 3 / 2 = **0.649**

Two extremes:

- A model that always says 25 has R squared **0**.
- A model that says 40, 30, 20, 10, exactly backwards, has R squared **-3**.

### AIC and BIC

For the delivery model with 2 learned numbers: AIC **17.5**, BIC **16.28**.

For the four auto rides: the line 15x + 30 has an AIC of **18.5**, and a flat line at 67.5 has **25.06**. The line has one more number but earns it many times over.

### MAPE's two traps

- **Near zero:** a real value of 0.5 and a prediction of 3 is an error of **500 percent**.
- **Scale:** an error of 10 minutes is 10 percent of 100 and 1 percent of 1000. That may be what you want, or not.

### Which one to report

- To people who think in units: **MAE**.
- When large mistakes are much worse: **RMSE**.
- To compare across very different scales: MAPE, if no value is near 0.
- To compare models with different numbers of inputs: adjusted R squared, AIC or BIC, or better, cross-validated MAE or RMSE.

## The code

```python
import math


def metrics(real, pred, inputs=1):
    n = len(real)
    errors = [p - y for y, p in zip(real, pred)]
    mae = sum(abs(e) for e in errors) / n
    mse = sum(e * e for e in errors) / n
    mape = 100 * sum(abs(e) / y for e, y in zip(errors, real)) / n
    mean = sum(real) / n
    total = sum((y - mean) ** 2 for y in real)
    r2 = 1 - sum(e * e for e in errors) / total
    adjusted = 1 - (1 - r2) * (n - 1) / (n - inputs - 1)
    return mae, mse, math.sqrt(mse), mape, r2, adjusted


def aic_bic(real, pred, weights):
    n = len(real)
    rss = sum((p - y) ** 2 for y, p in zip(real, pred))
    return n * math.log(rss / n) + 2 * weights, n * math.log(rss / n) + weights * math.log(n)
```

With scikit-learn: `mean_absolute_error`, `root_mean_squared_error`, `mean_absolute_percentage_error` (which returns a share, not a percentage) and `r2_score`. statsmodels prints R squared, adjusted R squared, AIC and BIC in its summary.

## What the sighted picture shows

A scatter plot of predicted against real values, with a diagonal line where the two are equal. Good models have their dots close to the line. The R squared is often printed in a corner. A second plot shows the errors as upright bars from the line to each dot.

## When it goes wrong

- **Reporting R squared from the training data.** It is too good. Report it on new data.
- **Comparing R squared across data sets.** A model of very varied data gets a high R squared more easily.
- **MAPE with zeros.** It breaks or explodes.
- **AIC of models fitted on different rows.** Meaningless.

## The most important line

```python
r2 = 1 - sum(e * e for e in errors) / total
```

What is left, compared with what a lazy guess would leave.

## Mental model to keep

### As a picture

A tailor guesses the waist sizes of a queue of customers. MAE is how many centimetres off he usually is. RMSE also listens to the one customer he got badly wrong. MAPE says "2 cm off on a child is worse than 2 cm off on an adult". R squared asks: is he any better than a tailor who says "average size" to everyone?

### As a rule, without a picture

MAE: units, gentle. RMSE: units, harsh on big errors. MAPE: percent, breaks near zero. R squared: 1 minus left over divided by total spread. Adjusted, AIC and BIC: fine extra numbers. Always on new data.

## If you get confused, explore it by touch

Put four strings on a table cut to the lengths of the errors: 2, 2, 3 and 10 cm. Lay them end to end: 17 cm, and a quarter of that is the MAE. Now make squares of paper with those sides and stack them by area: the 10 by 10 square is almost everything.

## Check yourself

1. Real values 2 and 4, predictions 3 and 3. What are the MAE and R squared?
2. A model has R squared of -0.5. What does that mean?
3. Why should AIC not be compared across different data sets?

### Answers

1. MAE is 1. R squared is 0, because predicting 3 is exactly the mean.
2. It is worse than always predicting the mean.
3. Its value depends on the data; only differences on the same data mean something.

## Try next

- [Confusion matrix metrics](02-confusion-matrix-metrics.md)
