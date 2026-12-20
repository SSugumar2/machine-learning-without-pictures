# Squared losses

- **Category**: Loss and cost functions
- **Graphs used**: one. x is the error, and y is the loss.
- **Prerequisites**: [Loss, cost and objective](01-loss-cost-and-objective.md)
- **Code file**: [02-squared-losses.py](../code/03-loss-and-cost-functions/02-squared-losses.py)

## The idea in plain words

Squared loss multiplies the error by itself. A small error costs little. A large error costs very much. This is the usual choice when a model predicts a number.

There are three members in this family:

- **MSE**, mean squared error: the average of the squares.
- **RMSE**, root mean squared error: its square root, back in normal units.
- **MSLE**, mean squared logarithmic error: the same idea applied to ratios, for numbers that differ hugely in size.

## The example we will use

A delivery app predicts the minutes until the food arrives.

- Order 1: real 10, predicted 12
- Order 2: real 20, predicted 18
- Order 3: real 30, predicted 33
- Order 4: real 40, predicted 30

## The equation, piece by piece

```
error_i = y_pred_i - y_i
MSE     = (1/n) * sum of error_i^2
RMSE    = square root of MSE
MSLE    = (1/n) * sum of ( log(1 + y_pred_i) - log(1 + y_i) )^2
```

**Read aloud:** "M S E is one over n, times the sum of the squared errors."

In MSLE, the 1 is added so that a value of 0 is allowed, because there is no log of 0.

LaTeX: `\frac{1}{n} \sum_{i=1}^{n} (\hat{y}_i - y_i)^2`

## The graph, step by step

x is the error and y is the loss.

- (-3, 9), (-2, 4), (-1, 1)
- (0, 0): no error, no loss
- (1, 1), (2, 4), (3, 9)

It is a valley with its bottom at the origin, the same on both sides. The loss does not care whether the prediction was too high or too low. From an error of 1 to an error of 3, the error is 3 times as large, and the loss is 9 times as large.

## How it learns

The gradient for one prediction is 2 times its error, divided by n.

- Order 1: 2 times 2, divided by 4 = **1**
- Order 2: **-1**
- Order 3: **1.5**
- Order 4: **-5**

A positive gradient says "lower this prediction". A negative one says "raise it". Order 4 pulls 5 times as hard as order 1, because its error is 5 times as large. Close to the right answer the pull fades, so the model settles gently.

## The derivation

1. The loss of one example is `error^2`, and `error = y_pred - y`.
2. The outer slope is `2 * error`. The inner slope, of the error for the prediction, is 1.
3. By the chain rule: `2 * error`.
4. The average brings 1/n: **`gradient = 2 * error / n`**.

Two more facts come from [Describing data with numbers](../00-foundations/14-describing-data-with-numbers.md) and [Maximum likelihood](../00-foundations/18-maximum-likelihood.md):

- If you may give only one number for everything, the best one for squared loss is the **mean**. For 2, 3, 4, 5 and 30 the mean is 8.8, with a total of 566.8. With 4 the total is 682, and with 12 it is 618.
- Squared loss is maximum likelihood when the errors follow a normal distribution.

Some books use half of the square, `error^2 / 2`. Then the 2 in the gradient cancels. The best model is the same.

## Walkthrough with numbers

1. The errors: 2, -2, 3, -10.
2. The squares: 4, 4, 9, 100.
3. The total: 117.
4. MSE: 117 divided by 4 = **29.25**, in square minutes.
5. RMSE: the square root is **5.41** minutes.

**One order rules everything.** Order 4 gives 100 of the 117, which is 85 percent. Without it the MSE is 5.67 and the RMSE 2.38. So "wrong by about 5.4 minutes" does not describe any of the orders well. Three were much better, and one was much worse.

### When sizes differ: MSLE

Two shops predict their sales.

- Small shop: real 100, predicted 110. Squared error **100**.
- Large shop: real 1000, predicted 1100. Squared error **10000**.

Both are 10 percent too high, but the MSE sees the large shop as 100 times worse. With MSLE they get 0.0089 and 0.0091, almost the same. MSLE compares **ratios**, not differences.

It is also not even-handed. For a real value of 100:

- predicted 50: 0.467
- predicted 150: 0.162

Being 50 too low costs much more than being 50 too high. Use MSLE when predicting too little is the bigger problem, and never with negative values.

## The code

```python
import math


def mse(real, pred):
    total = 0
    for y, p in zip(real, pred):
        total += (p - y) ** 2
    return total / len(real)


def rmse(real, pred):
    return math.sqrt(mse(real, pred))


def msle(real, pred):
    total = 0
    for y, p in zip(real, pred):
        total += (math.log(1 + p) - math.log(1 + y)) ** 2
    return total / len(real)
```

With scikit-learn: `mean_squared_error`, `root_mean_squared_error` and `mean_squared_log_error`, all from `sklearn.metrics`.

## What the sighted picture shows

A U-shaped curve with its bottom at the origin. Sometimes squares are drawn between each point and the line: a small error has a small square, and a large error has a huge one. The cost is the average area of these squares.

## When it goes wrong

- **Outliers.** One wrong measurement can pull the whole model. Check the largest errors first. If the outlier is a mistake in the data, remove it. If it is real, use absolute or Huber loss.
- **Reading the MSE as if it had normal units.** 29.25 is not minutes. Report the RMSE.
- **Using it for classification.** With a sigmoid, the gradient nearly disappears exactly when the model is very wrong. See [Binary cross-entropy](05-binary-cross-entropy.md).

## The most important line

```python
total += (p - y) ** 2
```

The square makes every error positive, and it makes large errors count far more than small ones.

## Mental model to keep

### As a picture

Rubber bands tie each prediction to its real value. A band that is stretched twice as far pulls twice as hard, and it took four times the work to stretch it. The model comes to rest where all the bands together hold the least energy. One band that is stretched very far pulls everything towards itself.

### As a rule, without a picture

Square, average, and take the root if you want normal units. Double the error means four times the loss and twice the gradient. The best single guess is the mean.

## If you get confused, explore it by touch

Make squares from tiles or biscuits. For an error of 2, build a 2 by 2 square: 4 pieces. For an error of 3, 9 pieces. Feel how quickly the square grows when its side grows by only 1.

## Check yourself

1. Real values 5 and 5, predictions 6 and 8. What are the MSE and the RMSE?
2. An error grows from 2 to 6. How many times larger is the loss?
3. You predict house prices from 1 million to 100 million rupees, and equal percentages should count equally. Which loss fits?

### Answers

1. The squares are 1 and 9. The MSE is 5 and the RMSE about 2.24.
2. 9 times: from 4 to 36.
3. MSLE.

## Try next

- [Absolute losses](03-absolute-losses.md)
