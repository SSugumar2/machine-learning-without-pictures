# Gradient boosting

- **Category**: Trees and ensembles
- **Graphs used**: none.
- **Prerequisites**: [AdaBoost](07-adaboost.md), [Gradient descent with one knob, then two](../05-gradient-descent-and-optimisers/01-gradient-descent-with-one-knob-then-two.md)
- **Code file**: [08-gradient-boosting.py](../code/08-trees-and-ensembles/08-gradient-boosting.py)

## The idea in plain words

Gradient boosting builds a model step by step. Each new small tree is trained to fix what is still wrong.

For squared error, "what is still wrong" is simply the **residual**: the real value minus the current prediction. Fit a tree to the residuals, add a fraction of it to the prediction, compute the new residuals, and repeat.

The deeper idea is gradient descent. Instead of nudging the weights of a model, gradient boosting nudges the **predictions themselves**, in the direction that lowers the loss. Each tree is an approximation of that direction. This idea works for any loss with a slope, which is why it is so widely used.

## The example we will use

The eight flats: sizes 1 to 8, prices 5, 6, 5, 7, 15, 16, 14 and 15. Each tree is a stump. The **learning rate** is 0.5: each stump's correction is halved before it is added.

Later, a classification example: six customers, with x from 1 to 6, and whether they bought: 0, 0, 1, 0, 1, 1.

## The equation, piece by piece

```
F_0(x) = the best constant, such as the mean
for m = 1 to M:
    residual_i = - slope of the loss with respect to F(x_i)
    fit a small tree h_m to the residuals
    F_m(x) = F_(m-1)(x) + learning rate * h_m(x)
```

For half squared error, 0.5 (y - F)^2, minus the slope is **y - F**: the plain residual.

For log loss in classification, minus the slope with respect to the log odds is **y - p**, where p is the predicted chance.

## The derivation

Why minus the slope is the residual for squared error:

1. The loss of one example is 0.5 (y - F)^2.
2. Its slope with respect to F is -(y - F).
3. Minus that is **y - F**.

So "fit the residuals" and "take a gradient descent step on the predictions" are the same thing here. A tree is needed because the gradient is only known at the training points; the tree turns it into a rule for any x.

For classification, the leaf values use one more refinement, a Newton step: the sum of the residuals divided by the sum of p (1 - p) in the leaf. See [Second-order methods](../05-gradient-descent-and-optimisers/11-second-order-methods.md).

## Walkthrough with numbers

### Start

F_0 is the mean price: **10.375**.

### Round 1

Residuals, price minus 10.375: **-5.375, -4.375, -5.375, -3.375, 4.625, 5.625, 3.625 and 4.625**.

The best stump on these residuals cuts at **4.5**, with values **-4.625** and **4.625**.

Add half of it: the predictions become **8.0625** for sizes 1 to 4 and **12.6875** for sizes 5 to 8.

### Round 2

Residuals: -3.0625, -2.0625, -3.0625, -1.0625, 2.3125, 3.3125, 1.3125 and 2.3125.

The stump again cuts at **4.5**, with values **-2.3125** and **2.3125**. Half of each is added.

### Round 3

Now the stump cuts at **3.5**, with values **-1.5729** and **0.9437**. The big jump is mostly learned, so the next stump works on the smaller difference between size 4 and the rest of the left side.

### The training error

Mean squared error: **21.984** at the start, then **5.941**, **1.931** and **0.817** after each round.

The final predictions are 6.1198 for sizes 1 to 3, 7.3781 for size 4, and 14.3156 for sizes 5 to 8. scikit-learn's `GradientBoostingRegressor` with 3 stumps and a learning rate of 0.5 gives exactly these.

### Why a learning rate below 1

With a rate of 1, round 1 would already reach 5.75 and 15. Smaller steps need more rounds, but each tree only fixes part of the error, which leaves room for later trees to correct earlier ones. In practice, a small rate, such as 0.05 to 0.1, with many trees usually generalises better.

### Classification, one round

Six customers, 3 bought and 3 did not. Start with the log odds of buying: ln(3 / 3) = **0**, which means a chance of 0.5 for everyone.

Residuals, y minus 0.5: **-0.5, -0.5, 0.5, -0.5, 0.5 and 0.5**.

The best stump on these cuts at **2.5**.

Leaf values, with the Newton step:

- Left, customers 1 and 2: (-0.5 - 0.5) / (0.25 + 0.25) = **-2**
- Right, customers 3 to 6: (0.5 - 0.5 + 0.5 + 0.5) / (4 times 0.25) = **1**

With a rate of 1, the new chances are 1 / (1 + e^2) = **0.119** on the left and 1 / (1 + e^-1) = **0.731** on the right. scikit-learn gives the same.

## The code

```python
def fit_stump(xs, residuals):
    cut, _ = best_cut(xs, residuals)
    left = [g for x, g in zip(xs, residuals) if x <= cut]
    right = [g for x, g in zip(xs, residuals) if x > cut]
    return cut, mean(left), mean(right)


def boost(rounds, rate):
    pred = [mean(PRICE)] * 8
    steps = []
    for _ in range(rounds):
        res = [y - p for y, p in zip(PRICE, pred)]
        cut, a, b = fit_stump(SIZE, res)
        pred = [p + rate * (a if x <= cut else b) for p, x in zip(pred, SIZE)]
        steps.append((res, (cut, a, b), pred))
    return steps
```

With scikit-learn: `GradientBoostingRegressor(n_estimators=3, learning_rate=0.5, max_depth=1)`, `GradientBoostingClassifier`, and the faster `HistGradientBoostingRegressor` and `HistGradientBoostingClassifier`.

## What the sighted picture shows

A series of small charts, one per round: the data points with the current prediction as a staircase that creeps closer to them, and below it the residuals, which shrink towards a flat line at zero.

## When it goes wrong

- **Too many rounds with a high rate.** Overfitting. Use early stopping on a validation set.
- **Deep trees.** Each round can fit too much. Depths of 3 to 8 are common.
- **Outliers with squared error.** Their large residuals pull every round. Use the Huber or absolute loss.
- **Too few rounds with a low rate.** Underfitting. The rate and the number of rounds must be chosen together.

## The most important line

```python
res = [y - p for y, p in zip(PRICE, pred)]
```

Each new tree learns only what is still wrong.

## Mental model to keep

### As a picture

A golfer putting towards a hole. The first stroke goes most of the way. Each next stroke only aims at the remaining distance, and is played a little gently, so as not to overshoot. The ball reaches the hole in several shrinking steps.

### As a rule, without a picture

Start with a constant. Residual = minus the slope of the loss. Fit a small tree to it. Add learning rate times the tree. Repeat. Squared error: residual = y - F. Log loss: residual = y - p.

## If you get confused, explore it by touch

Put a pencil 10 cm from a mark. Move it half the remaining distance, then half again, three times: 5, 2.5 and 1.25 cm left. Each move only looks at what is left.

## Check yourself

1. The real value is 10, and the current prediction is 7. What is the residual for squared error?
2. With a learning rate of 0.1, and a tree that predicts 3 for this example, what is the new prediction?
3. Why is it called gradient boosting?

### Answers

1. 3.
2. 7.3.
3. Each tree follows minus the gradient of the loss with respect to the predictions.

## Try next

- [XGBoost](09-xgboost.md)
