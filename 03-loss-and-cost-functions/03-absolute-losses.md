# Absolute losses

- **Category**: Loss and cost functions
- **Graphs used**: one. x is the error, and y is the loss.
- **Prerequisites**: [Squared losses](02-squared-losses.md)
- **Code file**: [03-absolute-losses.py](../code/03-loss-and-cost-functions/03-absolute-losses.py)

## The idea in plain words

Absolute loss takes the size of the error, without its sign. Wrong by 10 costs 10. Nothing is squared, so one very bad prediction does not drown the rest.

Its relative, the **quantile loss**, charges different prices for "too high" and "too low". It is used when running short is worse than having too much.

## The example we will use

The same four deliveries as before, in minutes.

- Order 1: real 10, predicted 12
- Order 2: real 20, predicted 18
- Order 3: real 30, predicted 33
- Order 4: real 40, predicted 30

## The equation, piece by piece

### Mean absolute error

```
MAE = (1/n) * sum of |y_pred_i - y_i|
```

**Read aloud:** "M A E is one over n, times the sum of the sizes of the errors." The two upright bars mean: take the size and drop the sign.

LaTeX: `\frac{1}{n} \sum_{i=1}^{n} |\hat{y}_i - y_i|`

### Quantile loss, also called pinball loss

```
gap  = y - y_pred
loss = q * gap          if gap is 0 or more   (predicted too little)
loss = (1 - q) * (-gap) if gap is negative    (predicted too much)
```

**q** is a number between 0 and 1. With q = 0.9, each unit that you predict too little costs 0.9, and each unit too much costs only 0.1. With q = 0.5, both cost the same, and it is half of the absolute loss.

## The graph, step by step

Absolute loss, with the error on x:

- (-3, 3), (-2, 2), (-1, 1)
- (0, 0)
- (1, 1), (2, 2), (3, 3)

It is a valley with straight sides and a sharp corner at the origin, like the letter V. The squared loss had a round bottom. Here the slope is the same all the way down, and then it changes suddenly.

## How it learns

The gradient for each prediction, before dividing by n, is only a sign:

- Order 1, too high by 2: **1**
- Order 2, too low by 2: **-1**
- Order 3, too high by 3: **1**
- Order 4, too low by 10: **-1**

Order 4 is far more wrong than order 2, but it pulls exactly as hard. This is why outliers have little power here. The other side of it: the pull does not become weaker near the right answer. So with a fixed learning rate the model keeps jumping over the target and does not settle. Make the learning rate smaller towards the end.

## The derivation

### Why the best single guess is the median

1. You may give only one number, a. The total cost is the sum of |x_i - a|.
2. Move a up by a tiny bit. For every value **below** a, the distance grows. For every value **above** a, it shrinks.
3. So the slope of the total is `(number of values below a) - (number of values above a)`.
4. At the lowest point the slope is 0: as many values below as above.
5. **That is the median.**

Test it with 2, 3, 4, 5, 30. The median is 4.

- a = 3: total 31
- a = 4: total **30**
- a = 5: total 31
- a = 8.8, the mean: total 42.4

The 30 could become 3000, and the best guess would still be 4.

### Why the quantile loss gives a quantile

Use the same steps with prices. Moving a up costs (1 - q) for each value below and saves q for each value above. The two balance when the share of values below a is **q**. With q = 0.9 the best guess is the value that 90 percent of the cases stay below.

## Walkthrough with numbers

1. The sizes of the errors: 2, 2, 3, 10.
2. The total: 17.
3. MAE: 17 divided by 4 = **4.25 minutes**.

The unit is minutes, so anyone understands it: "on average we are wrong by 4 and a quarter minutes". Order 4 gives 10 of the 17, which is 59 percent. With squared loss it was 85 percent.

### The quantile loss at work

A shop orders milk for tomorrow. It predicts 20 litres, with q = 0.9.

- 25 litres are wanted. 5 too few: 0.9 times 5 = **4.5**.
- 15 litres are wanted. 5 too many: 0.1 times 5 = **0.5**.

So the model learns to order on the safe side. If the demand on ten days was 1, 2, 3 and so on up to 10, these are the average losses for different fixed orders:

- order 5: 1.45
- order 8: 0.55
- order 9: **0.45**
- order 10: **0.45**
- order 11: 0.55

The best order is between 9 and 10: enough for 9 days out of 10.

Train one model with q = 0.1 and another with q = 0.9, and you get a range that holds about 80 percent of the cases. This is a simple way to say how sure a prediction is.

### A percentage version: MAPE

Divide each error by the real value: 20, 10, 10 and 25 percent. The average is **16.25 percent**. It is easy to explain, but it fails when a real value is 0, and it is very harsh when a real value is small.

## The code

```python
def mae(real, pred):
    total = 0
    for y, p in zip(real, pred):
        total += abs(p - y)
    return total / len(real)


def pinball(real, pred, level):
    total = 0
    for y, p in zip(real, pred):
        gap = y - p
        total += level * gap if gap >= 0 else (level - 1) * gap
    return total / len(real)
```

With scikit-learn: `mean_absolute_error`, `mean_pinball_loss` and `mean_absolute_percentage_error`, all from `sklearn.metrics`.

## What the sighted picture shows

A letter V with its tip at the origin. The quantile loss is a V that leans: with q = 0.9 the side for "predicted too little" is steep, and the other side is almost level.

## When it goes wrong

- **The slope at exactly 0 does not exist.** Libraries use 0 there. It is rarely a problem.
- **Training does not settle.** Lower the learning rate over time, or use Huber loss, which has a round bottom.
- **You need the total to be right.** The median of delivery times is fine for one customer. But if you add up many predictions, use squared loss: means add up correctly and medians do not.

## The most important line

```python
total += abs(p - y)
```

No square. Every unit of error costs the same, whether it is the first or the tenth.

## Mental model to keep

### As a picture

A tug of war. Every value stands on its own side and pulls the rope with the **same strength**, however far away it stands. The rope stops where equally many pull on both sides. That is the median. In the quantile version, the people on one side are stronger.

### As a rule, without a picture

Take the sizes and average them. The gradient is only a sign. The best single guess is the median. The quantile loss sets two prices, and its best guess is a quantile.

## If you get confused, explore it by touch

Put five coins in a line on a table, four close together and one far away. Put a pen across the line so that two coins are on each side and one is under it. Now move the far coin still further away. The pen does not have to move.

## Check yourself

1. Real values 5 and 5, predictions 6 and 8. What is the MAE?
2. The values are 1, 2 and 9. Which single guess is best for absolute loss?
3. An ambulance service must almost never be too slow. Should q be above or below 0.5 when it predicts the travel time?

### Answers

1. 1 + 3 = 4, divided by 2 = 2.
2. The median, 2.
3. Above. Predicting too short a time is the expensive mistake.

## Try next

- [In-between losses](04-in-between-losses.md)
