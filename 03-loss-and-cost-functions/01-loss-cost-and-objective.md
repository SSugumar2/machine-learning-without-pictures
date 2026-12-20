# Loss, cost and objective

- **Category**: Loss and cost functions
- **Graphs used**: one. x is the slope m, and y is the cost or the objective.
- **Prerequisites**: [Simple linear regression](../06-regression-models/01-simple-linear-regression.md)
- **Code file**: [01-loss-cost-and-objective.py](../code/03-loss-and-cost-functions/01-loss-cost-and-objective.py)

## The idea in plain words

A model learns by making one number smaller. Three words are used for this number, and people often mix them:

- **Loss:** how wrong the model is on **one** example.
- **Cost:** the average of the losses over **all** examples.
- **Objective:** what we really make smaller. It is the cost plus anything else we care about, usually a penalty for large weights.

If you keep these apart, every other file in this category is easier.

## The example we will use

The four auto rides again, with two lines that both want the job.

- Ride A: 1 km, paid 40
- Ride B: 2 km, paid 70
- Ride C: 3 km, paid 70
- Ride D: 4 km, paid 90

**Line 1** is 15x + 30. **Line 2** is 14x + 32. Line 2 is a little less steep.

## The equation, piece by piece

```
loss_i    = (y_pred_i - y_i)^2
cost      = (1/n) * sum of loss_i, for i = 1 to n
objective = cost + lambda * m^2
```

**Read aloud:** "The loss of example i is its squared error. The cost is one over n, times the sum of the losses. The objective is the cost plus lambda times m squared."

- **i** is the number of the example. There is one loss for each i.
- **n** is how many examples there are: 4.
- **lambda** says how much we dislike a large weight. We use 0.1.
- **m^2** is the penalty. Other penalties exist. The idea is the same.

LaTeX: `J = \frac{1}{n} \sum_{i=1}^{n} \ell_i + \lambda m^2`

## The graph, step by step

Keep c at 30. x is the slope m. First the cost:

- (13, 67.5)
- (14, 45)
- (15, 37.5), the lowest
- (16, 45)

Now the objective, for the same slopes:

- (13, 84.4)
- (14, 64.6)
- (15, 60)
- (16, 70.6)

Both are valleys. The objective is higher everywhere, because the penalty is added. It is also not the same on both sides any more: at 16 it has risen more than it has at 14. So its lowest point is no longer at 15. It is at m = **14.8**. The penalty has moved the bottom of the valley a little towards 0.

## The derivation

What does the penalty do to the learning?

1. The objective is `cost + lambda*m^2`.
2. The derivative of a sum is the sum of the derivatives: `slope of cost + 2*lambda*m`.
3. At m = 15 the slope of the cost is 0. The cost alone would stop here.
4. The penalty adds 2 times 0.1 times 15 = **3**.
5. The total slope is 3, which is positive, so gradient descent makes m smaller.
6. It stops where the two slopes cancel: the cost pulls m back up exactly as hard as the penalty pulls it down.

## Walkthrough with numbers

**Line 1, 15x + 30.** It predicts 45, 60, 75 and 90.

- Losses: 25, 100, 25, 0
- Cost: 150 divided by 4 = **37.5**
- Penalty: 0.1 times 225 = 22.5
- Objective: **60**

**Line 2, 14x + 32.** It predicts 46, 60, 74 and 88.

- Losses: 36, 100, 16, 4
- Cost: 156 divided by 4 = **39**
- Penalty: 0.1 times 196 = 19.6
- Objective: **58.6**

**Who wins?** By cost, line 1. By objective, line 2. Line 2 is a little more wrong, but it has a smaller slope, and we said that we care about this. So "the best model" always means "the best for the objective that you chose".

### Sum or average?

Some texts add the losses and do not divide. If the same four rides appeared twice, the sum would grow from 150 to 300, but the average would stay at 37.5. So the average does not depend on the number of examples, and learning rates do not have to change with it. Libraries use the average unless you ask for the sum.

### Weighted cost

Some examples may matter more. Let ride B count 3 times. Then the total is 25 + 300 + 25 + 0 = 350. Divide by the total weight, 6, and the cost is **58.33**.

## The code

```python
def loss(y_pred, y):
    return (y_pred - y) ** 2


def cost(m, c):
    total = 0
    for x, y in zip(KM, FARE):
        total += loss(m * x + c, y)
    return total / len(KM)


def objective(m, c, strength):
    return cost(m, c) + strength * m ** 2
```

## What the sighted picture shows

Two valleys on one graph, one above the other. The bottom of the upper one lies slightly to the left. The gap between them is the penalty, and it grows towards the right.

## When it goes wrong

- **Using the metric as the loss.** Accuracy is what people want, but it has steps: a tiny change of a weight usually changes no answer at all. Its slope is 0 almost everywhere, and gradient descent gets no direction. So we train with a smooth loss and report the accuracy separately.
- **Comparing two training runs by their objective.** If they use different lambdas, the numbers do not mean the same thing. Compare the cost on new data.
- **Forgetting the penalty in the report.** Many libraries print the objective and call it "loss".

## The most important line

```python
return cost(m, c) + strength * m ** 2
```

Everything we want the model to care about has to be in this line. What is not in it, the model does not know.

## Mental model to keep

### As a picture

Each student gets a mark in one exam: that is the loss. The class average is the cost. Now the headmaster says: "I judge a class by its average, but I take away points for noise." That judgement is the objective. A class can have the second best average and still win the prize.

### As a rule, without a picture

Loss: one example. Cost: the average. Objective: cost plus penalty. Gradient descent follows the objective.

## If you get confused, explore it by touch

Put four piles of coins on a table, with 25, 100, 25 and 0 rupees. Each pile is a loss. Push them together and share them equally into four piles: each has 37.5. That is the cost. Add one more small pile for the penalty.

## Check yourself

1. The losses are 2, 4 and 6. What is the cost?
2. With lambda = 0, what is the objective?
3. Why is accuracy not used as a loss?

### Answers

1. 12 divided by 3 = 4.
2. Exactly the cost.
3. It changes in steps, so its slope is 0 almost everywhere, and the weights get no direction.

## Try next

- [Squared losses](02-squared-losses.md)
