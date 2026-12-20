# Ridge regression (L2)

- **Category**: Regression models
- **Graphs used**: one. x is the slope, and y is the objective.
- **Prerequisites**: [Multiple linear regression](02-multiple-linear-regression.md), [Loss, cost and objective](../03-loss-and-cost-functions/01-loss-cost-and-objective.md)
- **Code file**: [05-ridge-regression-l2.py](../code/06-regression-models/05-ridge-regression-l2.py)

## The idea in plain words

A model with very large weights is nervous: a tiny change in the data changes its predictions a lot. Ridge regression calms it. It says: **fit the data, but every weight has its price.** The price is the square of the weight.

So large weights become small, and small ones stay nearly as they are. The fit on the training data gets a little worse. On new data it often gets better.

## The example we will use

- **The four auto rides:** km 1, 2, 3, 4 and fares 40, 70, 70, 90. Without a penalty the line is 15x + 30.
- **Twins:** two inputs that are nearly the same, with a correlation of 0.997.

## The equation, piece by piece

```
objective = sum of (y_pred_i - y_i)^2 + lambda * sum of w_j^2
```

**Read aloud:** "the sum of the squared errors, plus lambda times the sum of the squared weights."

- **lambda** is the strength of the penalty. With 0 it is ordinary regression. When it is very large, all weights go towards 0. In scikit-learn it is called `alpha`.
- **w_j** are the slopes only. **The intercept is not punished.** A high starting fare is not a sign of nervousness.
- Here the errors are added and not averaged. So the same lambda counts less when there are more examples.

It is called L2 because the squared weights add up to the square of the L2 length of the weight list.

LaTeX: `\sum_i (\hat{y}_i - y_i)^2 + \lambda \sum_j w_j^2`

## The graph, step by step

x is the slope m, with lambda = 5. The points give the objective, and the brackets show its two parts, the squared errors plus the penalty.

- (0, 1275): 1275 + 0
- (5, 775): 650 + 125
- (7.5, 712.5): 431.25 + 281.25, the lowest
- (10, 775): 275 + 500
- (15, 1275): 150 + 1125

It is a valley. The errors alone would like m = 15. The penalty alone would like m = 0. The bottom lies between them, at **7.5**.

## Turn one knob at a time

The knob is lambda. The slope and the intercept become:

- lambda 0: slope 15, intercept 30
- lambda 1: 12.5 and 36.25
- lambda 5: 7.5 and 48.75
- lambda 10: 5 and 55
- lambda 100: 0.714 and 65.714

As lambda grows, the line becomes flatter. At the same time the intercept rises, because the line always passes through the middle of the data, the point (2.5, 67.5). With an endless penalty it would be a level line at the average fare, 67.5.

The slope becomes smaller and smaller, but it is **never exactly 0**.

## The derivation

### One input

1. Measure x and y from their averages. Then the intercept disappears, and the objective is `sum of (m*x_i - y_i)^2 + lambda*m^2`.
2. The slope of the first part for m: `2 * (m * sum of x_i^2 - sum of x_i*y_i)`.
3. The slope of the second part: `2 * lambda * m`.
4. Add them and set the result to 0: `m * (sum of x_i^2 + lambda) = sum of x_i*y_i`.
5. **`m = sum of x_i*y_i / (sum of x_i^2 + lambda)`**.

The only difference from ordinary regression is the lambda in the bottom of the fraction. For the rides the top is 75 and the bottom is 5 + lambda. With lambda = 5: 75 divided by 10 = 7.5.

### Many inputs

The same steps give

```
(X^T X + lambda * I) w = X^T y
```

I is the identity matrix. So we add lambda to each number on the **diagonal** of the table. This also solves an old problem: with any lambda above 0, the table always has an inverse, even if one input is an exact copy of another. The name "ridge" comes from this line of numbers along the diagonal.

## Walkthrough with numbers

### The nervous twins

The two inputs, already measured from their averages, are almost equal: (-1.5, -1.4), (-0.5, -0.6), (0.5, 0.6) and (1.5, 1.4). The targets are -15, -4, 5 and 14.

**Without a penalty** the weights are **12.0 and -2.5**.

Now change two targets a little: -4 becomes -5, and 5 becomes 6. The weights become **5.0 and 5.0**. A tiny change in the data, and a completely different story.

Why? The two inputs are nearly the same, so only their **sum** matters. 12 and -2.5 add up to 9.5, and 5 and 5 to 10. The single weights are free to run in opposite directions.

**With lambda = 1**:

- first data: 4.62 and 4.22
- changed data: 4.61 and 4.44

Now the result is calm. Ridge shares the work between the twins, because two medium weights are cheaper than one large one: 5 squared plus 5 squared is 50, but 10 squared plus 0 is 100.

### How to choose lambda

You cannot use the training data, because there lambda = 0 always wins. Use cross-validation. Try values in multiples: 0.01, 0.1, 1, 10, 100. `RidgeCV` in scikit-learn does this for you.

### Scale first

A weight per km and a weight per metre describe the same thing, but one is 1000 times larger, and its square a million times. The penalty would treat them very differently. So **always bring the inputs to the same scale before ridge**, for example with z-scores.

## The code

```python
def ridge_line(xs, ys, strength):
    n = len(xs)
    mx, my = sum(xs) / n, sum(ys) / n
    top = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    bottom = sum((x - mx) ** 2 for x in xs)
    m = top / (bottom + strength)
    return m, my - m * mx


def ridge(X, y, strength):
    """Many inputs, already centred, without intercept."""
    k = len(X[0])
    table = [[sum(row[i] * row[j] for row in X) + (strength if i == j else 0) for j in range(k)] for i in range(k)]
    return solve(table, [sum(row[i] * v for row, v in zip(X, y)) for i in range(k)])
```

## What the sighted picture shows

**The path plot:** lambda on the x axis, growing to the right, and one line for each weight. All lines bend towards 0 without touching it.

**The circle picture:** the two weights on the two axes. The errors alone form oval rings around their best point. The penalty is a circle around the origin. The solution is the place where the smallest ring just touches the circle. A circle has no corners, so the touching point hardly ever lies exactly on an axis. That is why no weight becomes exactly 0.

## When it goes wrong

- **Unscaled inputs.** See above. This is the most common mistake.
- **lambda is too large.** The model predicts nearly the average for everybody: underfitting.
- **You expect ridge to remove useless inputs.** It does not. It only makes them small. Use lasso for that.
- **Different libraries, different formulas.** Some average the errors and some add them, so the same lambda does not mean the same strength.

## The most important line

```python
m = top / (bottom + strength)
```

The penalty stands in the bottom of the fraction and makes every slope smaller.

## Mental model to keep

### As a picture

Each weight is tied to 0 by a spring. The data pull the weight to one side, and the spring pulls it back. The further the weight goes, the harder the spring pulls. They meet where both are equally strong. For the twins, two people share a heavy load, because each spring hurts less when it is stretched only half as far.

### As a rule, without a picture

Add lambda to the bottom of the fraction, or to the diagonal. All slopes shrink, none becomes exactly 0. Similar inputs share. Scale first, and choose lambda by cross-validation.

## If you get confused, explore it by touch

Tie a rubber band from a fixed nail to a ring. Pull the ring towards a target. With a thin band you nearly reach it. With a thick band you stop earlier. The thickness is lambda.

## Check yourself

1. The top is 12, the bottom is 4, and lambda is 2. What is the slope with ridge?
2. What happens to the intercept in ridge?
3. Two inputs are identical. What does ridge do with them?

### Answers

1. 12 divided by 6 = 2. Without ridge it would be 3.
2. It is not punished. It adjusts so that the line still passes through the averages.
3. It gives both the same weight.

## Try next

- [Lasso regression (L1)](06-lasso-regression-l1.md)
