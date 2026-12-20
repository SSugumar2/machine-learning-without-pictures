# Multiple linear regression

- **Category**: Regression models
- **Graphs used**: one surface, given by coordinates (x1, x2, y). x1 is km, x2 is waiting minutes, and y is rupees.
- **Prerequisites**: [Simple linear regression](01-simple-linear-regression.md), [Matrices](../00-foundations/11-matrices.md)
- **Code file**: [02-multiple-linear-regression.py](../code/06-regression-models/02-multiple-linear-regression.py)

## The idea in plain words

The fare of an auto depends on more than the distance. The driver also charges for waiting. So now there are two inputs, and the model needs a weight for each of them, plus one starting amount.

The idea has not changed: **start somewhere, and add a fixed amount for each unit of each input.** With 2 inputs or with 200, every input simply adds its own part.

## The example we will use

Five rides:

- Ride A: 1 km, 0 minutes waiting, paid 48
- Ride B: 3 km, 0 minutes, paid 72
- Ride C: 1 km, 10 minutes, paid 62
- Ride D: 3 km, 10 minutes, paid 98
- Ride E: 2 km, 5 minutes, paid 70

We will find: **30 to start, 15 for each km, and 2 for each minute of waiting.**

## The equation, piece by piece

```
y_pred = w1 * x1 + w2 * x2 + c
```

**Read aloud:** "y predicted equals w one times x one, plus w two times x two, plus c."

- **x1** is the distance in km, and **w1** = 15 is the price per km.
- **x2** is the waiting time in minutes, and **w2** = 2 is the price per minute.
- **c** = 30 is the fare when both inputs are 0.

For 2 km and 5 minutes: 30 + 30 + 10 = **70**.

### The short form with a matrix

Put each ride in a row, with a 1 in front for the starting fare: (1, km, minutes). Then all predictions together are

```
y_pred = X w
```

where X is the table of the rides and w is the list (c, w1, w2). It means "each row, dot the weights", as in [Matrices](../00-foundations/11-matrices.md).

LaTeX: `\hat{y} = X w`

## The graph, step by step

With one input, the model was a line. With two inputs it is a **flat surface**, like a board held at a slant. Each point has three coordinates: (km, minutes, rupees). The first two say where we are on the ground, and the third is the height of the surface there.

We read it by holding one input still.

**Hold the waiting at 0 and let km grow:**

- (0, 0, 30), (1, 0, 45), (2, 0, 60), (3, 0, 75), (4, 0, 90)

This is exactly the line from simple regression.

**Hold the waiting at 10 and let km grow:**

- (0, 10, 50), (1, 10, 65), (2, 10, 80), (3, 10, 95), (4, 10, 110)

The same line, 20 higher at every km. It rises by 15 per km in both cases.

**Hold km at 2 and let the waiting grow:**

- (2, 0, 60), (2, 5, 70), (2, 10, 80)

This is also a straight line, with a slope of 2 per minute.

**The four corners** of the board are (0, 0, 30), (4, 0, 90), (0, 10, 50) and (4, 10, 110). The lowest corner is where both inputs are 0, and the highest is where both are largest. The whole shape is a flat board, slanting upward in both directions, with no bend anywhere.

With three or more inputs nobody can picture the surface, sighted or not. But the rule stays: hold all the others still, and you get a straight line.

## Turn one knob at a time

- **Change c**: the whole board is lifted or lowered. Its slant stays.
- **Change w1**: the board becomes steeper or flatter in the direction of the km only. Along the waiting direction nothing changes.
- **Change w2**: the same, in the direction of the waiting.

### What one weight means

w1 = 15 means: "for one more km, **with the waiting time unchanged**, the fare is 15 higher." The words "with the others unchanged" belong to every weight in a multiple regression. The walkthrough shows why they matter.

## How it learns

The cost is again the mean squared error. There is one gradient for each weight, always of the same form:

```
gradient for w_j = (2/n) * sum of error_i * (input j of example i)
```

For c, the input is the 1 in front. Starting with all weights at 0, the gradients are -140 for c, -304 for the km and -780 for the minutes. They are very different in size, because the minutes are larger numbers than the km. **So scale the inputs before using gradient descent.** Otherwise one learning rate cannot suit all.

## The derivation

1. The errors, as a list: `e = X w - y`.
2. At the lowest point, every gradient is 0. So for each column j of X, the sum of e_i times that column must be 0.
3. All of these together in one line: `X^T (X w - y) = 0`. The raised T means transposed.
4. Open the bracket: `X^T X w = X^T y`.
5. This is called the **normal equation**. It is an ordinary set of equations, with as many equations as there are weights.
6. If `X^T X` has an inverse: **`w = (X^T X)^-1 X^T y`**.

In practice a computer solves line 5 directly and does not calculate the inverse. That is quicker and safer.

Line 2 also tells us something useful. At the best weights, the errors have **no connection left** with any input. Everything that a straight model can use has been used.

LaTeX: `w = (X^\top X)^{-1} X^\top y`

## Walkthrough with numbers

### Step 1: the table X^T X

Each number is a sum over the five rides of one column times another.

- Row 1: 5, 10, 25. That is the number of rides, the sum of km, and the sum of minutes.
- Row 2: 10, 24, 50
- Row 3: 25, 50, 225

### Step 2: the list X^T y

- Sum of the fares: 350
- Sum of km times fare: 760
- Sum of minutes times fare: 1950

### Step 3: solve

The three equations are:

1. 5c + 10 w1 + 25 w2 = 350
2. 10c + 24 w1 + 50 w2 = 760
3. 25c + 50 w1 + 225 w2 = 1950

Take 2 times the first from the second. c and w2 both disappear: 4 w1 = 60, so **w1 = 15**. Take 5 times the first from the third. c and w1 disappear: 100 w2 = 200, so **w2 = 2**. Then the first gives 5c = 350 - 150 - 50, so **c = 30**.

It was this easy because km and waiting have no connection in these five rides.

### Step 4: check

- Predictions: 45, 75, 65, 95, 70
- Errors: -3, 3, 3, -3, 0
- Cost: 36 divided by 5 = **7.2**

### How good is it?

R squared is 1 - 36 / 1336 = **0.973**.

There is a trap here. If you add one more input, even a useless one, R squared on the training data can never fall. So there is an **adjusted R squared**, which takes away something for each input:

```
adjusted = 1 - (1 - R2) * (n - 1) / (n - k - 1)
```

With n = 5 rides and k = 2 inputs it is **0.946**.

### When the inputs are connected

Now four other rides, with fares that follow the rule exactly:

- 1 km, 2 minutes: 49
- 2 km, 4 minutes: 68
- 3 km, 9 minutes: 93
- 4 km, 11 minutes: 112

Long rides also had long waits. If we forget the waiting and use km alone, we get a slope of **21.4** per km, not 15. Why? In this data each extra km comes with 3.2 more minutes of waiting. Those cost 2 times 3.2 = 6.4 rupees, and the model gives this money to the km: 15 + 6.4 = 21.4.

With both inputs, we get 30, 15 and 2 again. So **a weight can change its value, even its sign, when you add or remove another input.** Neither answer is a calculation mistake. They answer different questions.

## The code

```python
def predict(row, w):
    return sum(a * b for a, b in zip(row, w))


def fit(X, y):
    """Normal equation: (X transposed times X) w = X transposed times y."""
    k = len(X[0])
    XtX = [[sum(row[i] * row[j] for row in X) for j in range(k)] for i in range(k)]
    Xty = [sum(row[i] * v for row, v in zip(X, y)) for i in range(k)]
    return solve(XtX, Xty)


def gradient(X, y, w):
    n = len(X)
    errors = [predict(row, w) - v for row, v in zip(X, y)]
    return [2 * sum(e * row[j] for e, row in zip(errors, X)) / n for j in range(len(w))]
```

`solve` is in `common.py`. It solves the set of equations by elimination, as we did above. With scikit-learn:

```python
from sklearn.linear_model import LinearRegression

model = LinearRegression().fit([[1, 0], [3, 0], [1, 10], [3, 10], [2, 5]], [48, 72, 62, 98, 70])
print(model.intercept_, model.coef_)    # 30, then 15 and 2
```

## What the sighted picture shows

Dots floating in a room with three axes, and a flat tilted sheet among them. Short upright lines join each dot to the sheet: the errors. For more than two inputs, books show a bar for each weight, or a graph of predicted against real values, in which a good model has its points near the rising diagonal line.

## When it goes wrong

- **Two inputs say the same thing**, for example km and metres. Then `X^T X` has no inverse, or almost none, and the weights become wild. See [Checking a linear regression](03-checking-a-linear-regression.md) and [Ridge regression](05-ridge-regression-l2.md).
- **Comparing weights to see which input is most important.** 15 per km and 2 per minute have different units. Scale the inputs first.
- **Reading a weight as a cause.** It only says how y differs when this input differs, among examples like these.
- **More inputs than examples.** Then many different weights fit perfectly, and the result means nothing.

## The most important line

```python
return sum(a * b for a, b in zip(row, w))
```

A dot product. Every input brings its own part, and the parts are added.

## Mental model to keep

### As a picture

A bill in a restaurant. There is a cover charge, then so much for each roti, and so much for each cup of tea. One more roti always adds the same, whatever the number of teas. Learning is like this: you have lost the menu, you have only a pile of old bills with the total and the number of each item, and you work out the prices.

### As a rule, without a picture

Prediction = start + each input times its weight. A weight is the change in y for 1 more of its input, with all others unchanged. At the best weights, the errors have no connection with any input.

## If you get confused, explore it by touch

Put a tray on a table. Place one book under its left edge: it slants in one direction. Put another under its far edge: now it also slants in the second direction. The surface is still flat. Each book sets one slope.

## Check yourself

1. What is the fare for 2 km and 10 minutes of waiting?
2. A model has the weights 4 for x1 and -3 for x2. x1 grows by 2 and x2 grows by 2. How does y change?
3. You add the shoe size of the driver as an input, and R squared rises from 0.973 to 0.974. Is the model better?

### Answers

1. 30 + 30 + 20 = 80.
2. 8 - 6 = 2 more.
3. Not necessarily. R squared on the training data never falls. Look at adjusted R squared, or better, at new data.

## Try next

- [Checking a linear regression](03-checking-a-linear-regression.md)
