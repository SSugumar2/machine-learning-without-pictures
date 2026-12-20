# Polynomial regression

- **Category**: Regression models
- **Graphs used**: one. x is the day, and y is the number of mistakes.
- **Prerequisites**: [Multiple linear regression](02-multiple-linear-regression.md), [Functions and their shapes](../00-foundations/05-functions-and-their-shapes.md)
- **Code file**: [04-polynomial-regression.py](../code/06-regression-models/04-polynomial-regression.py)

## The idea in plain words

Some relations bend. A straight line cannot follow them. But we do not need a new method. We make **new columns** from the old one: x, x squared, x cubed. Then we give them to ordinary multiple regression.

The danger is that you can go too far. With enough powers, the curve passes through every point and becomes useless for anything new. This is the best place to learn what **overfitting** is.

## The example we will use

A typist starts with a new keyboard. These are the mistakes per page on days 0 to 5:

- Day 0: 8
- Day 1: 3
- Day 2: 4
- Day 3: 3
- Day 4: 8
- Day 5: 11

They fall at first and then rise again, because she begins to type faster. We will try degree 1, 2 and 5.

For testing we keep four other measurements that the model never sees: 0.5 days with 5 mistakes, 2.5 with 3.5, 4.5 with 9, and 6 with 19.

## The equation, piece by piece

```
y_pred = w0 + w1 * x + w2 * x^2 + ... + wd * x^d
```

**Read aloud:** "y predicted equals w zero, plus w one x, plus w two x squared, and so on, up to w d times x to the power d."

- **d** is the **degree**, the highest power. You choose it.
- Each power of x is treated as a separate input. For x = 3 and degree 3, the row of inputs is (1, 3, 9, 27).

It is still called a **linear** model. "Linear" refers to the weights, each of which only multiplies something. The curve itself may bend.

With two inputs, degree 2 also includes their product. For the inputs 2 and 3 the row is (1, 2, 3, 4, 6, 9): the two squares are 4 and 9, and the product is 6. The product is called an **interaction**. It lets the effect of one input depend on the other.

## The graph, step by step

The fitted curve of degree 2, with the day on x:

- (0, 7.43)
- (1, 4.26)
- (2, 3.09)
- (3, 3.91)
- (4, 6.74)
- (5, 11.57)

It falls, reaches its lowest point at (2.09, 3.08), and rises more and more steeply. It is a valley. The real points lie close to it on both sides.

Its slope is different at each place: -4.17 at day 0, -0.17 at day 2, and 3.83 at day 4. So there is no longer one answer to "how much does y change per day?".

## Turn one knob at a time

The knob here is the degree.

- **Degree 1:** a straight line, no bend.
- **Degree 2:** one bend.
- **Degree 3:** up to two bends.
- **Degree d:** up to d - 1 bends.

## The derivation

### Why can we use the old method?

1. Name the columns: `x1 = x`, `x2 = x^2`, and so on.
2. The model becomes `w0 + w1*x1 + w2*x2 + ...`. This is exactly multiple regression.
3. So the normal equation holds without any change: `X^T X w = X^T y`.

The method does not know that the columns were made from each other.

### Why does degree 5 hit all 6 points?

1. A polynomial of degree 5 has 6 weights.
2. Each point gives one equation: "at this x, the result must be this y".
3. 6 equations with 6 unknowns have exactly one solution, if all x are different.
4. So every error is 0.

That is no success. The model has only copied the data in another form.

## Walkthrough with numbers

The fitted weights:

- Degree 1: 4.095 + 0.829 x
- Degree 2: 7.429 - 4.171 x + 1.000 x^2
- Degree 5: 8.00 - 21.07 x + 27.67 x^2 - 14.67 x^3 + 3.33 x^4 - 0.27 x^5

How to read this table: each row is a degree, and the columns give the mean squared error on the six training days and on the four new measurements. The first row says: the straight line has an error of 7.14 in training and 26.85 on new data.

| degree | training cost | cost on new data |
|---|---|---|
| 1 | 7.14 | 26.85 |
| 2 | 0.91 | 0.20 |
| 5 | 0.00 | 995.42 |

- **Degree 1 underfits.** It is too simple, and poor on both.
- **Degree 2 fits.** Good on both.
- **Degree 5 overfits.** Perfect in training, terrible on new data.

What does degree 5 do? On day 6 the real value was 19. The predictions are:

- degree 1: 9.1
- degree 2: **18.4**
- degree 5: **-44.0**

Minus 44 mistakes on a page. To pass through all six points, it had to swing up and down between them, and after the last point it fell into the depths. Look at its weights: -21, 28, -15. **Very large weights with changing signs are a typical sign of overfitting.** Ridge regression fights exactly this.

### How to choose the degree

Training cost always falls when the degree rises, so it cannot decide. Use data that the model has not seen, or cross-validation. Choose the lowest degree after which the cost on new data no longer gets clearly better. In practice it is seldom above 3.

## The code

```python
def powers(x, degree):
    return [x ** k for k in range(degree + 1)]


def fit(xs, ys, degree):
    rows = [powers(x, degree) for x in xs]
    k = degree + 1
    XtX = [[sum(row[i] * row[j] for row in rows) for j in range(k)] for i in range(k)]
    Xty = [sum(row[i] * y for row, y in zip(rows, ys)) for i in range(k)]
    return solve(XtX, Xty)


def predict(x, w):
    return sum(a * b for a, b in zip(powers(x, len(w) - 1), w))


def cost(xs, ys, w):
    return sum((predict(x, w) - y) ** 2 for x, y in zip(xs, ys)) / len(xs)
```

With scikit-learn, join two steps: `make_pipeline(PolynomialFeatures(2), LinearRegression())`.

## What the sighted picture shows

Three small graphs with the same dots. In the first, a straight line misses the bend. In the second, a smooth curve passes near the dots. In the third, a wild line touches every dot and swings far up and down between them.

A second common picture has the degree on the x axis and two lines. The training cost falls all the way. The cost on new data falls, reaches a lowest point, and rises again: a valley.

## When it goes wrong

- **Predicting outside the data.** Every polynomial of degree 1 or more runs away to very large positive or negative values. A high degree does it quickly.
- **Huge numbers.** With x = 50 and degree 5, the column contains 312500000. Scale x first, for example to the range from -1 to 1.
- **Too many columns.** With many inputs, the number of products explodes.
- **The shape levels off.** Polynomials cannot become level and stay there. Use a log, or splines, which are several short curves joined smoothly.

## The most important line

```python
return [x ** k for k in range(degree + 1)]
```

The curve comes from new columns, not from a new method.

## Mental model to keep

### As a picture

A handrail must be bent to follow a curved staircase. A straight pipe does not fit. A pipe with one bend fits well. But if you bend it at every single step, until it touches every little bump in the wall, it fits only this one wall, and nobody can hold on to it.

### As a rule, without a picture

Add columns with powers, and run linear regression. A higher degree always fits the training data better. Let new data decide. Large weights with changing signs are a warning.

## If you get confused, explore it by touch

Lay six beans on a table in a slight curve. Bend a thin wire gently so that it passes near all of them. Then force the wire to touch the middle of every bean. Feel the difference: the first wire is a smooth curve, and the second is full of kinks.

## Check yourself

1. What is the row of inputs for x = 2 and degree 3?
2. The training cost is 0 and the cost on new data is very large. What has happened?
3. How many weights does a polynomial of degree 4 with one input have?

### Answers

1. (1, 2, 4, 8).
2. Overfitting.
3. 5, including the constant.

## Try next

- [Ridge regression (L2)](05-ridge-regression-l2.md)
