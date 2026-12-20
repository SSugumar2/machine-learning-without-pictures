# Kernels

- **Category**: Neighbours, probability and margins
- **Graphs used**: people standing on one line, given by positions.
- **Prerequisites**: [Support vector machine: soft margin](06-support-vector-machine-soft-margin.md)
- **Code file**: [07-kernels.py](../code/07-neighbours-probability-and-margins/07-kernels.py)

## The idea in plain words

Some teams cannot be separated by a straight rule, but could be if we added new columns, such as squares. The trouble is that new columns can become very many.

Look at the dual form of the SVM. The people only appear inside **dot products**, x_i dot x_j. A **kernel** is a function that gives the dot product of the new columns directly from the old ones, without ever making the new columns. This is the **kernel trick**.

Kernels in this file: linear, polynomial, RBF and sigmoid.

## The example we will use

Two people in a room: **x = (1, 2)** and **z = (3, 1)**.

Then seven people standing on one line, at positions -3, -2, -1, 0, 1, 2 and 3. The three in the middle, at -1, 0 and 1, are team plus. The four at the ends, -3, -2, 2 and 3, are team minus.

## The equation, piece by piece

```
linear:      K(x, z) = x . z
polynomial:  K(x, z) = (gamma * x . z + c)^degree
RBF:         K(x, z) = e^( -gamma * |x - z|^2 )
sigmoid:     K(x, z) = tanh(gamma * x . z + c)
```

- **RBF** means radial basis function, also called the Gaussian kernel. It is 1 for a person with themselves and falls towards 0 with distance.
- **gamma** sets the reach. For RBF, a large gamma means each person only influences their very close neighbours.

The decision rule becomes:

```
f(x) = sum over support vectors of (y_i * alpha_i * K(x_i, x)) + b
```

## The derivation

Why (x dot z)^2 is a dot product of new columns:

1. With x = (x1, x2): x dot z = x1 z1 + x2 z2.
2. Square it: x1^2 z1^2 + 2 x1 x2 z1 z2 + x2^2 z2^2.
3. This equals the dot product of (x1^2, square root of 2 times x1 x2, x2^2) with the same for z.
4. So the kernel is the dot product in a space of three new columns, and we never had to build them.

The RBF kernel corresponds to infinitely many new columns, which no computer could build. The kernel computes their dot product with one exponential.

## Walkthrough with numbers

### The kernel trick by hand

- Linear: x dot z = 3 + 2 = **5**.
- Polynomial, degree 2, gamma 1, c = 0: 5^2 = **25**.
- The new columns: x becomes (1, 2.828, 4), z becomes (9, 4.243, 1).
- Their dot product: 9 + 12 + 4 = **25**. The same.

With c = 1: (5 + 1)^2 = **36**. The constant adds the original columns and a constant column to the hidden space.

With 10 columns and degree 3, the hidden space has **286** columns. The kernel still costs one dot product.

### RBF

The squared distance between x and z is 5.

- gamma 0.1: e^-0.5 = **0.60653**
- gamma 0.5: e^-2.5 = **0.08208**
- gamma 2: e^-10, about **0.00005**

With a large gamma, these two people hardly see each other.

### Sigmoid

With gamma 0.1 and c = 0: tanh(0.5) = **0.462**. It comes from neural networks and is rarely the best choice.

### The line of seven people

Team plus is in the middle, team minus at both ends. A straight rule on one line is a single cut point, so it can never put the middle on one side and both ends on the other.

- **Linear kernel:** **4** of 7 right.
- **Polynomial, degree 2:** **7** of 7. The hidden column is x^2: the positions become 9, 4, 1, 0, 1, 4 and 9. Now plus is below 2.5 and minus above. One cut.
- **RBF, gamma 0.5:** **7** of 7.

### The RBF rule by hand

The RBF model has 4 support vectors, the people at **-2, -1, 1 and 2**: the ones next to the border. To judge a new person at 0.5, add up y times alpha times K for each support vector, then add b. By hand: **1.713**. scikit-learn gives the same. Plus.

More tests: at -1.5 and 1.5, f = **-0.057**, just on the minus side. At 2.5, f = **-1.384**, clearly minus. The border sits close to 1.5 on each side, between the plus and minus people.

## The code

```python
import math


def dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def phi(a):
    return (a[0] ** 2, math.sqrt(2) * a[0] * a[1], a[1] ** 2)


def rbf(a, b, gamma):
    return math.exp(-gamma * math.dist(a, b) ** 2)
```

With scikit-learn: `SVC(kernel="poly", degree=2)`, `SVC(kernel="rbf", gamma=0.5)` and `SVC(kernel="sigmoid")`. The default `gamma="scale"` uses 1 divided by (number of columns times the variance of the data).

## What the sighted picture shows

A famous picture: dots on a line, with a colour in the middle and another at both ends. Then the same dots lifted onto a curved bowl, the parabola y = x^2, where a flat line now cuts them apart. For RBF in two columns: islands of one colour around groups of dots, with smooth curved coastlines.

## When it goes wrong

- **gamma too large.** Each person is an island: overfitting.
- **gamma too small.** RBF becomes almost linear.
- **Large data.** Kernel SVMs compare every pair of people, so the work grows with the square of the rows. Beyond about 100000 rows, use a linear model or an approximation.
- **Unscaled columns.** Kernels depend on distances and dot products.

## The most important line

```python
return math.exp(-gamma * math.dist(a, b) ** 2)
```

Similarity that is 1 up close and fades with distance.

## Mental model to keep

### As a picture

People standing on a flat floor cannot be split by a straight rope. Now imagine the floor is a soft sheet, and the people at the ends are heavier, so the sheet sags under them. Seen from the side, they now stand lower than the people in the middle, and a level rope separates them. A kernel bends the floor without anyone having to move.

### As a rule, without a picture

The SVM only needs dot products. A kernel gives the dot product of hidden new columns. Polynomial: products of columns. RBF: closeness, with gamma for reach. Choose gamma and C together by cross-validation.

## If you get confused, explore it by touch

Lay seven coins in a row on a towel. Lift both ends of the towel so the middle sags. The middle coins slide down and the end coins stay high. A pencil laid level across the towel now separates them.

## Check yourself

1. What is the degree 2 polynomial kernel of (1, 1) and (2, 3), with c = 0?
2. Two points are at a squared distance of 2. What is the RBF kernel with gamma 1?
3. Why does the kernel trick save work?

### Answers

1. (2 + 3)^2 = 25.
2. e^-2 = 0.135.
3. It gives the dot product of the new columns without building them.

## Try next

- [Support vector regression and multi-class SVM](08-support-vector-regression-and-multi-class-svm.md)
