# Discriminant analysis

- **Category**: Neighbours, probability and margins
- **Graphs used**: values on one line, and one direction in a room.
- **Prerequisites**: [Naive Bayes](03-naive-bayes.md), [Probability distributions](../00-foundations/17-probability-distributions.md)
- **Code file**: [04-discriminant-analysis.py](../code/07-neighbours-probability-and-margins/04-discriminant-analysis.py)

## The idea in plain words

Gaussian naive Bayes gave each class a bell curve. Discriminant analysis does the same, but lets the columns be correlated. There are two kinds:

- **Linear discriminant analysis, LDA:** all classes share one spread. The boundary between classes is a straight rule.
- **Quadratic discriminant analysis, QDA:** each class has its own spread. The boundary can curve, and can even come in two pieces.

LDA can also squeeze many columns into a few directions that separate the classes best. That use is called **Fisher's discriminant**.

## The example we will use

One column, two classes:

- **Class A:** 1, 2, 3. Mean **2**.
- **Class B:** 5, 7, 9. Mean **7**.

Class B is more spread out than class A. Both classes are equally common.

## The equation, piece by piece

### The bell curve of each class

```
height = (1 / square root of (2 * pi * variance)) * e^( -(x - mean)^2 / (2 * variance) )
```

Choose the class whose curve is higher at x, times its prior.

### LDA

All classes use one **pooled variance**: all squared distances from each class's own mean, divided by the number of rows.

The comparison of two classes becomes:

```
log( height of B / height of A ) = (mean B - mean A) / variance * x  -  (mean B^2 - mean A^2) / (2 * variance)
```

A straight line in x.

### QDA

Each class keeps its own variance. The comparison is then a quadratic in x: it contains x^2.

## The derivation

Why LDA's rule is a straight line:

1. Take the log of each curve: -0.5 log(2 pi v) - (x - m)^2 / (2v).
2. Subtract A's log from B's. With the same v, the first parts cancel.
3. Expand (x - m)^2 = x^2 - 2mx + m^2. The x^2 / (2v) parts are the same for both classes and cancel too.
4. What is left: (m_B - m_A) x / v - (m_B^2 - m_A^2) / (2v). A straight line.

With QDA, the variances differ, so the x^2 parts do not cancel. The rule is a quadratic, which can be zero at **two** places.

## Walkthrough with numbers

### LDA

- Squared distances from their own means: class A gives 1 + 0 + 1 = 2, class B gives 4 + 0 + 4 = 8.
- Pooled variance: 10 / 6 = **1.667**.
- The log ratio: (7 - 2) / 1.667 = **3** times x, minus (49 - 4) / (2 times 1.667) = **13.5**.
- So the rule is **3x - 13.5**. It is zero at **x = 4.5**, exactly halfway between the means.

At x = 4, the rule gives **-1.5**, so A is more likely. The chance of A is **0.818**.

Some books divide the pooled squares by the number of rows minus the number of classes, 4 here, instead of 6. That changes the chances, not the boundary. scikit-learn divides by the number of rows.

### QDA

- Variance of A: 2 / 3 = **0.667**. Variance of B: 8 / 3 = **2.667**.
- The rule becomes 0.562 x^2 - 0.375 x - 6.881.
- It is zero at **-3.18** and at **3.85**.

So QDA says:

- Below -3.18: **B**.
- From -3.18 to 3.85: **A**.
- Above 3.85: **B**.

At x = 4, the chance of A is only **0.35**, while LDA said 0.818. QDA knows B is widely spread, so B's curve reaches further.

And at x = -5, far below everything, QDA says **B**. That sounds odd, but B's curve is wider, so it is less thin there than A's. Far from all data, both models are guessing.

### Fisher's direction

In two columns:

- **Class A:** (1, 2), (2, 3), (3, 3)
- **Class B:** (5, 4), (6, 6), (7, 5)

Fisher looks for the one direction where, after projecting the points onto it, the classes are far apart compared with their spread. The direction is the inverse of the within-class scatter times the difference of the means. Here it is **(1, 0.222)**: mostly along x, with a little of y.

Projected onto it, class A lands at **1.44, 2.67, 3.67** and class B at **5.89, 7.33, 8.11**. Two columns became one, and the classes do not overlap. With K classes, LDA gives at most K - 1 such directions.

## The code

```python
import math


def normal(x, m, var):
    return math.exp(-(x - m) ** 2 / (2 * var)) / math.sqrt(2 * math.pi * var)


def lda_score(x, m, var):
    return x * m / var - m * m / (2 * var)
```

With scikit-learn: `LinearDiscriminantAnalysis` and `QuadraticDiscriminantAnalysis`. Their chances at x = 4 match: **0.818** and **0.35**. `LinearDiscriminantAnalysis(n_components=1).fit_transform(X, y)` gives the Fisher projection.

## What the sighted picture shows

Two bell curves on one axis: a narrow one around 2 and a wide, flatter one around 7. For LDA they are drawn the same width, and they cross once, at 4.5. For QDA, the wide curve rises above the narrow one twice, once on each side. In two columns, LDA's boundary is a straight line and QDA's a curve such as an ellipse or a parabola.

## When it goes wrong

- **Classes that are not bell-shaped**, such as a class in two separate groups.
- **QDA with few rows.** Each class needs its own covariance, which needs much data with many columns.
- **More columns than rows.** The covariance cannot be inverted. Use shrinkage, `solver="lsqr", shrinkage="auto"`.
- **Trusting QDA far from the data.** Its surprising answers there mean nothing.

## The most important line

```python
return x * m / var - m * m / (2 * var)
```

With one shared spread, every class gets a straight-line score.

## Mental model to keep

### As a picture

Two lamps on a long table, one with a narrow beam and one with a wide beam. At each point on the table, whichever lamp shines brighter wins. If both have the same beam, the border is halfway between them: LDA. If one beam is wider, it can win near its own lamp and also far away on the other side: QDA.

### As a rule, without a picture

A bell curve per class. Shared spread: LDA, straight boundary, halfway for equal spreads and priors. Own spreads: QDA, curved boundary. Fisher: project onto the direction that separates the means best compared with the spread.

## If you get confused, explore it by touch

Pour a small heap of sand at one end of a ruler, and a wide, flat heap at the other. Slide a finger along the ruler and feel which heap is higher. Near the middle of the narrow heap it wins; beyond it, on the far side, the wide heap's low edge is still there.

## Check yourself

1. LDA with equal priors, means 10 and 20, and the same variance. Where is the boundary?
2. Why can QDA have two boundaries in one column?
3. With 3 classes, how many Fisher directions are there at most?

### Answers

1. 15.
2. Its rule contains x squared, and a quadratic can be zero twice.
3. 2.

## Try next

- [Support vector machine: the widest street](05-support-vector-machine-the-widest-street.md)
