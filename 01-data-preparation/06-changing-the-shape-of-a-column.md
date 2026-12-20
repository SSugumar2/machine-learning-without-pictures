# Changing the shape of a column

- **Category**: Data preparation
- **Graphs used**: one histogram, described in words.
- **Prerequisites**: [Powers, the number e, and logarithms](../00-foundations/06-powers-e-and-logarithms.md), [Describing data with numbers](../00-foundations/14-describing-data-with-numbers.md)
- **Code file**: [06-changing-the-shape-of-a-column.py](../code/01-data-preparation/06-changing-the-shape-of-a-column.py)

## The idea in plain words

Incomes, house prices and city sizes have the same shape: most values are small and a few are huge. The histogram has a long tail to the right. Many models work better when a column is more balanced, because a few huge values no longer dominate.

A **transform** applies the same function to every value of a column. The order of the values stays the same, but the gaps between them change. Big values are pulled in more than small ones.

## The example we will use

The monthly incomes of seven people, in thousands of rupees:

```
20, 25, 30, 35, 40, 60, 200
```

The skewness is **1.88**: a strong tail to the right.

## The equation, piece by piece

```
log:          log(x)            only for x above 0
log plus 1:   log(1 + x)        allows x = 0
square root:  x^0.5
Box-Cox:      (x^lambda - 1) / lambda,  and log(x) when lambda = 0
Yeo-Johnson:  a version of Box-Cox that also accepts 0 and negative values
```

- **lambda** chooses how strongly to pull. 1 changes nothing but a shift. 0.5 is like the square root. 0 is the log. Below 0 pulls even harder than the log.
- Box-Cox and Yeo-Johnson **choose lambda for you**: the value that makes the column most like a normal distribution.

## The derivation

### Why the log pulls large values together

1. The log turns multiplying into adding: log(a times b) = log(a) + log(b).
2. So two values with the **same ratio** get the **same gap**.
3. 20 to 40 is a doubling, and so is 200 to 400. Both gaps become log(2) = **0.693**.
4. Before, the first gap was 20 and the second was 200.

So after the log, the column measures "how many times larger", not "how much larger".

### Why Box-Cox with lambda 0 means the log

1. Take a value of lambda very near 0, such as 0.001.
2. For 25: (25^0.001 - 1) / 0.001 = **3.224**.
3. The natural log of 25 is **3.219**.
4. The smaller lambda gets, the closer the two become. That is why the formula uses the log at exactly 0.

## Walkthrough with numbers

### The log

The incomes become 3.00, 3.22, 3.40, 3.56, 3.69, 4.09 and 5.30.

- The gap from 20 to 25 was 5, and is now 0.22.
- The gap from 60 to 200 was 140, and is now 1.20.

The huge gap shrank a lot and the small gap only a little. The skewness falls:

- raw: **1.88**
- square root: **1.65**
- log: **1.24**
- Box-Cox: **0.23**

### Box-Cox

The best lambda for this column is **-0.92**. It pulls harder than the log, because one value is so far out. For the single value 25, lambda 1 gives 24, lambda 0.5 gives 8, and lambda 0 gives 3.219.

### Yeo-Johnson for negative values

Box-Cox needs values above 0. Yeo-Johnson does not. With lambda 0.5:

- -3 becomes **-4.667**
- 0 becomes **0**
- 3 becomes **2**
- 8 becomes **4**

Large positive values are pulled in, and negative values are treated with a mirrored rule.

### Going back

Predictions made on the log scale must be turned back with e^x. The log of 35, turned back, is 35 again.

But **averages do not survive the trip**. The mean of the logs, turned back, is **42.5**. The mean of the raw incomes is **58.6**. The first one is called the geometric mean. So a model trained on log(income) predicts something closer to a typical value than to the average.

### Polynomial features

Making new columns from powers, such as x^2 and x^3, is also a change of shape. It lets a straight model bend. See [Polynomial regression](../06-regression-models/04-polynomial-regression.md).

## The code

```python
import math


def skew(v):
    n = len(v)
    m = sum(v) / n
    sd = math.sqrt(sum((a - m) ** 2 for a in v) / n)
    return sum((a - m) ** 3 for a in v) / n / sd ** 3


def box_cox(v, lam):
    if lam == 0:
        return [math.log(a) for a in v]
    return [(a ** lam - 1) / lam for a in v]


def yeo_johnson(a, lam):
    if a >= 0:
        return math.log(a + 1) if lam == 0 else ((a + 1) ** lam - 1) / lam
    return -math.log(1 - a) if lam == 2 else -((1 - a) ** (2 - lam) - 1) / (2 - lam)
```

With scikit-learn: `PowerTransformer(method="box-cox")` or `method="yeo-johnson"`, and `FunctionTransformer(np.log1p)`. SciPy has `stats.boxcox`, which also returns the chosen lambda.

## What the sighted picture shows

Two histograms. Before: a tall heap of bars on the left and one lonely bar far to the right, with a long empty stretch between. After the log: the bars stand closer together, and the heap looks more like a hill with two sides.

## When it goes wrong

- **The log of 0 or a negative number.** It does not exist. Use log(1 + x) or Yeo-Johnson.
- **Forgetting to turn predictions back.** A predicted log income of 3.5 is not 3.5 thousand rupees.
- **Expecting the mean back.** e to the mean of the logs is the geometric mean, which is smaller.
- **Learning lambda on all the data.** It is a learned number like a mean. Learn it on the training rows only.
- **Trees.** They only care about the order of values, so a transform changes nothing for them.

## The most important line

```python
return [(a ** lam - 1) / lam for a in v]
```

One knob, lambda, from no change to a strong pull.

## Mental model to keep

### As a picture

Think of loudness. A whisper and a normal voice are very different to the ear, but a jet engine and a slightly louder jet engine sound almost the same. Your ear hears ratios, not amounts. The log makes a column listen the same way.

### As a rule, without a picture

Long right tail: try the log, or log(1 + x) with zeros. Negative values: Yeo-Johnson. Let Box-Cox choose the strength. Learn on training rows, and turn predictions back with the opposite function.

## If you get confused, explore it by touch

Fold a long strip of paper in half again and again. Each fold halves the length. A metre needs about 7 folds to become a centimetre, and a centimetre needs only 3 more to become 1 millimetre. Counting folds is like the log: the huge length and the small length become close numbers.

## Check yourself

1. What is log10(1000) minus log10(100)?
2. What is the Box-Cox value of 9 with lambda 0.5?
3. Why does the log not help a decision tree?

### Answers

1. 1.
2. (3 - 1) / 0.5 = 4.
3. Trees only use the order of the values, and the log keeps the order.

## Try next

- [Unequal classes](07-unequal-classes.md)
