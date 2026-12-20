# Underfitting, overfitting, bias and variance

- **Category**: Data preparation
- **Graphs used**: two, as lists. The first has the size of the training set on x; the second has the flexibility of the model on x.
- **Prerequisites**: [Polynomial regression](../06-regression-models/04-polynomial-regression.md), [Probability by counting people](../00-foundations/16-probability-by-counting.md)
- **Code file**: [11-underfitting-overfitting-bias-and-variance.py](../code/01-data-preparation/11-underfitting-overfitting-bias-and-variance.py)

## The idea in plain words

A model can be wrong in two different ways.

- **Bias:** it is too simple, so it is wrong in the same way every time. A straight line through a curve. This is **underfitting**.
- **Variance:** it is too flexible, so it follows the accidents of its particular training data. Give it slightly different data and it changes a lot. This is **overfitting**.

A third part of the error, the **noise**, comes from the data themselves and no model can remove it. This file splits the error into these three parts with real numbers.

## The example we will use

The truth is **y = x^2**. We measure it at x = -1, -0.5, 0, 0.5 and 1, with random noise of standard deviation 0.3, so the noise variance is 0.09.

We draw 2000 different training sets of these five points, fit models of degree 0, 1, 2 and 4 to each, and look at their predictions at **x = 0.8**. The true value there is 0.64.

## The equation, piece by piece

```
expected error = bias^2 + variance + noise
```

**Read aloud:** "the expected squared error equals the bias squared, plus the variance, plus the noise."

- **bias** = (average prediction over many training sets) minus (truth). How wrong the model is on average.
- **variance** = the average squared distance of the predictions from their own average. How much the model changes between training sets.
- **noise** = the variance of the data around the truth. Here 0.09.

## The derivation

Let f be the truth at a point, p the prediction of one trained model, and P the average prediction over all training sets. The real y is f plus noise e, with mean 0.

1. The error is `(y - p)^2 = (f + e - p)^2`.
2. Write `f - p` as `(f - P) + (P - p)`.
3. So the error is `( (f - P) + (P - p) + e )^2`.
4. Multiply it out and take the average over training sets and noise.
5. The squares give `(f - P)^2`, which is the bias squared; the average of `(P - p)^2`, which is the variance; and the average of `e^2`, which is the noise.
6. The mixed terms vanish. The average of `P - p` is 0, by the definition of P. The average of e is 0, and the noise is independent of the model.
7. What remains: **bias^2 + variance + noise**.

## Walkthrough with numbers

### Splitting the error at x = 0.8

How to read this table: each row is one model. The columns give the bias squared, the variance, and the total expected error including the noise of 0.09. The first row says: a constant model has a bias squared of 0.0193, a variance of 0.0178, and a total of 0.127.

| degree | bias squared | variance | total |
|---|---|---|---|
| 0 | 0.0193 | 0.0178 | 0.127 |
| 1 | 0.0183 | 0.0404 | 0.149 |
| 2 | 0.0000 | 0.0422 | 0.132 |
| 4 | 0.0001 | 0.1339 | 0.224 |

- **Degree 0** always predicts about 0.5, the mean of the true values, instead of 0.64. Wrong every time: bias.
- **Degree 1** is no better on bias. A line through a symmetric valley is flat. And it moves more with the data.
- **Degree 2** has the right shape. Bias is gone, and the variance is still modest.
- **Degree 4** passes through all five points and copies the noise. Bias is zero, but its variance is three times larger.

So the best total is not where the bias is smallest. It is where the sum is smallest.

### The learning curve

Now fix the model at degree 4 and change how much data it gets. For each size, the first number is the error on its own training data, and the second is the expected error on new data.

- 6 points: training **0.006**, new data **3.695**
- 10 points: 0.040 and 0.118
- 20 points: 0.067 and 0.136
- 100 points: 0.095 and 0.094
- 1000 points: 0.093 and 0.091

With few points, the training error is tiny and the new-data error is huge: overfitting. With more data, the two errors come together near the noise level of 0.09. **More data cures variance.** It does not cure bias: a degree 0 model would keep missing the shape of the valley, however much data it got.

### Reading the two errors

- Both errors high and close together: **underfitting**. Use a more flexible model or better features.
- Training error low, new-data error much higher: **overfitting**. Get more data, use a penalty, or use a simpler model.
- Both low and close: good.

The validation curve, with the flexibility on x, was already shown in [Polynomial regression](../06-regression-models/04-polynomial-regression.md): the training error falls all the way, and the new-data error forms a valley.

## The code

```python
def truth(x):
    return x * x


def fit(xs, ys, degree):
    rows = [[x ** k for k in range(degree + 1)] for x in xs]
    k = degree + 1
    return solve([[sum(a[i] * a[j] for a in rows) for j in range(k)] for i in range(k)], [sum(a[i] * y for a, y in zip(rows, ys)) for i in range(k)])


def predict(w, x):
    return sum(c * x ** k for k, c in enumerate(w))


def bias_and_variance(degree, at, sets=2000, seed=1):
    rng = random.Random(seed)
    xs = [-1, -0.5, 0, 0.5, 1]
    guesses = []
    for _ in range(sets):
        ys = [truth(x) + rng.gauss(0, 0.3) for x in xs]
        guesses.append(predict(fit(xs, ys, degree), at))
    mean = sum(guesses) / sets
    return (mean - truth(at)) ** 2, sum((g - mean) ** 2 for g in guesses) / sets
```

With scikit-learn: `learning_curve` and `validation_curve` in `sklearn.model_selection`.

## What the sighted picture shows

The classic picture is a target board with four panels. Low bias and low variance: the hits are tight in the centre. Low bias and high variance: spread all over, but centred. High bias and low variance: a tight group, but off to one side. High bias and high variance: spread out and off to one side.

The learning curve is two lines with the training size on x: the training error rising from near 0, and the new-data error falling from high up. They meet near the noise level.

## When it goes wrong

- **Only looking at training error.** It always rewards more flexibility.
- **Adding data to a biased model.** It will not help. Change the model.
- **Adding complexity to an overfitted model.** It makes it worse.
- **Forgetting the noise.** No model can go below it. If the error is already near the noise, stop.

## The most important line

```python
return (mean - truth(at)) ** 2, sum((g - mean) ** 2 for g in guesses) / sets
```

Bias asks where the predictions are on average. Variance asks how much they scatter around that.

## Mental model to keep

### As a picture

Archers shooting at a target. A biased archer has a bent bow: the arrows land close together, but always to the left. An archer with high variance has a shaking hand: the arrows land around the centre, but far apart. The wind blows on everyone equally: that is the noise.

### As a rule, without a picture

Error = bias squared + variance + noise. Simple models: high bias. Flexible models: high variance. More data lowers variance only. Compare training and new-data errors to know which problem you have.

## If you get confused, explore it by touch

Drop ten coins from the same height onto a small plate, first with a steady hand, then with your hand moving slightly each time. With the steady hand the coins land close together; if you held your hand off-centre, they are all off-centre together. With the moving hand they spread around.

## Check yourself

1. Bias squared is 0.01, variance 0.04, and noise 0.09. What is the expected error?
2. The training error is 0.01 and the new-data error is 0.5. Which problem is it?
3. Will more data help a model that underfits?

### Answers

1. 0.14.
2. Overfitting: high variance.
3. No. It needs a more flexible model or better features.

## Try next

- [Sampling and the central limit theorem](../02-statistics-and-hypothesis-tests/01-sampling-and-the-central-limit-theorem.md)
- [Regression metrics](../04-measuring-a-model/01-regression-metrics.md)
