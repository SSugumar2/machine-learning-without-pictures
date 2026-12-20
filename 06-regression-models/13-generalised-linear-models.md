# Generalised linear models

- **Category**: Regression models
- **Graphs used**: none. Three functions are compared as lists.
- **Prerequisites**: [Logistic regression](10-logistic-regression.md), [Maximum likelihood](../00-foundations/18-maximum-likelihood.md), [Probability distributions](../00-foundations/17-probability-distributions.md)
- **Code file**: [13-generalised-linear-models.py](../code/06-regression-models/13-generalised-linear-models.py)

## The idea in plain words

You know linear regression and logistic regression, and you will soon meet Poisson regression. They look like three different methods. In truth they are **one method with three settings**.

A generalised linear model, GLM, has three parts. Choose each of them, and you get a model that fits your kind of data:

1. **A score:** a line, as always.
2. **A link:** how the score becomes a mean.
3. **A family:** how the real values scatter around the mean.

## The example we will use

Three small data sets, one for each kind of answer:

- **Any number:** km 1 to 4, fares 40, 70, 70, 90
- **Yes or no:** hours 1 to 6, results 0, 0, 1, 0, 1, 1
- **Counts:** 0 to 4 advertising boards, and 1, 3, 2, 7, 9 phone calls

## The equation, piece by piece

```
score    = w1 * x1 + w2 * x2 + ... + b
mean     = inverse link of the score
y        follows the family, with this mean
```

**Read aloud:** "The score is a line. The mean is the inverse link of the score. And y follows the chosen family around this mean."

- The **link** goes from the mean to the score. The **inverse link** goes from the score to the mean. Books name the model after the link.

How to read this table: each row is one kind of data. The first row says: for any number, take the normal family and the identity link, and you have linear regression.

| kind of y | family | link | model |
|---|---|---|---|
| any number | normal | identity | linear regression |
| yes or no | Bernoulli | logit | logistic regression |
| counts | Poisson | log | Poisson regression |
| positive amounts | gamma | log | gamma regression |

**Identity** means: leave it as it is.

### What the three inverse links do

For the scores -2, 0, 1 and 3:

- identity: -2, 0, 1, 3. Anything is possible.
- logit: 0.119, 0.5, 0.731, 0.953. Always between 0 and 1.
- log: 0.135, 1, 2.718, 20.086. Always above 0.

So the link guarantees that the mean is **possible** for this kind of data. A count can never be predicted as -2.

## How it learns

```
gradient for w_j = sum of (mean_i - y_i) * x_ij
```

**This is the same line for all three.** Predicted minus true, times the input. You have already seen it twice and may have wondered. Here is the reason.

## The derivation

1. Many families can be written in one common form. Minus the log of the probability is `A(score) - y*score + something without the weights`. Here A is a function that belongs to the family.
   - Normal, with spread 1: A is `score^2 / 2`.
   - Bernoulli: A is `log(1 + e^score)`.
   - Poisson: A is `e^score`.
2. Take the slope for the score: `A'(score) - y`.
3. Calculate A' for each:
   - Normal: `score`
   - Bernoulli: `e^score / (1 + e^score)`, which is the sigmoid
   - Poisson: `e^score`
4. These are exactly the three inverse links. So **`A'(score)` is the mean**.
5. The slope for the score is therefore always `mean - y`.
6. The score's own slope for w_j is x_j. By the chain rule: **`(mean - y) * x_j`**.

A link that fits in this way is called the **natural** or canonical link. Other links are allowed, but then the formula gets an extra factor.

### Solving it quickly

GLMs are usually solved with Newton's method. Its bending needs the second slope of A, which is the variance of the family:

- normal: 1
- Bernoulli: mean times (1 - mean)
- Poisson: the mean

Each step is a weighted least squares problem, with these variances as weights. So the method is called **iteratively reweighted least squares**, IRLS. For the normal family all weights are 1, and one step is enough. This is why linear regression has an exact formula and the others do not.

## Walkthrough with numbers

One function, `fit`, solves all three. Only the name of the link changes.

- **identity** on the fares: intercept **30**, slope **15**. After a single step.
- **logit** on the results: **-4.249** and **1.214**. The same as in our logistic regression.
- **log** on the calls: **0.237** and **0.502**. The next walkthrough explains this one.

### What does a weight mean?

It depends on the link.

- **identity:** 1 more of x **adds** w to the mean.
- **logit:** 1 more of x **multiplies the odds** by e^w.
- **log:** 1 more of x **multiplies the mean** by e^w.

For the calls: e^0.502 = 1.65. Each advertising board multiplies the expected calls by 1.65.

### How good is it?

In place of the sum of squares, GLMs use the **deviance**: 2 times the difference between the log-likelihood of a perfect model and of yours. For the normal family with spread 1 it is the sum of squares again. Smaller is better. To compare models with different numbers of weights, use AIC: 2 times the number of weights, minus 2 times the log-likelihood.

## The code

```python
def predict(rows, w, link):
    return [LINKS[link](sum(a * b for a, b in zip(row, w))) for row in rows]


def gradient(rows, ys, w, link):
    """The same line for all three, with their natural links."""
    means = predict(rows, w, link)
    return [sum((m - y) * row[j] for m, y, row in zip(means, ys, rows)) for j in range(len(w))]


def fit(rows, ys, link, steps=30):
    """Newton steps: the spread of each family is its weight."""
    spread = {"identity": lambda m: 1.0, "logit": lambda m: m * (1 - m), "log": lambda m: m}[link]
    w = [0.0] * len(rows[0])
    for _ in range(steps):
        s = [spread(m) for m in predict(rows, w, link)]
        k = len(w)
        bend = [[sum(v * row[i] * row[j] for v, row in zip(s, rows)) for j in range(k)] for i in range(k)]
        move = solve(bend, gradient(rows, ys, w, link))
        w = [a - b for a, b in zip(w, move)]
    return w
```

`LINKS` is a small table with the three functions, and `solve` is in `common.py`. In statsmodels:

```python
import statsmodels.api as sm

model = sm.GLM(y, sm.add_constant(x), family=sm.families.Poisson()).fit()
print(model.summary())
```

## What the sighted picture shows

Three graphs side by side. Left: a straight line with dots scattered evenly around it. Middle: an S curve between two rows of dots at 0 and 1. Right: a curve that rises more and more steeply, with dots that scatter more where it is high. Below each one is the same straight line: the score.

## When it goes wrong

- **The wrong family.** Counts with a normal family can give negative predictions, and the same spread is assumed for small and large counts.
- **Taking the log of y in place of a log link.** `log(y)` with linear regression models the mean of the logs. A GLM with a log link models the log of the mean. These are different, and the first one fails when y is 0.
- **The intercept is forgotten.** statsmodels does not add it by itself. Use `add_constant`.
- **The spread does not fit the family.** See [Negative binomial and zero-inflated regression](15-negative-binomial-and-zero-inflated-regression.md).

## The most important line

```python
return [sum((m - y) * row[j] for m, y, row in zip(means, ys, rows)) for j in range(len(w))]
```

Predicted minus true, times the input. One line for the whole family.

## Mental model to keep

### As a picture

A kitchen machine with one motor and several attachments. The motor is the score, always the same line. You put on the attachment that fits the job: one lets everything through, one keeps the result between 0 and 1, and one keeps it above 0. The family says how unevenly the machine works.

### As a rule, without a picture

Score, link, family. Any number: identity and normal. Yes or no: logit and Bernoulli. Counts: log and Poisson. With the natural link, the gradient is always predicted minus true, times the input.

## If you get confused, explore it by touch

Take three containers and the same water. An open bowl can overflow anywhere: identity. A closed bottle holds from empty to full and no more: logit. A very tall glass starts at the bottom and has no top: log.

## Check yourself

1. The score is 2, with a log link. What is the mean?
2. Which link and family do you choose for "did the customer buy?"
3. Why can linear regression be solved in one step, and logistic regression not?

### Answers

1. e^2 = 7.39.
2. Logit and Bernoulli.
3. The weights in Newton's method are all 1 for the normal family. For the others they depend on the mean, which depends on the solution.

## Try next

- [Poisson regression](14-poisson-regression.md)
