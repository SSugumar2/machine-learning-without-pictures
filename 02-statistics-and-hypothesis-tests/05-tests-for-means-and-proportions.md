# Tests for means and proportions

- **Category**: Statistics and hypothesis tests
- **Graphs used**: a bell curve, given as 100 people standing in order.
- **Prerequisites**: [The logic of a hypothesis test](03-the-logic-of-a-hypothesis-test.md), [Confidence intervals](02-confidence-intervals.md)
- **Code file**: [05-tests-for-means-and-proportions.py](../code/02-statistics-and-hypothesis-tests/05-tests-for-means-and-proportions.py)

## The idea in plain words

A **z test** measures how many standard errors a result is from what the null hypothesis expects, then reads the p-value from the bell curve.

- **One-sample z test:** a mean against a target, with the spread known.
- **One-proportion z test:** a share against a target share.
- **Two-proportion z test:** two shares against each other.

## The example we will use

- The tea stall's 10 cups, mean **149.5** ml, target **150**, machine spread known to be **2**.
- **45 of 100** customers ordered ginger tea. Is that different from half?
- Shop A: **45 of 100** ordered ginger tea. Shop B: **30 of 100**. Do the shops differ?

## The equation, piece by piece

```
one mean:        z = (mean - target) / (spread / sqrt(n))
one share:       z = (p - target) / sqrt(target (1 - target) / n)
two shares:      z = (p_A - p_B) / sqrt(pool (1 - pool) (1/n_A + 1/n_B)),   pool = all yes / all asked
two-tailed p = 2 * share of the bell curve beyond |z|
```

## The derivation

Why the pooled share: under the null, both shops share one true rate. The best guess for it combines both samples: 75 out of 200. The standard error of the difference then uses that one rate for both shops, and variances of independent groups add.

## Walkthrough with numbers

### The cups

z = -0.5 / (2 / sqrt 10) = **-0.7906**. Two-tailed p = **0.4292**: about 43 of 100 people on the bell curve stand further from the middle than 0.79. No evidence the cups are off target.

### Ginger tea in one shop

z = -0.05 / 0.05 = **-1**, p = **0.3173**. statsmodels agrees. 45 of 100 is not surprising if the true share is half.

### Two shops

- Pooled share **0.375**.
- z = **2.1909**, two-tailed p = **0.0285**. statsmodels agrees.
- One-tailed, if we had expected shop A to be higher: **0.0142**.

At alpha 0.05, the shops differ.

## The code

```python
z2 = (pa - pb) / math.sqrt(pool * (1 - pool) * (1 / 100 + 1 / 100))
p = 2 * stats.norm.cdf(-abs(z2))
```

## What the sighted picture shows

A bell curve with the observed z marked, and the two tails beyond it shaded, their total area being the p-value.

## When it goes wrong

- **Spread not known:** use a t test instead.
- **Small samples or shares near 0 or 1:** the bell curve is a poor guide; use an exact test.
- **Big samples** make tiny, unimportant differences significant: look at the size of the difference too.

## The most important line

```python
z = (149.5 - 150) / (2 / math.sqrt(10))
```

How many standard errors from what we expected.

## Mental model to keep

### As a picture

Your result is one person joining the line of 100 on the bell curve. The p-value is how many of the 100 stand further from the middle than they do.

### As a rule, without a picture

z = (observed - expected) / standard error. p = twice the tail beyond |z|. Two shares: pool them for the standard error.

## If you get confused, explore it by touch

Lay out 100 beads in the bell shape. Put a marker at your z. Count the beads beyond it on both sides: that count out of 100 is the p-value.

## Check yourself

1. Mean 52, target 50, spread 10, n 100. What is z?
2. 60 of 100 against a target of half. What is z?
3. Why pool the two shares?

### Answers

1. 2.
2. 2.
3. Under the null they share one rate, so both samples together estimate it best.

## Try next

- [t tests](06-t-tests.md)
