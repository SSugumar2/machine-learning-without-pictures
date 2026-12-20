# Bayesian linear regression

- **Category**: Regression models
- **Graphs used**: none. Beliefs are given as a middle and a spread.
- **Prerequisites**: [Simple linear regression](01-simple-linear-regression.md), [Maximum likelihood and maximum a posteriori](../00-foundations/18-maximum-likelihood.md), [Ridge regression (L2)](05-ridge-regression-l2.md)
- **Code file**: [09-bayesian-linear-regression.py](../code/06-regression-models/09-bayesian-linear-regression.py)

## The idea in plain words

Ordinary regression gives one line and says nothing about how sure it is. Bayesian regression gives a **belief**: "the slope is probably near 13, and almost certainly between 7 and 19."

It starts with what you believed before seeing the data. Each example then changes this belief a little. With few data, your first belief counts a lot. With many data, it hardly matters.

## The example we will use

The four auto rides, measured from their averages (2.5 km and 67.5 rupees), so that only the slope is unknown:

- Ride A: distance -1.5, fare -27.5
- Ride B: -0.5 and 2.5
- Ride C: 0.5 and 2.5
- Ride D: 1.5 and 22.5

**What we believe before:** "In my town autos charge about 10 per km, give or take 5." So the middle is 10 and the spread is 5, which is a variance of 25.

**The noise:** single fares scatter around the line with a variance of 75. We take this as known, to keep the example small.

## The equation, piece by piece

```
sureness = 1 / variance
sureness_after = sureness_before + x^2 / noise
middle_after   = (sureness_before * middle_before + (x^2 / noise) * (y / x)) / sureness_after
```

**Read aloud:** "the sureness afterwards is the sureness before, plus x squared over the noise. The new middle is the average of the old middle and the slope of this ride, weighted by their sureness."

- **sureness** is the opposite of the variance. Its real name is **precision**. A small variance means a large sureness.
- **y / x** is the slope that this ride alone would suggest.
- **x^2 / noise** is how sure this one ride is. A ride far from the average distance tells more about the slope than one near it.

The words for the three beliefs: the **prior** is the belief before, the **likelihood** is what the data say, and the **posterior** is the belief after.

## The derivation

1. The prior for the slope m is normal, with middle m0 and variance v0. Minus its log is `(m - m0)^2 / (2*v0)`, plus a constant.
2. One ride: y is normal around m times x, with variance s. Minus the log is `(y - m*x)^2 / (2*s)`.
3. By Bayes' rule the posterior is their product, so the logs are added.
4. Both parts are parabolas in m. The sum of two parabolas is again a parabola. So the posterior is **again normal**.
5. The bending of the sum is the sum of the bendings: `1/v0 + x^2/s`. This is the new sureness.
6. The lowest point: set the slope to 0: `(m - m0)/v0 - x*(y - m*x)/s = 0`.
7. Put the terms with m on one side: `m * (1/v0 + x^2/s) = m0/v0 + x*y/s`.
8. Divide: this is the new middle. Since `x*y = x^2 * (y/x)`, it is exactly the weighted average above.

### Ridge is the same thing

Take the prior middle 0. Step 6 then says: make `sum of (y - m*x)^2 + (s/v0) * m^2` as small as possible. That is ridge regression with **lambda = noise / prior variance**. Here it is 75 / 25 = 3, and both methods give a slope of 9.375. So a ridge penalty is a belief: "the weights are probably near 0".

## Walkthrough with numbers

How to read this table: each row is one moment. The columns give the slope that the new ride alone suggests, the middle of our belief after it, and its spread. The second row says: ride A alone suggests 18.33, and after it we believe 13.57, give or take 3.78.

| after | slope of this ride | middle | spread |
|---|---|---|---|
| nothing yet | none | 10 | 5 |
| ride A | 18.33 | 13.57 | 3.78 |
| ride B | -5 | 12.73 | 3.69 |
| ride C | 5 | 12.39 | 3.61 |
| ride D | 15 | 13.12 | 3.06 |

- **Ride A** is far from the average distance, so it speaks loudly. The middle moves from 10 to 13.57.
- **Ride B** suggests -5, which is absurd. But it is close to the average, so its voice is weak, and the middle moves by less than 1.
- **Ride D** is again loud.
- **The spread becomes smaller with every ride**, even when the rides disagree. (The noise was taken as known.)

The order of the rides does not matter. From D to A, the end is the same.

**The result:** the slope is 13.12, with a spread of 3.06. With a probability of 95 percent it is between **7.1 and 19.1**.

Least squares said 15. The prior said 10. The answer lies between them, nearer to the data.

### How strong is the prior?

- Very strong belief, variance 1: middle **10.31**. The data hardly count.
- Our belief, variance 25: **13.12**.
- Very weak belief, variance 10000: **14.99**. Nearly least squares.

And with ten times as much data of the same kind, our belief ends at **14.72**, with a spread of 1.42. Data win in the end.

### Predictions with their own uncertainty

There are two sources of doubt: we do not know the line exactly, and each fare scatters around it.

- **At 2.5 km**, the average distance: fare 67.5. Doubt about the line 0. With the noise: 8.66.
- **At 4 km:** 87.19. Doubt about the line 4.59. Together 9.8.
- **At 10 km:** 165.94. Doubt about the line **22.96**. Together 24.54.

The further we go from the data, the less sure the model is, and **it says so itself**. Ordinary regression gives a number for 10 km with the same straight face as for 3 km.

At the average distance the doubt about the line is exactly 0 only because we took the average fare as known. A full model would have some doubt there too.

## The code

```python
def update(mean, variance, x, y, noise):
    """One ride changes the belief about the slope."""
    sure_before = 1 / variance
    sure_ride = x * x / noise
    sure_after = sure_before + sure_ride
    new_mean = (sure_before * mean + sure_ride * (y / x)) / sure_after
    return new_mean, 1 / sure_after


def posterior(mean, variance, xs, ys, noise):
    for x, y in zip(xs, ys):
        mean, variance = update(mean, variance, x, y, noise)
    return mean, variance
```

With scikit-learn: `BayesianRidge`, which also estimates the noise and the strength of the prior. For larger models there are PyMC and Stan.

## What the sighted picture shows

In place of one line, many thin lines are drawn. All of them pass near the middle of the data, and they spread apart to the left and the right, like a bundle of straws held in the middle. Often a shaded band shows the 95 percent range: narrow in the middle and wider towards both ends.

The belief about the slope is drawn as a bell that becomes narrower and taller after each ride.

## When it goes wrong

- **A prior that is too sure and wrong.** Then it takes a great deal of data to correct it. If you are unsure, choose a wide prior.
- **A prior made after looking at the data.** That uses the data twice.
- **The wrong noise.** If it is assumed too small, the model believes too strongly in every ride. Let the program estimate it.
- **The 95 percent range depends on the model.** If the truth is a curve, the range around a line is wrong, however narrow it looks.

## The most important line

```python
new_mean = (sure_before * mean + sure_ride * (y / x)) / sure_after
```

The new belief is an average of the old belief and the new evidence, each weighted by how sure it is.

## Mental model to keep

### As a picture

You ask people for the way. At first you have a feeling: "probably north". One person, who sounds certain, says north-east, and you turn a lot. Another, who mumbles, says west, and you hardly turn at all. With every answer you become surer. After a hundred people, your first feeling no longer matters.

### As a rule, without a picture

Surenesses add. Middles are averaged, weighted by sureness. A prior at 0 is ridge. Far from the data, the doubt grows.

## If you get confused, explore it by touch

Put a heap of 4 beans at the place 10 on a ruler, as your belief. Put 7 beans at the place 15, for the data. Balance the ruler on one finger: the point of balance is near 13, closer to the larger heap. That is the new middle.

## Check yourself

1. The old middle is 10 with sureness 4, and the new evidence says 20 with sureness 1. What is the new middle?
2. What happens to the spread after each new example, if the noise is known?
3. Which prior belongs to lambda = 0 in ridge?

### Answers

1. (40 + 20) / 5 = 12.
2. It becomes smaller.
3. An endlessly wide one: no belief at all. The result is least squares.

## Try next

- [Logistic regression](10-logistic-regression.md)
