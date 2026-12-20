# Negative binomial and zero-inflated regression

- **Category**: Regression models
- **Graphs used**: none. Distributions are given as lists.
- **Prerequisites**: [Poisson regression](14-poisson-regression.md)
- **Code file**: [15-negative-binomial-and-zero-inflated-regression.py](../code/06-regression-models/15-negative-binomial-and-zero-inflated-regression.py)

## The idea in plain words

Poisson regression is strict: the variance must equal the mean. Real counts often break this rule in one of two ways.

- **They scatter too much.** Some days are quiet and some are wild. Use the **negative binomial**.
- **There are too many zeros.** Some cases could never have been anything else. Use a **zero-inflated** model.

In both cases the wrong model does not only fit badly. It makes you **too sure**.

## The example we will use

**Complaints** per day at a help desk:

- Five weekdays: 1, 0, 2, 9, 3. Mean 3, variance 10.
- Five weekend days: 4, 0, 12, 3, 11. Mean 6, variance 22.

Is the weekend really worse?

**Fishing:** visitors of a park were asked how many fish they caught. Half of them did not fish at all.

## The equation, piece by piece

### Negative binomial

```
log(mean) = w * x + b
variance  = mean + alpha * mean^2
```

**Read aloud:** "the log of the mean is a line, as in Poisson. The variance is the mean plus alpha times the mean squared."

- **alpha** is the extra spread. It is learned together with the weights. With alpha = 0 we are back at Poisson.

### Zero-inflated Poisson

```
P(0) = never + (1 - never) * e^(-mean)
P(k) = (1 - never) * Poisson probability of k,  for k = 1, 2, 3, ...
```

- **never** is the share of cases that can only give 0: the visitors who did not fish.
- The rest follow an ordinary Poisson distribution. They can also have 0, by bad luck.

Each of the two parts may have its own line with its own inputs. `never` gets a logistic one.

## The derivation

### Where does the extra variance come from?

1. Suppose every day has its own hidden mood, a factor g. Its average is 1 and its variance is alpha.
2. On a day with mood g, the count is Poisson with mean `g * mean`.
3. The variance has two sources. The first is the Poisson noise for a given mood. On average it is `mean`.
4. The second is the change of the mood itself. `g * mean` has the variance `mean^2 * alpha`.
5. Add them: **`mean + alpha * mean^2`**.

If the mood follows a gamma distribution, the counts follow exactly the negative binomial. So it is **Poisson with a changing mood**.

### The mean of a zero-inflated model

A share `never` gives 0, and the others give `mean` on average. Together: `(1 - never) * mean`.

## Walkthrough with numbers

### Complaints: the two models

In both models the weights are the same. b = log(3) = 1.099 for the weekdays. w = log(6 / 3) = **0.693** for the weekend, a factor of **2**. "Twice as many complaints at the weekend."

But are we sure?

**First, the test for too much spread.** The squared errors divided by the means add up to 35. Divide by 10 days minus 2 weights: **4.38**. That is far above 1. Poisson does not fit.

**The extra spread.** The best alpha is **0.80**. The variances are then 10.2 for the weekdays and 34.8 for the weekend. Poisson would claim 3 and 6.

How to read this table: each row is one model. The columns give the factor for the weekend, the standard error of w, the z value, and the 95 percent range of the factor. The first row says: Poisson is sure that the factor is between 1.08 and 3.72.

| model | factor | standard error | z | 95 percent range |
|---|---|---|---|---|
| Poisson | 2 | 0.316 | 2.19 | 1.08 to 3.72 |
| negative binomial | 2 | 0.648 | 1.07 | 0.56 to 7.13 |

- **Poisson says:** z is above 1.96, so the weekend is "significantly" worse.
- **The negative binomial says:** the range contains 1. With only ten wild days we cannot know.

The same data and the same factor, but the opposite conclusion. Look at the numbers again: each group had one day with 0 complaints and at least one with 9 or more. The second answer is the honest one.

**Which model fits better?** The log-likelihoods are -32.51 and -25.54. The AIC is **69.0** for Poisson and **57.1** for the negative binomial. Smaller is better, so the extra number alpha was worth its price.

### Fishing: too many zeros

Half of the visitors did not fish. The others caught 3 on average. The zero-inflated model gives:

- 0 fish: **0.525**
- 1 fish: 0.075
- 2 fish: 0.112
- 3 fish: 0.112
- 4 fish: 0.084

The mean of all visitors is 1.5. An ordinary Poisson model with this mean would expect 0.223, 0.335, 0.251, 0.126 and 0.047. It predicts far too few zeros, too many ones, and too few large catches.

**There are two kinds of zeros.** 0.5 come from people who did not fish. 0.025 come from anglers with bad luck. So if somebody reports 0 fish, the chance that this person did fish is only 0.025 divided by 0.525 = **5 percent**.

### Finding both numbers from the data

We see only the share of zeros, 0.525, and the mean, 1.5. Two facts for two unknowns. The code goes back and forth between them and finds `never` = **0.5** and `mean` = **3** again.

### Which one to choose

1. Begin with Poisson, and test the spread.
2. Near 1: stay with it.
3. Well above 1: take the negative binomial.
4. Still more zeros than the model expects, **and** a reason why some cases can never be above 0: take a zero-inflated model.

There is also the **hurdle** model. It has only one kind of zero: first "is it above 0?", and then "how many?".

## The code

```python
import math


def poisson_chance(y, mean):
    return math.exp(-mean) * mean ** y / math.factorial(y)


def negative_binomial_chance(y, mean, extra):
    k = 1 / extra
    ways = math.exp(math.lgamma(y + k) - math.lgamma(k) - math.lgamma(y + 1))
    return ways * (k / (k + mean)) ** k * (mean / (k + mean)) ** y


def zero_inflated_chance(y, never, mean):
    """never: the share of cases that can only give zero."""
    chance = (1 - never) * poisson_chance(y, mean)
    return never + chance if y == 0 else chance


def fit_zero_inflated(zero_share, average, rounds=200):
    """Find both numbers from the share of zeros and the mean."""
    m = average / (1 - zero_share)
    for _ in range(rounds):
        m = average * (1 - math.exp(-m)) / (1 - zero_share)
    return 1 - average / m, m
```

In statsmodels: `NegativeBinomial`, `ZeroInflatedPoisson` and `ZeroInflatedNegativeBinomialP`.

## What the sighted picture shows

Two bar graphs on top of each other. The Poisson bars form a narrow hill. The negative binomial bars are lower in the middle, with more at 0 and a long tail to the right. The zero-inflated graph has two parts: one very tall bar at 0, and then, with a gap in height, a normal hill around 3.

## When it goes wrong

- **The spread is only a missed input.** Perhaps the wild days were all after a holiday. Add that input, and the spread may become normal.
- **Zero-inflated, only because there are many zeros.** If the mean is small, Poisson also gives many zeros. With a mean of 0.5 it is 61 percent. Compare with the expected share first.
- **Few data.** alpha is then very uncertain.
- **The meaning of the weights in zero-inflated models.** There are two sets: one for "can it be above 0 at all?" and one for "how many?". They often point in different directions.

## The most important line

```python
return never + chance if y == 0 else chance
```

A zero can come by two roads. All other counts have only one.

## Mental model to keep

### As a picture

Two shopkeepers count their customers. The first lives in a quiet street, where every day is much like the last: Poisson. The second lives beside a stadium. Some days are empty and some are madness: negative binomial. And a third counts every day of the year, also those on which the shop was closed: zero-inflated.

### As a rule, without a picture

Variance about equal to the mean: Poisson. Larger: negative binomial, with mean + alpha times mean squared. Zeros of two kinds: zero-inflated. A model that ignores the extra spread gives ranges that are too narrow.

## If you get confused, explore it by touch

Fill five cups with about 3 beans each, sometimes 2 and sometimes 4. Fill five others with 0, 1, 1, 4 and 9. Both rows have 15 beans. Only the second row would surprise you when you lift the cups. The same mean, another spread.

## Check yourself

1. The mean is 5 and alpha is 0.4. What is the variance?
2. `never` is 0.3 and the mean of the others is 2. What is the probability of 0?
3. The spread test gives 1.05. Which model do you take?

### Answers

1. 5 + 0.4 times 25 = 15.
2. 0.3 + 0.7 times e^-2 = 0.395.
3. Poisson.

## Try next

- The next categories: neighbours, probability and margins, and measuring a model
