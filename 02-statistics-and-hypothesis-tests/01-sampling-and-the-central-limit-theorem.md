# Sampling and the central limit theorem

- **Category**: Statistics and hypothesis tests
- **Graphs used**: a bell curve, given as 100 people standing in order.
- **Prerequisites**: [Describing data with numbers](../00-foundations/14-describing-data-with-numbers.md), [Probability distributions](../00-foundations/17-probability-distributions.md)
- **Code file**: [01-sampling-and-the-central-limit-theorem.py](../code/02-statistics-and-hypothesis-tests/01-sampling-and-the-central-limit-theorem.py)

## The idea in plain words

We rarely measure everyone. We take a **sample** and use its average to guess the average of everyone, the **population**.

A different sample gives a different average. The **standard error** says how much sample averages wobble: the population's spread divided by the square root of the sample size. Four times the sample, half the wobble.

The **central limit theorem** says something surprising: whatever shape the population has, the averages of fairly large samples pile up in a **bell curve** around the true mean. That is why the bell curve appears in almost every test in this category.

## The example we will use

### The bell curve as 100 people

Stand 100 people in a line, from the lowest value to the highest, so that they are spread exactly like a bell curve. Give each person a place: their distance from the middle, counted in spreads.

### Two populations

- A fair die: values 1 to 6, all equally likely. Flat, not a bell.
- Waiting times at a bus stop, with an average of 5 minutes: many short waits, a few very long ones. Skewed.

## The equation, piece by piece

```
standard error = population spread / sqrt(n)
z = (value - mean) / spread           a place on the bell curve, counted in spreads
```

## The graph, step by step

The bell curve, given as the places of some of the 100 people, from left to right:

- Person 1: -2.58
- Person 3: -1.96
- Person 16: -1.02
- Persons 50 and 51: -0.01 and 0.01, the middle
- Person 85: 1.02
- Person 98: 1.96
- Person 100: 2.58

The whole shape: people are crowded near 0 and thin out towards the ends, the same on both sides.

So an **area under the curve is a count of people**:

- Between -1 and 1 stand **68** people. The exact share of the curve is **0.6827**.
- Between -1.96 and 1.96 stand **96** people, with only the two at each end outside. The exact share is **0.95**: 95 of 100.

## The derivation

Why the wobble is spread / sqrt(n):

1. The average is the sum of n values divided by n.
2. Independent values' variances add: the sum's variance is n times the population variance.
3. Dividing by n divides the variance by n squared: n times variance / n^2 = variance / n.
4. The spread is the square root: spread / sqrt(n).

Why the shape becomes a bell: each value pulls the average a little up or down, and many small independent pulls add up to a bell curve. Skew fades by a factor sqrt(n): a skew of 2 becomes 2 / sqrt(30) for averages of 30.

## Walkthrough with numbers

### The die

One die: mean **3.5**, spread **1.7078**.

Standard error for averages of 2, 10 and 30 rolls: **1.2076, 0.5401, 0.3118**. Rolling 20000 samples of each size, the averages' spreads come out **1.2, 0.541, 0.312**. The formula works.

### Waiting times

- Single waits have a skew of **2.03**: strongly lopsided.
- Averages of 30 waits have a skew of only **0.35**, close to the predicted **0.37**.
- Those averages sit around **5**, with spread **0.913**, exactly 5 / sqrt 30 = **0.913**.
- A share of **0.951** of them fall within 1.96 standard errors of 5: the bell curve's 95 of 100 people, even though the waits themselves were not bell-shaped.

## The code

```python
people = [stats.norm.ppf((k - 0.5) / 100) for k in range(1, 101)]
sim = [rng.integers(1, 7, (20000, n)).mean(1).std() for n in (2, 10, 30)]
```

## What the sighted picture shows

A bell-shaped curve, with shaded areas for 68 and 95 percent. Histograms of sample averages that start flat or lopsided and become narrower and more bell-shaped as the sample size grows.

## When it goes wrong

- **Small samples from very skewed populations:** averages are not yet bell-shaped.
- **Values that depend on each other**, such as daily readings: the wobble is larger than spread / sqrt(n).
- **A biased sample** is not fixed by being large.

## The most important line

```python
sd / math.sqrt(n)
```

Averages wobble less than single values, by the square root of the sample size.

## Mental model to keep

### As a picture

100 people standing in order on a playground, crowded in the middle and sparse at the ends. Any area under the bell curve is just a headcount in a stretch of the line.

### As a rule, without a picture

Standard error = spread / sqrt(n). Averages of large samples follow a bell curve. 68 of 100 within 1 spread, 95 within 1.96.

## If you get confused, explore it by touch

Roll a die 10 times and write down the average. Repeat many times. The averages bunch near 3.5 much more tightly than single rolls do.

## Check yourself

1. Spread 10, sample of 25. What is the standard error?
2. How many times larger must a sample be to halve the standard error?
3. Of 100 people on the bell curve, about how many stand between -1 and 1?

### Answers

1. 2.
2. 4 times.
3. 68.

## Try next

- [Confidence intervals](02-confidence-intervals.md)
