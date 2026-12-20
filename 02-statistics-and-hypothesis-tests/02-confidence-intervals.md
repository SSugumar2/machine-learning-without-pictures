# Confidence intervals

- **Category**: Statistics and hypothesis tests
- **Graphs used**: a bell curve, given as 100 people standing in order.
- **Prerequisites**: [Sampling and the central limit theorem](01-sampling-and-the-central-limit-theorem.md)
- **Code file**: [02-confidence-intervals.py](../code/02-statistics-and-hypothesis-tests/02-confidence-intervals.py)

## The idea in plain words

A sample average is a guess. A **confidence interval** is a range around it, built so that, if we repeated the sampling many times, 95 of every 100 ranges would contain the true value.

- **z interval:** when the population spread is known.
- **t interval:** when the spread is estimated from the sample. It is a little wider, using the **t distribution**, which allows for the extra uncertainty.
- **Proportion interval:** for a share, such as the share of customers who buy something.
- **Margin of error:** the half-width of the interval.
- **Sample size:** how many you need for a chosen margin.

## The example we will use

A tea stall fills cups meant to hold 150 ml. Ten cups measure **148, 152, 149, 151, 147, 150, 153, 146, 150 and 149** ml.

Separately, **45 of 100** customers ordered ginger tea.

## The equation, piece by piece

```
z interval:   mean +- 1.96 * known spread / sqrt(n)
t interval:   mean +- t value * sample spread / sqrt(n),   t value for n - 1 degrees of freedom
proportion:   p +- 1.96 * sqrt(p (1 - p) / n)
sample size:  n = 1.96^2 * p (1 - p) / margin^2
```

## The derivation

Why 1.96: on the bell curve, 95 of 100 people stand between -1.96 and 1.96. So 95 of 100 sample averages land within 1.96 standard errors of the true mean. Turned around, the true mean lies within 1.96 standard errors of 95 of 100 sample averages.

The sample size formula is the margin formula, margin = 1.96 sqrt(p (1 - p) / n), solved for n. p (1 - p) is largest at p = 0.5, where it is 0.25, so 0.5 is the safe choice when p is unknown.

## Walkthrough with numbers

### The cups

Mean **149.5**, sample spread **2.1731**.

- If the machine's spread is known to be 2: z interval **148.26 to 150.74**.
- Using the sample's spread: the t value for 9 degrees of freedom is **2.262**, wider than 1.96. The t interval is **147.945 to 151.055**. scipy agrees.

Both include 150, so the stall's cups are consistent with the target.

### Ginger tea

Margin of error **0.0975**; interval **0.3525 to 0.5475**. statsmodels agrees.

### How many customers to ask

For a margin of 0.05: 1.96^2 times 0.25 / 0.0025 = **384.16**, so **385** customers.

### What 95 percent means

10000 new samples of 10 cups from a machine whose true mean is 150 give 10000 intervals. **9490** of them contain 150: about 95 of every 100.

### Other levels

z values for 90, 95 and 99 percent: **1.645, 1.96, 2.576**.

## The code

```python
tc = stats.t.ppf(0.975, n - 1)
lo, hi = m - tc * s / math.sqrt(n), m + tc * s / math.sqrt(n)
```

## What the sighted picture shows

A row of horizontal bars, one per sample, each an interval, with a vertical line at the true value. Most bars cross the line; about 1 in 20 misses it.

## When it goes wrong

- **Misreading it:** it is not a 95 percent chance that this one interval contains the truth; the truth is fixed, and the 95 percent describes the method.
- **Small samples from skewed data:** the t interval can be off.
- **Shares near 0 or 1:** the simple proportion interval breaks; Wilson's interval is better.

## The most important line

```python
lo, hi = m - tc * s / math.sqrt(n), m + tc * s / math.sqrt(n)
```

The guess, plus or minus a few standard errors.

## Mental model to keep

### As a picture

Throwing a ring at a hidden post. You cannot see the post, but your rings are made a size that lands around it 95 times out of 100.

### As a rule, without a picture

Interval = estimate +- critical value times standard error. 1.96 for 95 percent with known spread; t value otherwise. Sample size = 1.96^2 p (1 - p) / margin^2.

## If you get confused, explore it by touch

Line up 100 coins for 100 intervals. Turn over 5 of them: the intervals that missed. That is what 95 percent confidence promises.

## Check yourself

1. Known spread 10, sample of 100. What is the margin of error at 95 percent?
2. How many times larger must a sample be to halve the margin?
3. Why is the t value larger than 1.96?

### Answers

1. 1.96 times 1 = 1.96.
2. 4 times, so for example 400 instead of 100.
3. The spread is estimated from the sample, which adds uncertainty.

## Try next

- [The logic of a hypothesis test](03-the-logic-of-a-hypothesis-test.md)
