# Checking assumptions

- **Category**: Statistics and hypothesis tests
- **Graphs used**: a Q-Q plot, given as points (expected place, value).
- **Prerequisites**: [Sampling and the central limit theorem](01-sampling-and-the-central-limit-theorem.md), [The logic of a hypothesis test](03-the-logic-of-a-hypothesis-test.md)
- **Code file**: [04-checking-assumptions.py](../code/02-statistics-and-hypothesis-tests/04-checking-assumptions.py)

## The idea in plain words

t tests and ANOVA assume the data is roughly bell-shaped, and that groups have similar spreads. Before using them, check.

- **Shapiro-Wilk test:** null hypothesis "the data comes from a bell curve". A small p-value says it probably does not.
- **Q-Q plot:** line up the sorted values against where the same number of people would stand on a bell curve. If the data is bell-shaped, the points fall on a straight line.
- **Levene test:** null hypothesis "the groups have equal spreads". It runs an ANOVA on each value's distance from its group's median.

## The example we will use

- For Shapiro-Wilk: 40 values from a bell curve, and 40 skewed waiting times.
- For the Q-Q plot: 8 sorted values, **3.1, 4.0, 4.4, 5.0, 5.2, 5.9, 6.3 and 7.9**.
- For Levene: group 1 is **10, 12, 11, 13, 9**, tightly bunched; group 2 is **5, 15, 8, 20, 2**, widely spread.

## The equation, piece by piece

```
Q-Q: expected place of the i-th of n sorted values = bell curve position for share (i - 0.375) / (n + 0.25)
Levene: distances = |value - group median|;  W = F value of a one-way ANOVA on the distances
```

## The graph, step by step

The Q-Q plot: the x axis is each value's expected place on the bell curve, in spreads; the y axis is the value.

- (-1.434, 3.1)
- (-0.852, 4.0)
- (-0.473, 4.4)
- (-0.153, 5.0)
- (0.153, 5.2)
- (0.473, 5.9)
- (0.852, 6.3)
- (1.434, 7.9)

The whole shape: the points rise along an almost straight line, with the last point a little high.

## The derivation

Why a straight line means bell-shaped: if the data is a bell curve with mean m and spread s, then the value at expected place z is about m + s z. That is a line with intercept m and slope s. So the line through the Q-Q points also estimates the mean and spread.

Why Levene uses distances: groups with a bigger spread have bigger distances from their centre. Comparing the average distances with an ANOVA tests whether the spreads differ.

## Walkthrough with numbers

### Shapiro-Wilk

- Bell-shaped sample: p **0.2489**. No evidence against the bell curve.
- Skewed sample: p below **0.0001**. Clearly not bell-shaped.

### The Q-Q line

Slope **1.581**, intercept **5.225**, correlation **0.9884**. The intercept equals the sample mean, **5.225**. The slope is close to the sample spread, **1.489**.

### Levene

Distances from each group's median:

- Group 1: **1, 1, 0, 2, 2**
- Group 2: **3, 7, 0, 12, 6**

W = **4.6095** by hand and from scipy. p = **0.0641**: suggestive, but with only 5 values per group, not below 0.05.

## The code

```python
def levene_by_hand(*gs):
    devs = [np.abs(g - np.median(g)) for g in gs]
    allv = np.concatenate(devs)
    k, N = len(gs), len(allv)
    ssb = sum(len(d) * (d.mean() - allv.mean()) ** 2 for d in devs)
    ssw = sum(((d - d.mean()) ** 2).sum() for d in devs)
    return (ssb / (k - 1)) / (ssw / (N - k)), [d.tolist() for d in devs]
```

## What the sighted picture shows

A Q-Q plot: dots along a diagonal reference line. Bell-shaped data hugs the line; skewed data curves away from it at one end.

## When it goes wrong

- **Large samples:** Shapiro-Wilk rejects tiny, harmless departures.
- **Small samples:** it misses real departures. Look at the Q-Q plot too.
- **If the assumptions fail**, use Welch's t test for unequal spreads, or a test without the bell-curve assumption.

## The most important line

```python
devs = [np.abs(g - np.median(g)) for g in gs]
```

Compare spreads by comparing distances from the middle.

## Mental model to keep

### As a picture

Lining up your class beside 100 people standing in a bell curve, matching person for person. If your class is bell-shaped, each of your people stands level with their partner, along a straight row.

### As a rule, without a picture

Shapiro-Wilk: small p = not bell-shaped. Q-Q: straight line = bell-shaped; intercept about the mean, slope about the spread. Levene: ANOVA on distances from group medians.

## If you get confused, explore it by touch

Sort a handful of pencils by length and lay them side by side, evenly spaced. If their tips rise in a smooth straight slope, they are evenly spread; a sudden jump at one end is a skew.

## Check yourself

1. At what expected place does the middle of a bell curve sit?
2. Shapiro-Wilk gives p = 0.001. What do you conclude?
3. A Q-Q line has slope 3. What does that suggest?

### Answers

1. 0.
2. The data is probably not bell-shaped.
3. A spread of about 3.

## Try next

- [Tests for means and proportions](05-tests-for-means-and-proportions.md)
