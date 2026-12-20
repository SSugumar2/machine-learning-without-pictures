# t tests

- **Category**: Statistics and hypothesis tests
- **Graphs used**: none.
- **Prerequisites**: [Tests for means and proportions](05-tests-for-means-and-proportions.md), [Checking assumptions](04-checking-assumptions.md)
- **Code file**: [06-t-tests.py](../code/02-statistics-and-hypothesis-tests/06-t-tests.py)

## The idea in plain words

When the spread must be estimated from the data, a z test is too confident. A **t test** uses the **t distribution**, with slightly fatter tails, which depend on the **degrees of freedom**.

- **One-sample:** a mean against a target.
- **Two-sample (pooled):** two independent groups, assuming equal spreads.
- **Welch:** two independent groups, without assuming equal spreads. A safe default.
- **Paired:** the same people measured twice. Test the differences.

## The example we will use

- The tea stall's 10 cups, against 150 ml.
- Exam marks. Class A: **62, 70, 68, 75, 71, 66**. Class B: **58, 64, 61, 67, 60, 63, 59**.
- Six students before and after coaching. Before: **55, 60, 52, 70, 64, 58**. After: **60, 63, 55, 71, 70, 62**.

## The equation, piece by piece

```
one sample:  t = (mean - target) / (s / sqrt(n)),               df = n - 1
pooled:      sp^2 = ((nA - 1) sA^2 + (nB - 1) sB^2) / (nA + nB - 2)
             t = (mean A - mean B) / sqrt(sp^2 (1/nA + 1/nB)),   df = nA + nB - 2
Welch:       t = (mean A - mean B) / sqrt(sA^2/nA + sB^2/nB),     df from the Welch formula
paired:      differences d = after - before;  t = mean d / (s_d / sqrt(n)),  df = n - 1
```

## The derivation

Why a paired test is stronger: each student's own level is the same before and after, so subtracting removes the large differences between students. What remains is only the change, with a much smaller spread.

The Welch degrees of freedom: (vA + vB)^2 / (vA^2 / (nA - 1) + vB^2 / (nB - 1)), where vA = sA^2 / nA. It is between the smaller group's df and the pooled df.

## Walkthrough with numbers

### One sample

t = **-0.7276**, p = **0.4854**. scipy agrees. Slightly larger than the z test's 0.4292, because the spread is estimated.

### Two classes

- Means **68.667** and **61.714**; sample spreads **4.457** and **3.147**.
- Pooled variance **14.433**, t = **3.2893**, p = **0.0072**.
- Welch: t = **3.198**, df = **8.841**, p = **0.0111**.

Both say class A scored higher.

### Before and after

- Differences: **5, 3, 3, 1, 6, 4**; mean **3.667**, spread **1.751**.
- Paired t = **5.1288**, p = **0.0037**.
- Treated wrongly as two separate groups: p = **0.3357**. The real improvement is hidden by how different the students are from each other.

## The code

```python
d = after - before
tpair = d.mean() / (d.std(ddof=1) / math.sqrt(len(d)))
```

With scipy: `ttest_1samp`, `ttest_ind` (add `equal_var=False` for Welch) and `ttest_rel`.

## What the sighted picture shows

Two overlapping bell curves for the two classes, or box plots side by side. For paired data, lines joining each student's before and after, mostly sloping upward.

## When it goes wrong

- **Paired data analysed as independent** loses power, as seen above.
- **Unequal spreads** with the pooled test: use Welch.
- **Strongly skewed small samples:** use a test without the bell-curve assumption.

## The most important line

```python
d = after - before
```

For the same people measured twice, test the changes, not the two lists.

## Mental model to keep

### As a picture

Weighing yourself before and after a holiday. Comparing your two weights tells you much more than comparing a crowd's weights before with another crowd's after.

### As a rule, without a picture

t = difference / estimated standard error, df = n - 1 for one sample or pairs. Two groups: Welch by default. Paired: one-sample test on the differences.

## If you get confused, explore it by touch

Mark six sticks with a before height and an after height. Feel only the gap on each stick: all six gaps point the same way, which is clear even though the sticks differ in length.

## Check yourself

1. Mean difference 2, spread of differences 4, 16 pairs. What is t?
2. Its degrees of freedom?
3. When should you use Welch's test?

### Answers

1. 2 / (4 / 4) = 2.
2. 15.
3. When two independent groups may have different spreads; it is a safe default.

## Try next

- [ANOVA](07-anova.md)
