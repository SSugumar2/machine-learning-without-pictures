# Tests without the normal assumption

- **Category**: Statistics and hypothesis tests
- **Graphs used**: none.
- **Prerequisites**: [t tests](06-t-tests.md), [ANOVA](07-anova.md), [Checking assumptions](04-checking-assumptions.md)
- **Code file**: [09-tests-without-the-normal-assumption.py](../code/02-statistics-and-hypothesis-tests/09-tests-without-the-normal-assumption.py)

## The idea in plain words

When data is not bell-shaped, or has outliers, tests based on **ranks** are safer. Replace each value by its position when all values are sorted, then test the positions.

- **Mann-Whitney U:** two independent groups. The rank version of the two-sample t test.
- **Wilcoxon signed-rank:** paired data. The rank version of the paired t test.
- **Kruskal-Wallis:** three or more groups. The rank version of one-way ANOVA.
- **Mood's median test:** counts how many in each group are above the overall median, then a chi-square test.

## The example we will use

The same data as in [t tests](06-t-tests.md) and [ANOVA](07-anova.md):

- Class A: **62, 70, 68, 75, 71, 66**. Class B: **58, 64, 61, 67, 60, 63, 59**.
- Before and after coaching, differences **5, 3, 3, 1, 6, 4**.
- Methods A **6, 8, 7, 7**; B **9, 10, 8, 9**; C **5, 6, 7, 6**.

## The equation, piece by piece

```
Mann-Whitney: U_A = rank sum of A - nA (nA + 1) / 2
Wilcoxon:     rank the sizes of the differences; add the ranks of the negative ones and of the positive ones
Kruskal-Wallis: H = 12 / (N (N + 1)) * sum of R_g^2 / n_g - 3 (N + 1)
```

- **R_g**: the rank sum of group g. Tied values share the average of their ranks.

## The derivation

Why subtract nA (nA + 1) / 2: the smallest possible rank sum for A is 1 + 2 + ... + nA, which is nA (nA + 1) / 2. U counts how far above that minimum A's ranks are: the number of pairs, one from each class, where A's value is higher.

Why H works: if all groups are alike, each group's average rank is near the overall average, (N + 1) / 2. H grows as the groups' average ranks move apart, much like F in ANOVA.

## Walkthrough with numbers

### Mann-Whitney

Ranks among all 13 students: class A gets **5, 11, 10, 13, 12, 8**; class B gets **1, 7, 4, 9, 3, 6, 2**.

- Rank sum of A: **59**.
- U for A = 59 - 21 = **38**; U for B = 42 - 38 = **4**. Of the 42 pairs, A wins 38.
- Exact p = **0.014**. Same conclusion as the t test.

### Wilcoxon

Differences **5, 3, 3, 1, 6, 4**, with size ranks **5, 2.5, 2.5, 1, 6, 4**: the two 3s share ranks 2 and 3.

Negative ranks add to **0**, positive to **21**. Every student improved. scipy gives statistic **0** and p **0.0312**, the smallest possible with 6 pairs.

### Kruskal-Wallis

Rank sums: A **23.5**, B **41.5**, C **13**.

- H before tie correction: **7.9904**.
- scipy, with the tie correction: H = **8.2799**, p = **0.0159**.

### Mood's median test

Overall median **7**. Above it: A **1**, B **4**, C **0**. Not above: **3, 0, 4**. Chi-square **8.9143**, p **0.0116**.

All four rank tests agree with their bell-curve partners here.

## The code

```python
ranks = stats.rankdata(np.concatenate([A, B]))
UA = ranks[:6].sum() - 6 * 7 / 2
```

With scipy: `mannwhitneyu`, `wilcoxon`, `kruskal` and `median_test`.

## What the sighted picture shows

Two rows of dots on a number line, one per class, with the classes mostly separated. Box plots, which show medians rather than means.

## When it goes wrong

- **Less power** than t tests when the data really is bell-shaped.
- **Ties** need corrections.
- **They test positions**, not means: two groups with the same median but different shapes can still differ.

## The most important line

```python
ranks = stats.rankdata(np.concatenate([A, B]))
```

Only the order matters, so outliers cannot pull the result.

## Mental model to keep

### As a picture

A race. You do not need everyone's exact time, only the finishing order. If one team keeps finishing ahead, it is faster.

### As a rule, without a picture

Rank everything together. Two groups: U = rank sum - n(n + 1)/2. Pairs: rank the sizes of differences, add by sign. Three or more: H from rank sums.

## If you get confused, explore it by touch

Line up pencils of two colours by length. Count, for each pencil of colour A, how many of colour B are shorter. The total is U.

## Check yourself

1. A group of 3 has rank sum 10. What is its U?
2. Groups of 3 and 3 with rank sums 9 and 12, N = 6. What is H?
3. Why are rank tests safer with outliers?

### Answers

1. 10 - 6 = 4.
2. 12 / 42 times (27 + 48) - 21 = 0.429.
3. An outlier only takes the top or bottom rank, however extreme it is.

## Try next

- [Loss, cost and objective](../03-loss-and-cost-functions/01-loss-cost-and-objective.md)
