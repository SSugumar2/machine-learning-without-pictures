# ANOVA

- **Category**: Statistics and hypothesis tests
- **Graphs used**: none.
- **Prerequisites**: [t tests](06-t-tests.md)
- **Code file**: [07-anova.py](../code/02-statistics-and-hypothesis-tests/07-anova.py)

## The idea in plain words

To compare **three or more** group means, **ANOVA**, analysis of variance, compares two kinds of spread:

- **Between groups:** how far the group means are from the overall mean.
- **Within groups:** how far each value is from its own group's mean.

If the groups really have the same mean, the between-group spread should be about as large as the within-group spread. The ratio is **F**. A large F means the group means differ more than chance would explain.

**Two-way ANOVA** looks at two factors at once, such as teaching method and time of day, and their **interaction**: whether one factor's effect depends on the other.

## The example we will use

Scores of students taught by three methods, four students each:

- Method A: **6, 8, 7, 7**
- Method B: **9, 10, 8, 9**
- Method C: **5, 6, 7, 6**

## The equation, piece by piece

```
SS between = sum over groups of n_g * (group mean - grand mean)^2      df = groups - 1
SS within  = sum over all values of (value - its group mean)^2          df = N - groups
F = (SS between / df between) / (SS within / df within)
```

- **SS**: sum of squares. Dividing by df gives a **mean square**.

## The derivation

Why the sums of squares add up: each value's distance from the grand mean splits into its distance to its group mean plus its group mean's distance to the grand mean. Squaring and adding over everything, the cross terms cancel because distances to a group mean add to zero within each group. So SS total = SS between + SS within.

## Walkthrough with numbers

### Means

Group means **7, 9, 6**; grand mean **7.3333**.

### Sums of squares

- Between: **18.6667**
- Within: **6**
- Total: **24.6667** = 18.6667 + 6.

### F

- Mean squares: **9.3333** between (df 2), **0.6667** within (df 9).
- F = **14**.
- p = **0.00173**. scipy agrees. F only needed to exceed **4.256** for p below 0.05.

The methods differ. ANOVA does not say which; follow-up comparisons, such as Tukey's test, do that.

### Two-way, in brief

Eight scores, with method A or B and morning or evening classes. F for method: **25**; for time: **9**; for the interaction: **1**. Method and time both matter; the interaction does not: the time of day helps both methods by about the same amount.

## The code

```python
ssb = sum(len(g) * (g.mean() - gm) ** 2 for g in G.values())
ssw = sum(((g - g.mean()) ** 2).sum() for g in G.values())
F = (ssb / 2) / (ssw / 9)
```

With scipy: `f_oneway`. For two-way, statsmodels' `anova_lm` on a fitted formula.

## What the sighted picture shows

Box plots of the three groups side by side, B higher and C lower. For two-way ANOVA, an interaction plot: two lines, one per method, across morning and evening, roughly parallel when there is no interaction.

## When it goes wrong

- **Many t tests instead of ANOVA:** false alarms add up.
- **Very unequal spreads:** use Welch's ANOVA, or Kruskal-Wallis.
- **A significant F** says only that some means differ.

## The most important line

```python
F = msb / msw
```

Do the groups differ more than the members within them?

## Mental model to keep

### As a picture

Three tables of people at a wedding. If the tables' average heights differ much more than people differ within each table, the tables were not seated at random.

### As a rule, without a picture

F = between-group mean square / within-group mean square. Large F, small p: some means differ. SS total = SS between + SS within.

## If you get confused, explore it by touch

Put three small piles of coins in a row, each pile of slightly different values. Feel how much the piles differ from each other compared with how much coins differ inside one pile.

## Check yourself

1. SS between is 12, with 4 groups. What is the mean square between?
2. SS between 6 with 2 df, SS within 18 with 12 df. What is F?
3. What does a large F tell you, and what does it not?

### Answers

1. 4.
2. 3 / 1.5 = 2.
3. That some group means differ; not which ones.

## Try next

- [Chi-square test](08-chi-square-test.md)
