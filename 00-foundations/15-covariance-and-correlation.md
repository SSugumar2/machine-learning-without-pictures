# Covariance and correlation

- **Category**: Foundations
- **Prerequisites**: [Describing data with numbers](14-describing-data-with-numbers.md), [Vectors](10-vectors.md)
- **Code file**: [15-covariance-and-correlation.py](../code/00-foundations/15-covariance-and-correlation.py)

## The idea in plain words

Do two things go together? Do students who study longer get better marks? Does the fare rise with the distance?

On a scatter plot a sighted person sees whether the points lean. **Correlation** gives this lean as one number between -1 and 1.

## The example we will use

Five students: hours of study, and marks.

- Student 1: 1 hour, 52 marks
- Student 2: 2 hours, 55 marks
- Student 3: 3 hours, 61 marks
- Student 4: 4 hours, 60 marks
- Student 5: 5 hours, 72 marks

The mean is 3 hours and 60 marks.

## Covariance

For each student we ask: are you above or below average in hours? Above or below in marks? Then we multiply the two differences.

- Student 1: hours -2, marks -8. Product **16**. Below in both, so the product is positive.
- Student 2: hours -1, marks -5. Product **5**.
- Student 3: hours 0, marks 1. Product **0**. Exactly average in hours, so there is no vote.
- Student 4: hours 1, marks 0. Product **0**.
- Student 5: hours 2, marks 12. Product **24**. Above in both.

The total is 45. Divided by 5 students, the covariance is **9**.

```
cov(x, y) = (1/n) * sum of (x_i - mean_x) * (y_i - mean_y)
```

**Read aloud:** "the covariance of x and y is one over n, times the sum of x i minus its mean, times y i minus its mean."

### What the sign means

- Both above, or both below: the product is positive. The person votes "they go together".
- One above and one below: the product is negative. The vote is "they go in opposite ways".

The covariance is the average vote.

On a graph, imagine a new origin at (3, 60), the place of the two means. Positive votes come from quadrants 1 and 3, and negative votes from quadrants 2 and 4.

### The problem with covariance

Measure the study time in minutes. The covariance becomes 60 times as large: **540**. The students are the same. Only the unit has changed. So the size of a covariance is hard to judge.

## Correlation

Divide by both standard deviations. Then the units disappear.

- Standard deviation of hours: 1.414
- Standard deviation of marks: 6.841
- 9 divided by (1.414 times 6.841) = **0.93**

```
r = cov(x, y) / (sd_x * sd_y)
```

**Read aloud:** "r equals the covariance of x and y, divided by the standard deviation of x times the standard deviation of y."

With minutes in place of hours, it is still **0.93**.

This is **Pearson's correlation**. Its meaning:

- **1**: all points lie exactly on one rising straight line.
- **0.93**: close to a rising line.
- **0**: no lean at all.
- **-1**: all points lie exactly on one falling straight line.

## Rank correlation: Spearman

Pearson asks about a straight line. Spearman asks something simpler: **when one goes up, does the other go up too?** It does not care by how much.

Replace each value by its rank, its place in the order.

- Hours have ranks 1, 2, 3, 4, 5.
- Marks 52, 55, 61, 60, 72 have ranks 1, 2, 4, 3, 5.

The differences in rank are 0, 0, 1, 1, 0 in size. Squared, they add up to 2.

```
rho = 1 - 6 * (sum of squared rank differences) / (n * (n^2 - 1))
```

That is 1 minus 12 divided by 120 = **0.9**. This short formula is for data without equal values.

Use Spearman when the relation rises but bends, when there are strong outliers, or when the data are only ranks.

## Two warnings

### Zero correlation does not mean "no relation"

Take x = -2, -1, 0, 1, 2 and y = x squared: 4, 1, 0, 1, 4. If you know x, you know y exactly. But the positive and negative votes cancel, and the correlation is **0**. Correlation sees only the straight-line part, and a valley has none.

### Correlation is not cause

Ice cream sales and drowning accidents go up together. Ice cream does not cause drowning. Hot weather causes both. A correlation tells you that two things move together. It never tells you why.

## A table of correlations

With many columns, every pair gets its own correlation. Sighted people draw this as a heat map. We write it as a list, strongest first. For a data set of used cars it could be written in this way:

- engine size with power: strong and positive
- weight with distance per litre: strong and negative
- age with number of doors: near 0

The table itself is symmetric, and its diagonal is always 1, because every column goes perfectly with itself. So only half of it needs to be read.

## The derivation

### Why r is always between -1 and 1

1. Write all the hour differences as one vector: a = (-2, -1, 0, 1, 2).
2. Write all the mark differences as another: b = (-8, -5, 1, 0, 12).
3. The covariance is `(a . b) / n`.
4. The standard deviations are `|a| / sqrt(n)` and `|b| / sqrt(n)`.
5. Divide. All the n cancel: `r = (a . b) / (|a| * |b|)`.
6. This is exactly the **cosine of the angle between the two vectors**. A cosine is always between -1 and 1.

So correlation is cosine similarity, after taking away the means.

### The link to linear regression

In linear regression we found: slope = sum of products of differences, divided by sum of squared x differences. That is the covariance divided by the variance of x.

- The variance of hours is 2. So the slope is 9 divided by 2 = **4.5** marks per hour.
- The intercept is 60 - 4.5 times 3 = **46.5**.

So slope and correlation have the same sign. They differ in what they tell: the slope says **how much** y changes, and the correlation says **how reliably** it does.

## Mental model to keep

### As a picture

Two people walk along a road, joined by a rope. With a correlation near 1, the rope is short and stiff: when one steps forward, so does the other. With -1, they are at the two ends of a seesaw. With 0, there is no rope at all.

### As a rule, without a picture

- Covariance: the average product of the differences from the means. The sign is clear, the size depends on the units.
- Correlation: covariance divided by both standard deviations. Between -1 and 1.
- Spearman: the same question, asked of the ranks.

## Check yourself

1. The differences from the mean are -1, 0, 1 for x and 2, 0, -2 for y. Is the correlation positive or negative?
2. The correlation between two columns is 0. Can you delete one of them as useless?
3. Every value of y is exactly 3 times x. What is r?

### Answers

1. Negative. The products are -2, 0 and -2, with a total of -4. In fact r is exactly -1.
2. No. There may be a relation that is not a straight line.
3. 1. The points lie on one rising line. The steepness does not matter.

## Try next

- [Probability by counting people](16-probability-by-counting.md)
