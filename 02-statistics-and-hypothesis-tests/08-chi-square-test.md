# Chi-square test

- **Category**: Statistics and hypothesis tests
- **Graphs used**: a 2 by 2 table of counts.
- **Prerequisites**: [The logic of a hypothesis test](03-the-logic-of-a-hypothesis-test.md)
- **Code file**: [08-chi-square-test.py](../code/02-statistics-and-hypothesis-tests/08-chi-square-test.py)

## The idea in plain words

For **counts in categories**, the chi-square test compares what we **observed** with what we would **expect** if the null hypothesis were true.

- **Independence:** are two categories related? Expected counts assume they are not.
- **Goodness of fit:** do counts match a stated pattern, such as a fair die?

## The example we will use

### Independence

100 orders at a tea stall, by tea and time of day:

| Tea | Morning | Evening |
|---|---|---|
| Ginger | 30 | 20 |
| Masala | 15 | 35 |

How to read this table: each row is a tea, each column a time of day, and each cell the number of orders.

### Goodness of fit

A die rolled 60 times gives **8, 12, 9, 11, 6 and 14** for faces 1 to 6. A fair die expects 10 each.

## The equation, piece by piece

```
expected count = row total * column total / grand total
chi-square = sum over cells of (observed - expected)^2 / expected
df = (rows - 1) (columns - 1)        for independence
df = categories - 1                  for goodness of fit
```

## The derivation

Why that expected count: if tea and time are unrelated, the share of orders in the morning is the same for every tea. Morning is 45 of 100 orders, so of the 50 ginger orders, 45 percent, 22.5, should be in the morning: 50 times 45 / 100.

Why divide by the expected count: a gap of 5 matters more when you expected 10 than when you expected 1000. Each term is roughly a squared z value, so their sum follows the chi-square distribution.

## Walkthrough with numbers

### Independence

- Row totals 50 and 50; column totals 45 and 55.
- Expected: ginger **22.5** morning, **27.5** evening; masala the same.
- Chi-square = **9.0909** with **1** degree of freedom; p = **0.00257**. scipy agrees.
- With Yates' correction, scipy's default for 2 by 2 tables: **7.9192**, p **0.00489**.

Ginger tea is ordered more in the morning; masala in the evening.

### The die

Chi-square = (4 + 4 + 1 + 1 + 16 + 16) / 10 = **4.2**, with 5 degrees of freedom. p = **0.521**. scipy agrees. No evidence the die is unfair.

### Limits

Chi-square needed for p 0.05: **3.841** with 1 degree of freedom, **11.07** with 5.

## The code

```python
exp = np.outer(rows, cols) / N
chi = float(((obs - exp) ** 2 / exp).sum())
```

With scipy: `chi2_contingency` and `chisquare`.

## What the sighted picture shows

A table of observed counts beside a table of expected counts, or grouped bars for each tea, morning and evening side by side.

## When it goes wrong

- **Expected counts below 5:** the test is unreliable; use Fisher's exact test.
- **Not counts:** percentages or averages cannot go in.
- **The same person counted twice** breaks independence.

## The most important line

```python
exp = np.outer(rows, cols) / N
```

What the table would look like if the two things had nothing to do with each other.

## Mental model to keep

### As a picture

Sorting 100 tea orders into four baskets, then comparing them with four baskets filled by shuffling the morning and evening labels at random.

### As a rule, without a picture

Expected = row total times column total / total. Chi-square = sum of (O - E)^2 / E. df = (r - 1)(c - 1), or categories - 1.

## If you get confused, explore it by touch

Make the 2 by 2 table with piles of beads. Then rebuild it so each tea's piles keep the overall 45 to 55 split of morning to evening. Feel which piles changed most.

## Check yourself

1. Row total 40, column total 60, grand total 100. What is the expected count?
2. A table with 3 rows and 4 columns. Degrees of freedom?
3. Why can a chi-square test not use percentages?

### Answers

1. 24.
2. 6.
3. Its size depends on the actual counts; percentages hide how many observations there are.

## Try next

- [Tests without the normal assumption](09-tests-without-the-normal-assumption.md)
