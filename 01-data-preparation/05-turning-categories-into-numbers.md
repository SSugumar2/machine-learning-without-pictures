# Turning categories into numbers

- **Category**: Data preparation
- **Graphs used**: none. Columns are given as tables.
- **Prerequisites**: [Multiple linear regression](../06-regression-models/02-multiple-linear-regression.md)
- **Code file**: [05-turning-categories-into-numbers.py](../code/01-data-preparation/05-turning-categories-into-numbers.py)

## The idea in plain words

Models work with numbers. But many columns hold words: a city, a colour, a size. We must turn them into numbers **without inventing information that is not there**.

Giving Chennai 0, Delhi 1 and Mumbai 2 tells a linear model that Mumbai is "twice Delhi". That is nonsense. This file shows the right encoding for each kind of category.

## The example we will use

Six customers, their city, and how much they spent in a shop, in hundreds of rupees:

- Customer 1: Chennai, 10
- Customer 2: Delhi, 30
- Customer 3: Mumbai, 50
- Customer 4: Delhi, 20
- Customer 5: Chennai, 20
- Customer 6: Delhi, 40

And four T-shirt sizes: small, large, medium, small.

## The equation, piece by piece

### Label encoding

Each name gets a number in alphabetical order: Chennai 0, Delhi 1, Mumbai 2. The city column becomes **0, 1, 2, 1, 0, 1**.

### Ordinal encoding

For names with a real order, use that order: small 0, medium 1, large 2. The sizes become **0, 2, 1, 0**.

### One-hot encoding

One new column for each name, with 1 where the row has that name and 0 elsewhere.

```
city      Chennai  Delhi  Mumbai
Chennai      1       0      0
Delhi        0       1      0
Mumbai       0       0      1
```

### Target encoding

```
encoded = (n * mean_of_this_name + m * overall_mean) / (n + m)
```

**Read aloud:** "n times the mean of this name, plus m times the overall mean, all divided by n plus m."

- **n** is how many rows have this name.
- **m** is a strength that you choose. It pulls rare names towards the overall mean.

## The derivation

### Why one-hot columns and an intercept cannot all be used together

1. In every row, exactly one of the three city columns is 1. So the three columns **add up to 1** in every row.
2. The intercept column is also 1 in every row.
3. So the intercept column equals the sum of the three city columns. One column can be calculated from the others.
4. Then the table X^T X has a determinant of 0 and no inverse, as in [Matrices](../00-foundations/11-matrices.md). The normal equation has no single solution.
5. The cure: **drop one of the city columns**. The dropped name becomes the reference.

This problem is called the **dummy variable trap**.

### What the remaining weights mean

With Chennai dropped, the model is `spent = c + w_Delhi * is_Delhi + w_Mumbai * is_Mumbai`.

- For a Chennai customer both columns are 0, so the prediction is c.
- For Delhi it is c + w_Delhi.

So c is the Chennai mean, and each weight is **the difference from Chennai**.

## Walkthrough with numbers

### The trap

With all three city columns and an intercept, the table X^T X has these rows: (6, 2, 3, 1), (2, 2, 0, 0), (3, 0, 3, 0) and (1, 0, 0, 1). The first row equals the sum of the other three, so the table cannot be inverted.

### Dropping Chennai

The table becomes 3 by 3, and its determinant is **6**, so there is a solution:

- c = **15**, the mean of the two Chennai customers
- w_Delhi = **15**, because Delhi's mean is 30
- w_Mumbai = **35**, because Mumbai's mean is 50

### Target encoding

The city means are Chennai 15, Delhi 30 and Mumbai 50. The overall mean is 28.33.

With m = 0, each city simply gets its mean: 15, 30, 50.

With m = 2:

- Chennai, 2 customers: (2 times 15 + 2 times 28.33) / 4 = **21.67**
- Delhi, 3 customers: **29.33**
- Mumbai, only 1 customer: (50 + 56.67) / 3 = **35.56**

Mumbai is pulled most, because one customer is weak evidence.

### Many names

With 1000 cities, one-hot gives 1000 columns, or 999 after dropping one. Target encoding gives **1** column. That is why it is used for columns with very many names, such as postal codes.

## The code

```python
def label_codes(values):
    names = sorted(set(values))
    return [names.index(v) for v in values]


def one_hot(values, drop_first=False):
    names = sorted(set(values))[1 if drop_first else 0:]
    return [[1 if v == n else 0 for n in names] for v in values]


def target_encode(values, target, strength):
    overall = sum(target) / len(target)
    out = {}
    for name in sorted(set(values)):
        mine = [t for v, t in zip(values, target) if v == name]
        out[name] = (len(mine) * sum(mine) / len(mine) + strength * overall) / (len(mine) + strength)
    return out
```

With scikit-learn: `OneHotEncoder(drop="first")`, `OrdinalEncoder` and `TargetEncoder`. In pandas: `get_dummies(drop_first=True)`.

## What the sighted picture shows

Usually a table before and after. One column with words becomes several narrow columns of zeros and ones, where each row has a single 1. Sighted people describe it as "a staircase of ones" when the rows are sorted by city.

## When it goes wrong

- **Label codes in a linear model.** The model believes in an order and in equal steps that do not exist. Trees cope with label codes much better.
- **Target encoding learned on all the data.** Each row then sees its own answer in its encoding. Learn it inside cross-validation, on the other folds.
- **A new name appears in the test data.** One-hot has no column for it. Use `handle_unknown="ignore"`, which gives it all zeros.
- **Forgetting the order.** Sizes, grades and ratings are ordinal. One-hot throws the order away.

## The most important line

```python
return [[1 if v == n else 0 for n in names] for v in values]
```

One question for each name: "is this you?" No order, no sizes.

## Mental model to keep

### As a picture

A row of light switches by the door, one for each city. For a Chennai customer, only the Chennai switch is on. Nobody can say that the Mumbai switch is "more" than the Delhi one; they are simply different switches. And because exactly one is always on, you can remove one switch and still know which city it was: if all the others are off, it must be the missing one.

### As a rule, without a picture

No order: one-hot, drop one if there is an intercept. Real order: ordinal codes. Very many names: target encoding with smoothing. Trees: label codes are fine.

## If you get confused, explore it by touch

Take three cups and one coin. For each customer, put the coin in the cup of their city. Every time, exactly one cup has the coin. Remove the first cup: when neither remaining cup has the coin, you still know where it would have been.

## Check yourself

1. One-hot encode red, blue, red, with the columns in alphabetical order.
2. Why drop one column when the model has an intercept?
3. A name appears only once. Why does target encoding pull it towards the overall mean?

### Answers

1. Blue, red: red is (0, 1), blue is (1, 0), red is (0, 1).
2. Otherwise the columns add up to the intercept column, and the weights have no single solution.
3. One row is weak evidence, so its mean is trusted less.

## Try next

- [Changing the shape of a column](06-changing-the-shape-of-a-column.md)
