# Missing values

- **Category**: Data preparation
- **Graphs used**: none. Columns are given as lists.
- **Prerequisites**: [Describing data with numbers](../00-foundations/14-describing-data-with-numbers.md)
- **Code file**: [02-missing-values.py](../code/01-data-preparation/02-missing-values.py)

## The idea in plain words

Real tables have holes. Someone did not answer a question, a sensor failed, or a field was added later. Most models cannot work with a hole. So we must decide what to put there, or what to remove.

Every choice changes the data a little. This file shows the common choices, and what each one does to the column.

## The example we will use

Seven customers. Their age is missing twice. Their income, in thousands, is always known.

- Customer 1: age 25, income 30
- Customer 2: age missing, income 52
- Customer 3: age 31, income 41
- Customer 4: age 40, income 60
- Customer 5: age missing, income 28
- Customer 6: age 22, income 26
- Customer 7: age 31, income 45

The five known ages are 25, 31, 40, 22 and 31.

## The equation, piece by piece

```
filled_i = x_i      if x_i is known
filled_i = f(...)   if x_i is missing
```

**Read aloud:** "the filled value is the value itself if it is known, and otherwise some rule f."

The rules in this file:

- **mean:** f is the average of the known values
- **median:** f is the middle known value
- **mode:** f is the most common known value
- **constant:** f is a fixed number, such as -1 or "unknown"
- **k nearest neighbours:** f is the average of the k most similar rows

Filling is also called **imputation**.

## The derivation

Why does filling with the mean make the spread smaller?

1. The variance is the average squared distance from the mean.
2. A value filled with the mean has distance **0**. It adds nothing to the top of the fraction.
3. But it does add 1 to n, the bottom of the fraction.
4. So the same total is divided by a larger number, and the variance falls.

With k filled values out of n, the variance is multiplied by `(n - k) / n`. Here: 5 / 7 times 38.16 = **27.26**. The data now look calmer than they are.

## Walkthrough with numbers

### The known values

- Mean: 149 / 5 = **29.8**
- Median: the sorted values are 22, 25, 31, 31, 40, so **31**
- Mode: **31**, which appears twice

### Filling with the mean

The column becomes 25, 29.8, 31, 40, 29.8, 22, 31.

The mean is still 29.8. The variance falls from **38.16 to 27.26**.

### Filling with the median or the mode

Both put 31 into both holes. The median is safer when the column has extreme values.

### Adding an indicator column

Often the **fact** that a value is missing tells something. People who leave the age blank may differ from those who fill it in. So keep a second column: 0, 1, 0, 0, 1, 0, 0. Then the model can learn from the missing itself.

### Using another column: nearest neighbours

Customer 2 has an income of 52. Compare it with the incomes of the five customers whose age is known. The distances are 7, 8, 11, 22 and 26. The two nearest are customer 7 (income 45, age 31) and customer 4 (income 60, age 40). Their average age is **35.5**.

Customer 5 has an income of 28. The nearest are customer 1 (distance 2, age 25) and customer 6 (distance 2, age 22). Average: **23.5**.

The mean gave both customers 29.8. The neighbours give a higher age to the richer one and a lower age to the poorer one. That follows the pattern in the data. With several helper columns, scale them first, or the largest column decides alone.

### Deleting rows instead

You can also remove every row with a hole. Here 2 of 7 rows disappear, **28.6 percent**. With many columns it is worse. If each of 10 columns misses 5 percent of its values independently, only 0.95 to the power 10 = **59.9 percent** of the rows are complete.

### Why it is missing

There are three situations:

- **Completely at random:** the hole has nothing to do with anything. Deleting rows is then safe, only wasteful.
- **At random, given other columns:** for example, younger people skip the income question more often. Filling with the help of other columns works.
- **Not at random:** the hole depends on the missing value itself, such as people with high incomes who hide them. No filling can fully repair this. Say so in your report.

## The code

```python
def fill(values, filler):
    return [filler if v is None else v for v in values]


def mean(v):
    return sum(v) / len(v)


def median(v):
    s = sorted(v)
    n = len(s)
    return s[n // 2] if n % 2 else (s[n // 2 - 1] + s[n // 2]) / 2


def mode(v):
    return max(sorted(set(v)), key=v.count)


def knn_fill(values, helper, k):
    out = list(values)
    for i, v in enumerate(values):
        if v is None:
            near = sorted((abs(helper[i] - helper[j]), j) for j, u in enumerate(values) if u is not None)[:k]
            out[i] = mean([values[j] for _, j in near])
    return out
```

With scikit-learn: `SimpleImputer(strategy="mean")`, `"median"`, `"most_frequent"` or `"constant"`, and `KNNImputer(n_neighbors=2)`. `SimpleImputer(add_indicator=True)` adds the indicator columns.

## What the sighted picture shows

A table with grey or empty cells, or a "missingness map": a grid with one column per feature and one row per record, where missing cells are dark. Long dark stripes in one column show a feature that is often missing. Dark cells that line up across columns show rows that are missing many things at once.

## When it goes wrong

- **Filling before splitting the data.** The mean then contains information from the test rows. Learn the filling rule on the training rows only, and apply it to the test rows.
- **Filling the target column.** Never guess the answers that the model must learn. Remove those rows.
- **Too many holes.** If a column is missing 80 percent of its values, filling invents most of it. Consider dropping the column.
- **Zero used as "unknown".** An age of 0 or an income of 0 looks like a real value. Use a real missing value, or add an indicator.

## The most important line

```python
return [filler if v is None else v for v in values]
```

Every method only differs in how it chooses `filler`.

## Mental model to keep

### As a picture

A class photo where two faces are blurred. You can paste the average face into both places. You can paste the face of the most common child. Or you can look at who is standing next to each blurred child, and guess that friends stand together. And you can always write "face unknown" under the photo.

### As a rule, without a picture

Mean: keeps the mean, shrinks the spread. Median: safe with outliers. Neighbours: uses other columns. Indicator: lets the model learn from the hole. Learn the rule on training rows only.

## If you get confused, explore it by touch

Put seven cups in a row with different numbers of beans, and leave two cups empty. Fill each empty cup with the average number of beans. Lift the row of cups: the two filled ones never surprise you, so the row feels more even than it really was.

## Check yourself

1. The known values are 10, 20 and 60. What would you fill in with the mean, and with the median?
2. Why should the filling rule be learned on the training rows only?
3. Two of ten rows are missing a value. What happens to the variance when you fill with the mean?

### Answers

1. 30 with the mean, and 20 with the median.
2. Otherwise information from the test rows leaks into the model.
3. It is multiplied by 8 / 10.

## Try next

- [Outliers](03-outliers.md)
