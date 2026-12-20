# Splitting and cross-validation

- **Category**: Data preparation
- **Graphs used**: none. Folds are given as lists of row numbers.
- **Prerequisites**: [Simple linear regression](../06-regression-models/01-simple-linear-regression.md)
- **Code file**: [09-splitting-and-cross-validation.py](../code/01-data-preparation/09-splitting-and-cross-validation.py)

## The idea in plain words

A model must be judged on data it has never seen. A student who has seen the exam paper will score well and learn nothing. So we **split** the data: one part to learn from, one part to test on.

One split is a gamble: an easy or a hard test part changes the score. **Cross-validation** makes several splits and averages them.

Types in this file: hold-out, k-fold, stratified k-fold, leave-one-out, and time series splits.

## The example we will use

Ten rows, with x from 1 to 10 and these y values:

```
5, 8, 8, 14, 15, 17, 23, 23, 26, 32
```

The model is a straight line. Rows are numbered 0 to 9, as in Python.

## The equation, piece by piece

### k-fold

```
cut the rows into k equal folds
for each fold:
    train on the other k - 1 folds
    test on this fold
score = average of the k test scores
```

- **k** is often 5 or 10.
- With k equal to the number of rows, each fold is one row. This is **leave-one-out**.

### Stratified k-fold

Each fold gets the same share of each class as the whole data.

### Time series split

Train only on the past and test on the future: rows 0 to 3, test on 4 and 5. Then train on 0 to 5, test on 6 and 7. Then train on 0 to 7, test on 8 and 9.

## The derivation

Why is the average of several folds more reliable than one hold-out?

1. Each test score is the true error plus some luck, depending on which rows fell into the test part.
2. Different folds have different luck: some positive, some negative.
3. An average of k scores lets these partly cancel.
4. If the luck of the folds were independent, the spread of the average would be the spread of one score divided by the square root of k.

They are not fully independent, because the training parts overlap. So the gain is smaller than that, but it is real.

Every row is used for testing exactly once, and for training k - 1 times. Nothing is wasted.

## Walkthrough with numbers

### Four different hold-outs

Test on three rows, train on seven. Four different choices of the three test rows give these mean squared errors:

- rows 1, 4, 8: **1.60**
- rows 0, 5, 9: **3.06**
- rows 2, 3, 6: **2.91**
- rows 3, 7, 8: **3.05**

The same model and data, and the score ranges from 1.6 to 3.06. A single hold-out could have told either story.

### Five-fold

The folds are rows (0, 1), (2, 3), (4, 5), (6, 7) and (8, 9).

- Fold 1 test error: 4.44
- Fold 2: 2.86
- Fold 3: 2.08
- Fold 4: 2.10
- Fold 5: 4.23
- **Average: 3.14**

### Leave-one-out

Ten folds of one row each. Average: **3.12**. Very close to five-fold, at twice the work.

### Stratified folds

Suppose rows 8 and 9 are the only "yes" rows. Plain folds in order would put both in the last fold, and the first fold, rows 0 to 4, would have **no yes at all**. Stratified folds such as (0, 1, 2, 3, 8) and (4, 5, 6, 7, 9) give each fold one yes. Use stratified folds for classification.

### Leakage

The mean of all ten y values is 17.1. The mean of the first eight is 14.125. If you scale, fill or select using all ten, the training rows quietly contain information from the test rows. Every preparation step must be learned **inside** each training part.

### How much work

- Five-fold: 5 fits.
- Leave-one-out with 10 rows: 10 fits.
- Five-fold for each of 20 settings: 100 fits.

After choosing the settings, train one final model on all the training data. And keep a separate **test set** that cross-validation never touched, for one last honest score.

## The code

```python
def fit_line(xs, ys):
    n = len(xs)
    mx, my = sum(xs) / n, sum(ys) / n
    m = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum((x - mx) ** 2 for x in xs)
    return m, my - m * mx


def error_on(test, train):
    m, c = fit_line([X[i] for i in train], [Y[i] for i in train])
    return sum((m * X[i] + c - Y[i]) ** 2 for i in test) / len(test)


def k_fold(n, k):
    size = n // k
    return [list(range(f * size, (f + 1) * size)) for f in range(k)]


def cross_validate(k):
    folds = k_fold(len(X), k)
    scores = []
    for test in folds:
        train = [i for i in range(len(X)) if i not in test]
        scores.append(error_on(test, train))
    return scores
```

With scikit-learn: `train_test_split`, `KFold`, `StratifiedKFold`, `LeaveOneOut`, `TimeSeriesSplit`, and `cross_val_score`. Put the preparation steps and the model in one `Pipeline`, so that each fold learns them separately.

## What the sighted picture shows

Five horizontal bars, one under the other, each cut into five blocks. In the first bar the first block is coloured as "test"; in the second bar the second block; and so on, so the test block moves along like a staircase. For time series, the training part grows from left to right and the test block always sits just after it.

## When it goes wrong

- **Leakage**, as above. The most common reason for great test scores that vanish in real use.
- **Shuffling time series.** The model learns from the future to predict the past.
- **The same person in train and test.** If one customer has several rows, put all of them in the same fold. Use group k-fold.
- **Choosing the model by the test set.** Once you look at it to decide, it is no longer a test set.

## The most important line

```python
train = [i for i in range(len(X)) if i not in test]
```

Whatever is tested must be absent from training.

## Mental model to keep

### As a picture

A cook tests a new recipe on friends. One dinner with one group might be lucky. So she cooks five dinners, each time for a different group, and each friend comes to exactly one dinner. The average opinion is fairer than any single evening. And she never asks the friends who helped her cook.

### As a rule, without a picture

Never test on training rows. k-fold: k scores, average them. Stratify classes. Respect time. Learn every preparation step inside the training part. Keep one final test set apart.

## If you get confused, explore it by touch

Put ten coins in a row. Take two out as the test, feel the remaining eight, then put the two back and take the next two. After five turns, every coin has been taken out exactly once.

## Check yourself

1. 1000 rows and 5 folds. How many rows are in each test fold?
2. 4 settings and 3 folds. How many models are trained?
3. Why should time series not be shuffled?

### Answers

1. 200.
2. 12.
3. The model would train on the future and test on the past.

## Try next

- [Searching for settings](10-searching-for-settings.md)
