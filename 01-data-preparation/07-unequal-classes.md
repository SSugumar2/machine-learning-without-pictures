# Unequal classes

- **Category**: Data preparation
- **Graphs used**: points, given by coordinates.
- **Prerequisites**: [Losses for unequal classes](../03-loss-and-cost-functions/07-losses-for-unequal-classes.md)
- **Code file**: [07-unequal-classes.py](../code/01-data-preparation/07-unequal-classes.py)

## The idea in plain words

When one class is rare, a model can score well by ignoring it. Fraud, disease and machine failure are all rare, and all important.

There are two places to fix this. You can change the **loss**, as in [Losses for unequal classes](../03-loss-and-cost-functions/07-losses-for-unequal-classes.md). Or you can change the **data** before training. This file is about the data:

- **Random oversampling:** copy the rare examples.
- **Random undersampling:** drop some of the common examples.
- **SMOTE:** make new rare examples between real ones.
- **Class weights:** keep the data, but count the rare ones more.

## The example we will use

Ten payments, each described by two numbers, such as amount and hour:

- **Normal, 8 payments:** (1, 1), (2, 1), (1, 2), (2, 2), (3, 1), (3, 2), (2, 3), (1, 3)
- **Fraud, 2 payments:** (6, 5) and (8, 6)

Fraud is 20 percent of the data.

## The equation, piece by piece

### SMOTE

```
new point = a + u * (b - a)
```

**Read aloud:** "the new point is a, plus u times the step from a to b."

- **a** is a rare example, and **b** is one of its nearest rare neighbours.
- **u** is a random number between 0 and 1.

The name means "synthetic minority oversampling technique".

### Balanced class weights

```
weight of class c = all examples / (number of classes * examples of c)
```

## The derivation

### Why the SMOTE point lies between the two

1. With u = 0, the new point is a. With u = 1, it is a + (b - a) = b.
2. Each coordinate changes by u times its own step, so all coordinates move together in the same proportion.
3. So for u between 0 and 1, the point is on the straight line from a to b.

A new fraud is therefore always somewhere a fraud could plausibly be, between two real frauds.

### Why balanced weights give each class the same total

1. Class c has n_c examples, each with weight n / (K * n_c).
2. Together: n_c times n / (K * n_c) = **n / K**.
3. This does not depend on c. Each of the K classes carries the same total weight.

## Walkthrough with numbers

### The lazy model

A model that always says "normal" has an accuracy of **0.8**, but a fraud recall of **0**. Its balanced accuracy, the average of the recall of both classes, is **0.5**: no better than a coin.

### Random oversampling

Copy each fraud 4 times. Now there are 8 frauds and 8 normal payments. The model sees the same two frauds again and again, so it may learn them by heart.

### Random undersampling

Keep only every fourth normal payment: (1, 1) and (3, 1). Now there are 2 and 2. Balanced, but six real payments are thrown away.

### SMOTE

Between the frauds (6, 5) and (8, 6):

- u = 0.25: **(6.5, 5.25)**
- u = 0.5: **(7, 5.5)**
- u = 0.75: **(7.5, 5.75)**

These are new points on the line between the two real frauds. The model now sees a region of fraud rather than two single points.

With 10000 normal payments and 100 frauds, balance would need 9900 new frauds: **99** from each real one.

### Class weights

- Normal: 10 / (2 times 8) = **0.625**
- Fraud: 10 / (2 times 2) = **2.5**

Each class now carries a total weight of 5. No rows are copied or dropped.

### Which to choose

- First try **class weights**. They are simple and change no data.
- If the model has no weight option, try **SMOTE** or oversampling.
- If there is far too much data to train on, **undersampling** saves time.
- And whatever you do, judge the model with recall, precision or balanced accuracy, not plain accuracy.

## The code

```python
def oversample(rows, times):
    return rows * times


def undersample(rows, keep_every):
    return rows[::keep_every]


def smote_point(a, b, share):
    """A new point on the straight line from a to b."""
    return tuple(x + share * (y - x) for x, y in zip(a, b))


def weights(counts):
    total = sum(counts.values())
    return {k: total / (len(counts) * n) for k, n in counts.items()}
```

The package `imbalanced-learn` has `RandomOverSampler`, `RandomUnderSampler` and `SMOTE`. In scikit-learn, many models take `class_weight="balanced"`.

## What the sighted picture shows

A map with a big cloud of one colour in the lower left and two lonely dots of another colour on the upper right. After SMOTE, a short line of new dots joins the two lonely ones, like beads on a thread.

## When it goes wrong

- **Resampling before splitting.** Copies of one fraud end up in both training and test data, and the test is fooled. Resample only the training part, inside each cross-validation fold.
- **SMOTE across a gap.** If two rare examples lie on opposite sides of a cloud of common ones, the line between them crosses that cloud, and the new points are lies.
- **Probabilities after resampling.** The model now believes fraud is common, so its probabilities are too high. Correct them, or use them only for ranking.
- **Testing on balanced data.** The real world is not balanced. Test on data with the real proportions.

## The most important line

```python
return tuple(x + share * (y - x) for x, y in zip(a, b))
```

New examples are only made between real ones.

## Mental model to keep

### As a picture

A class has 40 students and 2 of them speak a different language. The teacher can repeat everything the 2 say several times (oversampling), ask most of the 40 to stay silent (undersampling), invent new sentences that mix the two students' words (SMOTE), or simply listen more carefully whenever one of the 2 speaks (class weights).

### As a rule, without a picture

Copy, drop, make between, or weigh. Only on training data. Judge with recall and precision, not accuracy.

## If you get confused, explore it by touch

Put two buttons on a table, a hand's width apart. Place three more buttons on the straight line between them: a quarter, a half and three quarters of the way. These are SMOTE points. They are never outside the line between the two real buttons.

## Check yourself

1. There are 90 examples of class a and 10 of class b. What are the balanced weights?
2. What is the SMOTE point halfway between (0, 0) and (4, 2)?
3. Why must resampling happen after the split?

### Answers

1. a: 100 / 180 = 0.556. b: 100 / 20 = 5.
2. (2, 1).
3. Otherwise copies or near copies of test rows are in the training data.

## Try next

- [Choosing features](08-choosing-features.md)
