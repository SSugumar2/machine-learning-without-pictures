# Precision-recall curve

- **Category**: Measuring a model
- **Graphs used**: one. x is the recall, and y is the precision.
- **Prerequisites**: [ROC curve and AUC](03-roc-curve-and-auc.md)
- **Code file**: [04-precision-recall-curve.py](../code/04-measuring-a-model/04-precision-recall-curve.py)

## The idea in plain words

The ROC curve compares positives with negatives. When negatives are very many, even a small share of them is a crowd of false alarms, and the ROC curve does not show it.

The **precision-recall curve** asks: as I catch more and more of the positives, how clean is what I have caught? Its summary is the **average precision**, AP.

This file also covers **calibration**: whether a score of 0.8 really means "right 8 times out of 10". Two scores measure it: the **log loss** and the **Brier score**.

## The example we will use

The same ten emails as in the ROC walkthrough, with 5 spam. Later, 90 more normal emails are added.

## The equation, piece by piece

```
recall    = TP / all positives
precision = TP / (TP + FP)
AP        = average of the precision at each positive, in score order
Brier     = (1/n) * sum of (score - truth)^2
log loss  = -(1/n) * sum of log(score given to the truth)
```

**Read aloud:** "average precision is the mean of the precisions measured just as each positive is let in."

Brier and log loss need scores that are meant as probabilities. Lower is better for both.

## The graph, step by step

Let the emails in one by one, from the highest score. Each point is (recall, precision).

1. 0.95, spam: **(0.2, 1)**
2. 0.85, spam: **(0.4, 1)**
3. 0.80, normal: **(0.4, 0.67)**. Recall stays, precision drops.
4. 0.70, spam: **(0.6, 0.75)**
5. 0.60, spam: **(0.8, 0.8)**
6. 0.55, normal: **(0.8, 0.67)**
7. 0.40, normal: **(0.8, 0.57)**
8. 0.30, spam: **(1, 0.62)**
9. 0.20, normal: **(1, 0.56)**
10. 0.10, normal: **(1, 0.5)**

The curve starts at the top left, at full precision, and moves right. Every positive moves it right and up a little; every negative drops it straight down. It is a falling sawtooth, ending at a precision equal to the share of positives, here 0.5.

## The derivation

Why does AP not change when we add easy negatives below everything? Because AP only looks at precision **at the positives**. Negatives ranked below the last positive never enter. But negatives ranked **among** the positives lower the precision of every positive below them. AP is therefore very sensitive to the number of false alarms near the top of the list, which is what people care about when positives are rare.

The ROC curve divides false alarms by **all** negatives. Doubling the number of negatives halves each false positive rate, even if the number of false alarms at the top stays the same.

## Walkthrough with numbers

### Average precision

The precision at each spam as it is let in: 1, 1, 0.75, 0.8 and 0.625. Average: **0.835**.

A model that guesses has an AP equal to the share of positives: **0.5** here.

### Many more negatives

Add 90 normal emails with random scores from 0 to 0.62. Now 5 of 100 are spam.

- ROC AUC: **0.89**. Still looks good.
- AP: **0.70**. And the guessing level for AP is now only **0.05**.

The ROC barely moved, because 90 extra negatives make each false alarm a smaller share. AP shows that some of these new emails now sit among the spam and lower its precision.

### Calibration

For the ten emails, treating the scores as probabilities:

- Brier score: **0.192**
- Log loss: **0.553**

Check it by bins:

- Scores from 0.5 to 1: their mean is 0.742, and 4 of 6 were spam, **0.667**. A little too confident.
- Scores below 0.5: their mean is 0.25, and 1 of 4 was spam, **0.25**. Exactly right.

A well calibrated model has, in each bin, a share of positives equal to its mean score.

## The code

```python
import math


def pr_points(scores, labels):
    pos = sum(labels)
    points, tp, seen = [], 0, 0
    for s, y in sorted(zip(scores, labels), reverse=True):
        seen += 1
        tp += y
        points.append((tp / pos, tp / seen))
    return points


def average_precision(scores, labels):
    total, tp, seen = 0.0, 0, 0
    for s, y in sorted(zip(scores, labels), reverse=True):
        seen += 1
        if y:
            tp += 1
            total += tp / seen
    return total / sum(labels)


def brier(probabilities, labels):
    return sum((p - y) ** 2 for p, y in zip(probabilities, labels)) / len(labels)


def log_loss(probabilities, labels):
    return -sum(math.log(p) if y else math.log(1 - p) for p, y in zip(probabilities, labels)) / len(labels)
```

With scikit-learn: `precision_recall_curve`, `average_precision_score`, `brier_score_loss`, `log_loss`, and `calibration_curve` from `sklearn.calibration`.

## What the sighted picture shows

A curve that starts high on the left and falls towards the right, with small saw teeth. A level dashed line marks the share of positives. For calibration, a "reliability diagram": a diagonal line for perfect calibration and dots for each bin. Dots below the diagonal mean the model is too confident.

## When it goes wrong

- **Comparing AP across data sets with different shares of positives.** The baseline changes.
- **Drawing the PR curve with straight lines between points.** That gives a too optimistic area. AP as defined here avoids it.
- **Calling a high AUC a calibrated model.** Order and calibration are different questions.
- **Few positives.** With 5 positives, every one changes AP a lot.

## The most important line

```python
total += tp / seen
```

Measure the precision exactly when each new positive is found.

## Mental model to keep

### As a picture

A gold panner shaking a pan of sand. Recall is how much of the gold in the river has ended up in the pan. Precision is how much of what is in the pan is gold. As he scoops deeper, he gets more of the gold, but also more sand. If the river is mostly sand, every scoop brings a lot of it.

### As a rule, without a picture

Sort by score. Positive: recall up, precision measured. Negative: precision down. AP: average precision at each positive. Baseline: the share of positives. Calibration: in each bin, the share of positives should match the mean score.

## If you get confused, explore it by touch

Put 5 coins and 5 buttons in the order of the scores. Pick them up from the left. Each time you pick up a coin, say "coins in hand, divided by everything in hand". Add these numbers and divide by 5.

## Check yourself

1. The ranking is yes, no, yes, and there are 2 positives. What is the AP?
2. 1 in 1000 is positive. What AP does guessing get?
3. A model says 0.9 for 100 emails, and 60 are spam. Is it well calibrated?

### Answers

1. Precision 1 at the first yes, and 2/3 at the second. AP = 0.833.
2. About 0.001.
3. No. It is too confident: 0.9 promised, 0.6 delivered.

## Try next

- [Metrics for many classes](05-metrics-for-many-classes.md)
