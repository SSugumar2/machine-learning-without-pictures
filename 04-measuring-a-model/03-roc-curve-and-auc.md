# ROC curve and AUC

- **Category**: Measuring a model
- **Graphs used**: one. x is the false positive rate, and y is the true positive rate.
- **Prerequisites**: [Confusion matrix metrics](02-confusion-matrix-metrics.md)
- **Code file**: [03-roc-curve-and-auc.py](../code/04-measuring-a-model/03-roc-curve-and-auc.py)

## The idea in plain words

A model usually gives a **score**, not a yes or no. You choose a limit: above it, yes. Every limit gives a different confusion matrix. The **ROC curve** shows all limits at once, and the **AUC**, the area under it, sums the whole curve in one number.

The AUC has a simple meaning: **take one positive and one negative at random; the AUC is the chance that the positive got the higher score.**

ROC stands for "receiver operating characteristic", a name from radar in the Second World War.

## The example we will use

Ten emails with the spam score from a model, sorted from highest to lowest. 1 means spam.

- 0.95: spam
- 0.85: spam
- 0.80: normal
- 0.70: spam
- 0.60: spam
- 0.55: normal
- 0.40: normal
- 0.30: spam
- 0.20: normal
- 0.10: normal

5 spam and 5 normal.

## The equation, piece by piece

```
TPR = TP / all positives          (recall)
FPR = FP / all negatives          (1 - specificity)
AUC = sum of (FPR step) * (average of the two TPR heights)
```

**Read aloud:** "the true positive rate is the share of positives caught. The false positive rate is the share of negatives wrongly caught."

Each limit gives one point (FPR, TPR). Lowering the limit step by step from above the highest score to below the lowest moves from (0, 0) to (1, 1).

## The graph, step by step

Lower the limit one email at a time.

1. Limit above everything: nothing is caught. **(0, 0)**.
2. Let in 0.95, spam: one of 5 spams caught. **(0, 0.2)**. A step **up**.
3. Let in 0.85, spam: **(0, 0.4)**. Up.
4. Let in 0.80, normal: one of 5 normals caught. **(0.2, 0.4)**. A step **right**.
5. Let in 0.70, spam: **(0.2, 0.6)**. Up.
6. Let in 0.60, spam: **(0.2, 0.8)**. Up.
7. Let in 0.55, normal: **(0.4, 0.8)**. Right.
8. Let in 0.40, normal: **(0.6, 0.8)**. Right.
9. Let in 0.30, spam: **(0.6, 1)**. Up.
10. Let in 0.20, normal: **(0.8, 1)**. Right.
11. Let in 0.10, normal: **(1, 1)**. Right.

So the rule is: **each positive steps up by 1 / positives, each negative steps right by 1 / negatives.** The curve is a staircase from the bottom left corner to the top right corner. A good model climbs early, staying near the left side, and then runs along the top.

## The derivation

Why is the area the chance of ranking a random pair correctly?

1. Every step to the right belongs to one negative. Its width is 1 / negatives.
2. The height of the staircase at that moment is the share of positives already let in, which are exactly the positives with a **higher** score than this negative.
3. So the area of that column is (1 / negatives) times (positives above it / positives).
4. Add all the columns: the number of (positive, negative) pairs where the positive is higher, divided by the number of all pairs.
5. That is the chance that a random positive beats a random negative.

Ties count as half.

## Walkthrough with numbers

### The area

The columns under the five steps to the right have heights 0.4, 0.8, 0.8, 1 and 1, each 0.2 wide. Area: 0.2 times 4 = **0.8**.

### The same by pairs

There are 5 times 5 = 25 (spam, normal) pairs. The spam with 0.95 beats all 5 normals. 0.85 beats 5. 0.70 beats 4 (not 0.80). 0.60 beats 4. 0.30 beats 2. Total **20**, and 20 / 25 = **0.8**.

### Three special cases

- Every positive above every negative: AUC **1**.
- One swap in four emails, spam, normal, spam, normal: AUC **0.75**.
- Every positive below every negative: AUC **0**. The model is perfectly wrong; turn it around.
- Random scores: about **0.5**, the diagonal from (0, 0) to (1, 1).

### Only the order matters

Square every score. The order stays the same, so the AUC stays **0.8**. The AUC does not care whether the scores are good probabilities.

### Choosing a limit

One common choice is the point where TPR minus FPR is largest. This is called **Youden's J**. Here it is **0.6**, at (0.2, 0.8): limit 0.60, catching 4 of 5 spams and wrongly catching 1 of 5 normal emails. Another way is to put a cost on each kind of mistake and choose the cheapest limit.

## The code

```python
def roc_points(scores, labels):
    pos, neg = sum(labels), len(labels) - sum(labels)
    points, tp, fp = [(0.0, 0.0)], 0, 0
    for s, y in sorted(zip(scores, labels), reverse=True):
        if y:
            tp += 1
        else:
            fp += 1
        points.append((fp / neg, tp / pos))
    return points


def area(points):
    return sum((x2 - x1) * (y1 + y2) / 2 for (x1, y1), (x2, y2) in zip(points, points[1:]))


def pairs_won(scores, labels):
    pos = [s for s, y in zip(scores, labels) if y]
    neg = [s for s, y in zip(scores, labels) if not y]
    won = sum(1 if p > n else 0.5 if p == n else 0 for p in pos for n in neg)
    return won, len(pos) * len(neg)
```

With scikit-learn: `roc_curve` and `roc_auc_score`.

## What the sighted picture shows

A square with a staircase or a smooth curve that bulges towards the top left corner. A dashed diagonal shows random guessing. The bigger the bulge, the better. Two models are compared by drawing both curves in the same square: the one that stays higher is better at every false positive rate.

## When it goes wrong

- **Very unequal classes.** With 1000 normals, a false positive rate of 0.01 is still 10 false alarms. The ROC curve looks excellent while precision is poor. Use the [Precision-recall curve](04-precision-recall-curve.md).
- **AUC as the only goal.** You still have to choose a limit before using the model.
- **AUC below 0.5.** Usually a swapped label.
- **Comparing AUCs of 0.91 and 0.92.** On small test sets, the difference may be chance.

## The most important line

```python
points.append((fp / neg, tp / pos))
```

Every email moves the point: up for a positive, right for a negative.

## Mental model to keep

### As a picture

A judge lines up all the emails from most suspicious to least. Then she walks along the line, letting them through her gate one by one. Every spam that passes lifts her a step up a staircase; every normal email moves her a step sideways. A good judge climbs almost all the stairs before taking many steps sideways.

### As a rule, without a picture

Sort by score. Positive: step up. Negative: step right. AUC: the area under the staircase, which is the share of (positive, negative) pairs ranked correctly.

## If you get confused, explore it by touch

Line up 5 coins and 5 buttons in the order of the scores above. For each button, count the coins to its left. Add these counts: 5, 5, 4, 4 and 2 make 20. Divide by 25.

## Check yourself

1. Two positives and two negatives. In 3 of the 4 pairs, the positive scored higher. What is the AUC?
2. What does an AUC of 0.5 mean?
3. Does multiplying all scores by 2 change the AUC?

### Answers

1. 0.75.
2. The model ranks no better than chance.
3. No. The order stays the same.

## Try next

- [Precision-recall curve](04-precision-recall-curve.md)
