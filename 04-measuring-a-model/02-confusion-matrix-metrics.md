# Confusion matrix metrics

- **Category**: Measuring a model
- **Graphs used**: none. A 2 by 2 table, given cell by cell.
- **Prerequisites**: [Probability by counting people](../00-foundations/16-probability-by-counting.md)
- **Code file**: [02-confusion-matrix-metrics.py](../code/04-measuring-a-model/02-confusion-matrix-metrics.py)

## The idea in plain words

A spam filter has made its decisions. Each email lands in one of four boxes, depending on the truth and on the decision. These four counts are the **confusion matrix**. Every classification metric is a different way of dividing them.

Accuracy is the famous one, and often the worst one. This file shows why, and what to use instead.

## The example we will use

100 emails: 20 are spam and 80 are normal.

- **True positive, TP = 15:** spam, and caught.
- **False negative, FN = 5:** spam, but let through.
- **False positive, FP = 10:** normal, but sent to spam.
- **True negative, TN = 70:** normal, and let through.

"Positive" means the class we are looking for, here spam.

## The equation, piece by piece

The table, with the truth in rows and the decision in columns:

- Row "truly spam": 15 caught, 5 missed
- Row "truly normal": 10 wrongly caught, 70 let through

```
accuracy    = (TP + TN) / all
precision   = TP / (TP + FP)
recall      = TP / (TP + FN)
specificity = TN / (TN + FP)
F1          = 2 * precision * recall / (precision + recall)
balanced    = (recall + specificity) / 2
```

- **Precision:** of the emails we called spam, how many were spam?
- **Recall**, also called sensitivity or true positive rate: of the real spam, how much did we catch?
- **Specificity:** of the normal emails, how many did we leave alone?
- **F1:** one number that is high only if both precision and recall are high.

### F-beta

```
F_beta = (1 + beta^2) * precision * recall / (beta^2 * precision + recall)
```

beta above 1 cares more about recall. Below 1, more about precision.

### Cohen's kappa and MCC

```
kappa = (accuracy - chance accuracy) / (1 - chance accuracy)
MCC   = (TP*TN - FP*FN) / square root of ((TP+FP)(TP+FN)(TN+FP)(TN+FN))
```

Both are 0 for guessing and 1 for perfect. MCC is the correlation between truth and decision.

## The derivation

### Why F1 uses the harmonic mean

1. We want one number that falls sharply if **either** precision or recall is poor.
2. The plain average of 0.9 and 0.1 is 0.5, which hides the 0.1.
3. The harmonic mean is `2 / (1/P + 1/R)`. A small value has a large 1/value, which dominates the bottom of the fraction.
4. Multiply top and bottom by P times R: **`2PR / (P + R)`**.

For 0.9 and 0.1 it gives **0.18**. It is never above the smaller of the two by much.

### Where chance accuracy comes from

1. The filter calls 25 of 100 emails spam, a share of 0.25. The truth has 20 spam, a share of 0.2.
2. If the decisions were random with those shares, they would agree on spam with probability 0.25 times 0.2 = 0.05.
3. And on normal with probability 0.75 times 0.8 = 0.6.
4. Chance accuracy: **0.65**. Kappa measures how far above this we are.

## Walkthrough with numbers

- Accuracy: 85 / 100 = **0.85**
- Precision: 15 / 25 = **0.6**
- Recall: 15 / 20 = **0.75**
- Specificity: 70 / 80 = **0.875**
- F1: **0.667**
- Balanced accuracy: **0.812**
- F2, recall weighted more: **0.714**. F0.5: **0.625**.
- Kappa: (0.85 - 0.65) / 0.35 = **0.571**
- MCC: the top is 15 times 70 minus 10 times 5 = 1000, and the result is **0.577**

### The lazy filter

A filter that never calls anything spam: TP 0, FN 20, FP 0, TN 80.

- Accuracy: **0.8**. Looks fine.
- Recall: **0**. Useless.
- Balanced accuracy: **0.5**. Kappa: **0**.

Accuracy rewarded doing nothing. The others did not.

### Which one to report

- Missing a positive is costly, as with spam that hides a fraud: **recall**, or F2.
- A false alarm is costly, as with sending a real email to the spam folder: **precision**, or F0.5.
- Both matter, and classes are unequal: **F1**, **MCC** or balanced accuracy.

## The code

```python
import math


def scores(tp, fn, fp, tn):
    n = tp + fn + fp + tn
    accuracy = (tp + tn) / n
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn)
    specificity = tn / (tn + fp)
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    balanced = (recall + specificity) / 2
    return accuracy, precision, recall, specificity, f1, balanced


def f_beta(precision, recall, beta):
    return (1 + beta ** 2) * precision * recall / (beta ** 2 * precision + recall)


def kappa(tp, fn, fp, tn):
    n = tp + fn + fp + tn
    seen = (tp + tn) / n
    chance = ((tp + fp) / n) * ((tp + fn) / n) + ((fn + tn) / n) * ((fp + tn) / n)
    return (seen - chance) / (1 - chance)


def mcc(tp, fn, fp, tn):
    top = tp * tn - fp * fn
    return top / math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
```

With scikit-learn: `confusion_matrix`, `classification_report`, `precision_score`, `recall_score`, `f1_score`, `fbeta_score`, `balanced_accuracy_score`, `cohen_kappa_score` and `matthews_corrcoef`. Note that scikit-learn's `confusion_matrix` sorts the classes, so with 0 and 1 the first row is the negatives.

## What the sighted picture shows

A 2 by 2 grid of coloured squares with a count in each. The diagonal from top left to bottom right holds the correct decisions and is usually darker. The other two squares hold the mistakes.

## When it goes wrong

- **Accuracy with unequal classes.** It hides failure, as above.
- **Rows and columns swapped.** Libraries differ. Check with one known example.
- **Precision for a model that never says yes.** It divides by 0. Libraries then report 0 and warn.
- **One threshold only.** Every metric here depends on the limit used to say yes. The next walkthrough looks at all limits at once.

## The most important line

```python
f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
```

High only when both are high.

## Mental model to keep

### As a picture

A fisherman with a net. Recall is how many of the fish in the lake ended up in his net. Precision is how much of what is in his net is fish and not old boots. A huge net catches every fish and every boot. A tiny net catches only fish, but very few.

### As a rule, without a picture

Four boxes: TP, FN, FP, TN. Precision divides by what you called positive. Recall divides by what is truly positive. F1 is their harmonic mean. With unequal classes, never trust accuracy alone.

## If you get confused, explore it by touch

Put 20 coins and 80 buttons in a bag. Pull out 25 things that you think are coins: you get 15 coins and 10 buttons. Precision is 15 of the 25 in your hand. Recall is 15 of the 20 coins in the bag.

## Check yourself

1. TP 8, FN 2, FP 8. What are recall, precision and F1?
2. A model has accuracy 0.95 on data with 5 percent positives. Can it still be useless?
3. Which F-beta favours recall?

### Answers

1. Recall 0.8, precision 0.5, F1 0.615.
2. Yes. Saying "no" every time gives 0.95.
3. Any beta above 1, such as F2.

## Try next

- [ROC curve and AUC](03-roc-curve-and-auc.md)
