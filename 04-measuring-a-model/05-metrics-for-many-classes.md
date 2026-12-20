# Metrics for many classes

- **Category**: Measuring a model
- **Graphs used**: none. A 3 by 3 table, given row by row.
- **Prerequisites**: [Confusion matrix metrics](02-confusion-matrix-metrics.md)
- **Code file**: [05-metrics-for-many-classes.py](../code/04-measuring-a-model/05-metrics-for-many-classes.py)

## The idea in plain words

With three or more classes, each class has its own precision, recall and F1. To report one number, we must average them, and there are three ways that can tell very different stories:

- **Macro:** a plain average. Every class counts the same.
- **Weighted:** an average weighted by the size of each class.
- **Micro:** count all decisions together. For single-label problems, it equals accuracy.

There is also **top-k accuracy**: is the right class among the model's k best guesses?

## The example we will use

100 animal pictures: 50 cats, 40 dogs and 10 cows. The confusion matrix, with the truth in rows and the decision in columns:

- True cat: 40 called cat, 8 called dog, 2 called cow
- True dog: 10 called cat, 25 called dog, 5 called cow
- True cow: 0 called cat, 2 called dog, 8 called cow

## The equation, piece by piece

For class c:

```
precision_c = diagonal cell / sum of column c
recall_c    = diagonal cell / sum of row c
```

```
macro    = (1/K) * sum over classes
weighted = sum over classes of (class size / all) * score
micro    = all diagonal cells / all
```

**Read aloud:** "macro is the plain average over the K classes. Weighted gives each class its share of the data. Micro counts every correct decision together."

## The derivation

Why is micro precision equal to accuracy here?

1. Micro adds up the true positives of all classes: the whole diagonal.
2. For precision it divides by all "called c" decisions, summed over c. Every picture was called exactly one class, so that is all 100 pictures.
3. For recall it divides by all "truly c" pictures, summed over c: again all 100.
4. So micro precision, micro recall and micro F1 are all **diagonal / all**, which is accuracy.

## Walkthrough with numbers

### Each class

- **Cat:** column total 50, so precision 40 / 50 = **0.8**. Row total 50, recall **0.8**. F1 **0.8**.
- **Dog:** precision 25 / 35 = **0.714**. Recall 25 / 40 = **0.625**. F1 **0.667**.
- **Cow:** precision 8 / 15 = **0.533**. Recall 8 / 10 = **0.8**. F1 **0.64**.

### The three averages of F1

- **Macro:** (0.8 + 0.667 + 0.64) / 3 = **0.702**
- **Weighted:** 0.5 times 0.8, plus 0.4 times 0.667, plus 0.1 times 0.64 = **0.731**
- **Micro:** 73 / 100 = **0.73**, the accuracy

Macro precision and recall are 0.683 and 0.742. Weighted are 0.739 and 0.73.

### Which to report

- **Macro** if every class matters equally, especially the small ones. Here the cows, only 10 pictures, count as much as the 50 cats.
- **Weighted** or micro if what matters is the overall number of right decisions.
- Report the per-class scores too. The averages hide that dogs are the weak point.

### Top-k accuracy

Four pictures, with scores for cat, dog and cow:

- (0.5, 0.3, 0.2), truly cat: top 1 right.
- (0.4, 0.35, 0.25), truly dog: top 1 says cat, wrong. Top 2 includes dog.
- (0.1, 0.2, 0.7), truly cat: top 2 is cow and dog, wrong.
- (0.3, 0.6, 0.1), truly cow: top 2 is dog and cat, wrong.

Top-1 accuracy: **0.25**. Top-2: **0.5**. Top-5 accuracy is common for problems with 1000 classes.

## The code

```python
def per_class(table):
    k = len(table)
    out = []
    for c in range(k):
        tp = table[c][c]
        predicted = sum(table[i][c] for i in range(k))
        real = sum(table[c])
        p, rc = tp / predicted, tp / real
        out.append((p, rc, 2 * p * rc / (p + rc), real))
    return out


def averages(table):
    rows = per_class(table)
    n = sum(map(sum, table))
    macro = [sum(row[i] for row in rows) / len(rows) for i in range(3)]
    weighted = [sum(row[i] * row[3] for row in rows) / n for i in range(3)]
    micro = sum(table[c][c] for c in range(len(table))) / n
    return macro, weighted, micro


def top_k(scores, truth, k):
    hits = 0
    for s, t in zip(scores, truth):
        best = sorted(range(len(s)), key=lambda c: -s[c])[:k]
        hits += t in best
    return hits / len(truth)
```

With scikit-learn: `classification_report`, `f1_score(average="macro")` and the same with `"weighted"` and `"micro"`, and `top_k_accuracy_score`.

## What the sighted picture shows

A square heat map with the true classes as rows and the predicted classes as columns. A dark diagonal means good. Off-diagonal dark cells show which classes get confused, here "true dog, called cat" with 10.

## When it goes wrong

- **Reporting only accuracy with unequal classes.** A model that never says cow loses only 10 percent of accuracy.
- **Macro with tiny classes.** A class with 3 examples can swing the average a lot.
- **Comparing macro from one paper with weighted from another.**
- **Multi-label problems.** There, micro no longer equals accuracy.

## The most important line

```python
p, rc = tp / predicted, tp / real
```

Precision divides by a column, recall by a row.

## Mental model to keep

### As a picture

A school with three classes of very different size reports exam results. Macro asks each class teacher for her class average and averages the three. Weighted gives the big class more say. Micro ignores the classes and counts every pass in the school.

### As a rule, without a picture

Per class: diagonal over column is precision, diagonal over row is recall. Macro: plain average. Weighted: by class size. Micro: diagonal over all, which is accuracy. Always also show the per-class numbers.

## If you get confused, explore it by touch

Put the table on a chessboard corner: three rows of three squares, with beans for the counts. Run a finger down a column for precision, along a row for recall. The diagonal squares hold the correct ones.

## Check yourself

1. Two classes have F1 scores 0.9 and 0.3. What is the macro F1?
2. A model gets 80 of 100 right. What is the micro F1?
3. Why might macro F1 be lower than weighted F1?

### Answers

1. 0.6.
2. 0.8.
3. Small classes, which the model handles worse, count as much as large ones.

## Try next

- [Clustering metrics](06-clustering-metrics.md)
