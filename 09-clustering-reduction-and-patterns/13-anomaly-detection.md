# Anomaly detection

- **Category**: Clustering, reduction and patterns
- **Graphs used**: values on one line.
- **Prerequisites**: [Outliers](../01-data-preparation/03-outliers.md), [Random forest](../08-trees-and-ensembles/06-random-forest.md), [Support vector machine: soft margin](../07-neighbours-probability-and-margins/06-support-vector-machine-soft-margin.md)
- **Code file**: [13-anomaly-detection.py](../code/09-clustering-reduction-and-patterns/13-anomaly-detection.py)

## The idea in plain words

An anomaly is a value that does not fit with the rest: a fraudulent payment, a failing machine, a strange reading. [Outliers](../01-data-preparation/03-outliers.md) covered simple rules for one column. This file covers three methods that also work with many columns:

- **Isolation forest:** anomalies are **easy to separate** from the rest. Random cuts isolate them in few steps.
- **Local outlier factor**, LOF: an anomaly lives in a place that is much **less crowded** than its neighbours' places.
- **One-class SVM:** learn a boundary around **normal** data, and flag anything outside it.

## The example we will use

Six daily readings: **10, 11, 12, 13, 14 and 40**. The reading 40 is clearly odd.

## The equation, piece by piece

### Isolation forest

Grow many random trees: at each node, choose a column and a random cut between its smallest and largest values. Record how many cuts it takes to isolate each point: its **path length**, h.

```
c(n)  = 2 * (ln(n - 1) + 0.5772) - 2 * (n - 1) / n       the average path length in a random tree of n points
score = 2^( -average h / c(n) )
```

- A score near 1 means anomaly. Near 0.5 means ordinary.

### Local outlier factor, with k neighbours

```
k-distance(p)      = distance to the k-th nearest neighbour of p
reach distance     = the larger of k-distance(q) and distance(p, q), for a neighbour q of p
local density, lrd = 1 / (average reach distance from p to its k neighbours)
LOF(p)             = average lrd of p's neighbours / lrd(p)
```

- LOF near 1: as crowded as its neighbours. Much above 1: anomaly.

### One-class SVM

It finds a boundary that holds most of the normal data, with a kernel. **nu** is the largest share of training points allowed outside.

## The derivation

Why anomalies have short paths:

1. A random cut between the smallest and largest value lands somewhere in the range.
2. An anomaly sits alone in an empty part of the range. Any cut through that empty part separates it at once.
3. Here, the range is 10 to 40. Any cut from 14 to 40 isolates 40 in one step: a chance of 26 / 30 = **0.867**.
4. An ordinary point such as 12, among close neighbours, can never be isolated by one cut.
5. So anomalies have short average paths, and a short path gives a score near 1.

## Walkthrough with numbers

### Isolation forest

- c(6) = **2.707**, and c(256) = **10.245**. These are the average path lengths to compare with.
- A path of 1 gives a score of **0.774**. A path of exactly c(n) gives **0.5**. A path of 4 gives **0.359**.

With 500 trees in scikit-learn, the scores (higher is stranger):

- 10: **0.48**, 11: 0.4, 12: 0.38, 13: 0.39, 14: 0.45
- 40: **0.75**

Only **40** is flagged. The edge values, 10 and 14, score a little higher than the middle, because they are easier to cut off too.

### Local outlier factor, k = 2

The distance to the 2nd nearest neighbour: 10: 2, 11: 1, 12: 1, 13: 1, 14: 2, 40: **27**.

For 40: its neighbours are 14 and 13. The reach distances are the larger of each neighbour's k-distance and the actual distance: **26** and **27**. Its local density is 1 / 26.5 = **0.038**.

Local densities of all six: 0.667, 0.667, 1, 0.667, 0.667 and **0.038**.

LOF of each: **1.25, 1.25, 0.667, 1.25, 1.25 and 17.667**.

40's neighbours live in places about 17 times more crowded than 40's own place. scikit-learn gives the same values.

### One-class SVM

The one-class SVM is best trained on **normal data only**: 10, 11, 12, 13 and 14, with nu = 0.2 and an RBF kernel with gamma 0.05. All five are inside its boundary.

New readings:

- 12: inside, rule value **0.094**
- 15: outside, **-0.106**
- 17: outside, **-0.363**
- 40: outside, **-0.725**

The further outside, the more negative. When it was instead trained with 40 included, on so few points, it drew a small boundary around 40 too, and missed it. With little data, train on clean examples.

## The code

```python
import math


def c(n):
    harmonic = math.log(n - 1) + 0.5772156649
    return 2 * harmonic - 2 * (n - 1) / n


def kdist(p, k=2):
    return knn(p, k)[-1][0]


def lrd(p, k=2):
    reach = [max(kdist(q, k), d) for d, q in knn(p, k)]
    return 1 / (sum(reach) / k)


def lof(p, k=2):
    return sum(lrd(q, k) for d, q in knn(p, k)) / k / lrd(p, k)
```

With scikit-learn: `IsolationForest(contamination="auto")`, `LocalOutlierFactor(n_neighbors=20)`, and `OneClassSVM(nu=0.05, kernel="rbf")`. The `contamination` and `nu` settings say roughly what share of the data you expect to be odd.

## What the sighted picture shows

A scatter of points with a shaded region of "normal", and a few points outside it marked in red. For LOF, each point often has a circle around it, larger for higher LOF.

## When it goes wrong

- **Anomalies in groups.** Several odd points together look like a small crowd to LOF and are not easy to isolate either.
- **Choosing the share of anomalies.** A contamination or nu setting that is too high flags normal points.
- **Many irrelevant columns.** Random cuts on useless columns waste steps; distances become alike.
- **No labels.** There is usually no answer key, so check flagged points by hand.

## The most important line

```python
return sum(lrd(q, k) for d, q in knn(p, k)) / k / lrd(p, k)
```

An anomaly lives somewhere much emptier than where its neighbours live.

## Mental model to keep

### As a picture

Isolation forest: playing twenty questions to find a person in a crowd. The one person standing alone in a corner is found with one question; someone in the middle of the crowd needs many. LOF: a house standing alone in a field, while all the houses nearest to it are in a busy street. One-class SVM: a fence around the flock; any sheep outside the fence is suspicious.

### As a rule, without a picture

Isolation forest: short random-cut paths mean anomaly, score 2^(-h / c(n)). LOF: neighbours' density over own density, much above 1 means anomaly. One-class SVM: train on normal data, flag points outside the boundary.

## If you get confused, explore it by touch

Lay six coins on a ruler at 10, 11, 12, 13, 14, and as far as you can for 40. Close your eyes and drop a pencil across the ruler at a random place. Count how often a single drop separates the far coin from the others, and how often it separates 12.

## Check yourself

1. What score does an average path of exactly c(n) give?
2. A point's LOF is 1. What does that mean?
3. Why train a one-class SVM on normal data only?

### Answers

1. 0.5.
2. It is as crowded as its neighbours: not an anomaly.
3. So the boundary learns what normal looks like, without wrapping around the anomalies.

## Try next

- The next category: recommendation and networks
