# Clustering metrics

- **Category**: Measuring a model
- **Graphs used**: points on one line, given by their positions.
- **Prerequisites**: [Vectors](../00-foundations/10-vectors.md), [Describing data with numbers](../00-foundations/14-describing-data-with-numbers.md)
- **Code file**: [06-clustering-metrics.py](../code/04-measuring-a-model/06-clustering-metrics.py)

## The idea in plain words

A clustering method puts points into groups without any answers. How do we know if the groups are good? Two kinds of measure exist:

- **Without answers**, from the points alone: inertia, silhouette, Calinski-Harabasz and Davies-Bouldin. They ask whether the groups are tight and far apart.
- **With answers**, when true groups happen to be known: the Rand index and the adjusted Rand index.

Clustering methods themselves have their own walkthroughs later. Here they have already done their work.

## The example we will use

Six points on a line, at positions:

```
1, 2, 3, 8, 9, 13
```

The clustering made two groups: **A = 1, 2, 3** and **B = 8, 9, 13**. Their centres are **2 and 10**.

For the measures with answers, suppose the truth is three groups: (1, 2, 3), (8, 9) and (13).

## The equation, piece by piece

```
inertia    = sum of squared distances from each point to its own centre
silhouette = (b - a) / max(a, b)
```

- **a** is the average distance from the point to the others in its own group.
- **b** is the average distance from the point to the members of the nearest other group.

Silhouette is near 1 when the point is well inside its group, near 0 when it is on the border, and negative when it seems to be in the wrong group.

```
Calinski-Harabasz = (spread between groups / (K - 1)) / (spread within groups / (n - K))
Davies-Bouldin    = average over groups of the worst (spread_i + spread_j) / (distance between centres)
```

Higher is better for Calinski-Harabasz. Lower is better for Davies-Bouldin.

```
Rand index = pairs on which both groupings agree / all pairs
```

Agree means: both put the two points together, or both keep them apart. The **adjusted** Rand index subtracts what random groupings would get, so that random scores near 0.

## The derivation

Why can inertia not choose the number of groups by itself?

1. Inertia adds up squared distances to the nearest centre.
2. Adding a centre can only bring some points closer, never further.
3. With as many groups as points, every point is its own centre, and inertia is **0**.
4. So inertia always falls as K grows. We look for the **elbow**: the K after which it falls only a little.

Silhouette does not have this problem, because it also measures how far the next group is.

## Walkthrough with numbers

### Inertia for different numbers of groups

- K = 1, all points around 6: **112**
- K = 2, our groups: 2 + 14 = **16**
- K = 3, with 13 alone: **2.5**

From 112 to 16 is a big drop. From 16 to 2.5 is smaller. The elbow suggests 2, though 3 is also reasonable here.

### Silhouette, point by point

Take point 3:

- a: distances to 1 and 2 are 2 and 1, average **1.5**
- b: distances to 8, 9 and 13 are 5, 6 and 10, average **7**
- silhouette: (7 - 1.5) / 7 = **0.786**

All six: 0.833, 0.875, 0.786, 0.5, 0.643 and 0.591. Point 8 is lowest, at 0.5, because it lies nearest to the other group. The mean silhouette is **0.705**.

A bad split, (1, 2) and (3, 8, 9, 13), gives a mean of only **0.385**.

### The other two

- Calinski-Harabasz: **24**
- Davies-Bouldin: **0.333**

### Against the true groups

There are 15 pairs of points. Our two groups and the true three disagree only on the pairs that join 13 with 8 and with 9: we put them together, the truth keeps them apart. 13 of 15 agree.

- Rand index: **0.867**
- Adjusted Rand index: **0.706**

## The code

```python
def inertia(points, labels):
    total = 0
    for members in groups(points, labels).values():
        centre = sum(members) / len(members)
        total += sum((p - centre) ** 2 for p in members)
    return total


def silhouette(points, labels):
    out = []
    g = groups(points, labels)
    for p, l in zip(points, labels):
        own = [q for q in g[l] if q != p] or [p]
        a = sum(abs(p - q) for q in own) / len(own)
        b = min(sum(abs(p - q) for q in m) / len(m) for k, m in g.items() if k != l)
        out.append((b - a) / max(a, b))
    return out


def calinski_harabasz(points, labels):
    g = groups(points, labels)
    n, k = len(points), len(g)
    mean = sum(points) / n
    between = sum(len(m) * (sum(m) / len(m) - mean) ** 2 for m in g.values())
    return (between / (k - 1)) / (inertia(points, labels) / (n - k))


def davies_bouldin(points, labels):
    g = list(groups(points, labels).values())
    centre = [sum(m) / len(m) for m in g]
    spread = [sum(abs(p - c) for p in m) / len(m) for m, c in zip(g, centre)]
    worst = [max((spread[i] + spread[j]) / abs(centre[i] - centre[j]) for j in range(len(g)) if j != i) for i in range(len(g))]
    return sum(worst) / len(g)


def rand_index(a, b):
    pairs = [(i, j) for i in range(len(a)) for j in range(i + 1, len(a))]
    agree = sum((a[i] == a[j]) == (b[i] == b[j]) for i, j in pairs)
    return agree / len(pairs)
```

With scikit-learn: `silhouette_score`, `silhouette_samples`, `calinski_harabasz_score`, `davies_bouldin_score` and `adjusted_rand_score`. The k-means model has `inertia_`.

## What the sighted picture shows

The elbow plot: K on x and inertia on y, falling steeply and then flattening, like a bent arm. The silhouette plot: one horizontal bar per point, grouped by cluster, with the length showing the silhouette value; a dashed line marks the average.

## When it goes wrong

- **Groups of different shapes.** These measures prefer round, equally sized groups. A long curved group can be correct and still score badly.
- **Unscaled data.** Distances are dominated by the largest column.
- **Treating a good score as proof.** Any data can be cut into groups. The measure says the cut is tidy, not that it means anything.
- **Inertia across different K** without the elbow logic: it always prefers more groups.

## The most important line

```python
out.append((b - a) / max(a, b))
```

Close to my own group, far from the next one.

## Mental model to keep

### As a picture

Guests at a wedding stand in groups. For each guest, ask: how far am I from my own group, and how far from the nearest other group? If my own group is close and the next is far, I am in the right place. If the next group is just as close, I am standing on the border.

### As a rule, without a picture

Inertia: tightness, always falls with more groups, use the elbow. Silhouette: (b - a) / max(a, b), from -1 to 1. Calinski-Harabasz: higher is better. Davies-Bouldin: lower is better. Rand and adjusted Rand: agreement with known groups.

## If you get confused, explore it by touch

Put six coins on a ruler at 1, 2, 3, 8, 9 and 13 cm. Push the first three together into one heap and the last three into another. Feel how the coin at 8 is the closest to the wrong heap.

## Check yourself

1. A point has a = 2 and b = 6. What is its silhouette?
2. Why does inertia always fall when you add a group?
3. A silhouette is negative. What does it suggest?

### Answers

1. (6 - 2) / 6 = 0.667.
2. A new centre can only bring points closer.
3. The point is closer to another group than to its own.

## Try next

- [Text and speech metrics](07-text-and-speech-metrics.md)
