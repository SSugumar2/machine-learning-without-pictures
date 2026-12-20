# K-medoids and k-modes

- **Category**: Clustering, reduction and patterns
- **Graphs used**: people standing on a line, given by positions.
- **Prerequisites**: [K-means](02-k-means.md), [Distance measures](../07-neighbours-probability-and-margins/01-distance-measures.md)
- **Code file**: [03-k-medoids-and-k-modes.py](../code/09-clustering-reduction-and-patterns/03-k-medoids-and-k-modes.py)

## The idea in plain words

K-means puts each centre at an average. Sometimes an average makes no sense:

- **Outliers** pull an average far from everyone.
- **Categories** cannot be averaged: there is no average of red and blue.
- Some distances, such as between words or between routes, do not come with any average at all.

**K-medoids** uses a real member as each centre: the one with the smallest total distance to the others in its group. This member is the **medoid**.

**K-modes** is k-means for categories. Its centre is the **mode** of each column, the most common value, and its distance is the number of columns that differ.

## The example we will use

For medoids, five values on a line: **1, 2, 3, 4 and 100**.

For k-medoids with two groups, six positions: **1, 2, 3, 8, 9 and 30**.

For k-modes, six products, each with a colour, size and shape:

1. red, small, round
2. red, large, round
3. blue, small, round
4. blue, large, square
5. green, large, square
6. blue, large, square

## The equation, piece by piece

```
medoid = the member m that makes the sum of distance(member, m) smallest
k-medoids cost = sum over people of the distance to their nearest medoid
```

The usual method, **PAM** (partitioning around medoids):

```
start with k medoids
repeat:
    try every swap of one medoid with one non-medoid
    make the swap that lowers the cost most
until no swap helps
```

For k-modes:

```
distance = number of columns where two rows differ
mode     = the most common value in each column
```

## The derivation

Why the medoid resists outliers, but the mean does not:

1. The mean makes the sum of **squared** distances smallest. A point 96 away adds 96^2 = 9216, which dominates, so the mean moves towards it.
2. The medoid uses plain distances, and must be a real member. On a line, the best member is near the middle of the order, like a median. An outlier is only one vote in that order.

## Walkthrough with numbers

### Mean against medoid

For 1, 2, 3, 4 and 100:

- The **mean** is **22**. Nobody stands anywhere near it.
- The total distance from each value to all others: 105, 102, **101**, 102 and 390.
- The **medoid** is **3**, with a total of 101.

### PAM on six positions

Start with the medoids **1 and 2**. Every person goes to the nearer one, and the total distance is **42**.

Try every swap. The best is to swap **1 out and 30 in**, which lowers the cost to **15**. The medoids are now 2 and 30.

From medoids 2 and 8, with a cost of **25**, the best swap again gives **15**.

So with k = 2, PAM gives the far point at 30 a group of its own, with medoid 30, and puts 1, 2, 3, 8 and 9 around medoid 2. K-means with groups (1, 2, 3) and (8, 9, 30) would put a centre at **15.67**, where nobody stands.

### K-modes

The mismatches of product 1 with each product: **0, 1, 1, 3, 3 and 3**.

Group products 1 to 3 and 4 to 6:

- Mode of 1 to 3: **red, small, round**. Red appears twice, small twice, round three times.
- Mode of 4 to 6: **blue, large, square**.

Each product's nearest mode: products 1 to 3 to the first, and 4 to 6 to the second. The total mismatch is **3**: product 2 differs from its mode in size, product 3 in colour, and product 5 in colour.

For data with both numbers and categories, **k-prototypes** adds the squared distance of the number columns to a weighted count of category mismatches.

## The code

```python
def total(m, vals=VALUES):
    return sum(abs(v - m) for v in vals)


def pam_cost(meds):
    return sum(min(abs(p - m) for m in meds) for p in P)


def mismatch(a, b):
    return sum(x != y for x, y in zip(a, b))


def mode(rows):
    return tuple(max(sorted(set(c)), key=c.count) for c in zip(*rows))
```

With the package scikit-learn-extra: `KMedoids(n_clusters=2, method="pam")`. With the package kmodes: `KModes` and `KPrototypes`. These packages are not used in the code file; everything is computed by hand.

## What the sighted picture shows

The same coloured dot picture as k-means, but each group's centre is circled on one of the actual dots, rather than a cross floating between them.

## When it goes wrong

- **Slow.** PAM tries every swap, so it suits hundreds or a few thousand points. Faster versions, such as CLARA, work on samples.
- **Ties in modes.** Two values may be equally common. Libraries pick one.
- **Matching distance is crude.** It treats "red against crimson" the same as "red against blue".
- **Choosing k** still needs the elbow, the silhouette, or knowledge of the data.

## The most important line

```python
return sum(abs(v - m) for v in vals)
```

The centre is the member with the smallest total distance, never an invented point.

## Mental model to keep

### As a picture

A village choosing where to hold its weekly meeting. K-means would hold it at the average position of all the houses, which might be in the middle of a lake. K-medoids holds it in one of the actual houses, the one that is easiest for everyone to reach. One far-off farm does not move it much.

### As a rule, without a picture

Medoid: the member with the smallest total distance. PAM: swap medoids while the cost falls. K-modes: mode per column, distance = number of mismatched columns. Use when averages make no sense or outliers matter.

## If you get confused, explore it by touch

Put five coins on a ruler at 1, 2, 3, 4 and 100 centimetres, or as far as the table allows for the last. For each coin, count the total distance to the others with a tape. The coin with the smallest total is the medoid.

## Check yourself

1. What is the medoid of 5, 6 and 50? And the mean?
2. Two rows are (red, small, round) and (red, large, square). What is their matching distance?
3. Why can a medoid be used with any distance measure, but a mean cannot?

### Answers

1. Medoid 6. Mean 20.33.
2. 2.
3. A medoid only needs distances between members; a mean needs to add and divide positions.

## Try next

- [DBSCAN](04-dbscan.md)
