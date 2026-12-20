# K-means

- **Category**: Clustering, reduction and patterns
- **Graphs used**: people standing in a room, given by coordinates.
- **Prerequisites**: [Hierarchical clustering](01-hierarchical-clustering.md), [Clustering metrics](../04-measuring-a-model/06-clustering-metrics.md)
- **Code file**: [02-k-means.py](../code/09-clustering-reduction-and-patterns/02-k-means.py)

## The idea in plain words

K-means splits people into k groups, each around a **centre**. It repeats two steps:

1. **Assign:** every person joins the nearest centre.
2. **Update:** every centre moves to the average position of its members.

It stops when nothing changes. The goal is to make the **inertia**, the total squared distance of people to their own centre, small.

Also in this file: **k-means++**, a better way to choose the starting centres; **mini-batch** k-means for large data; and how to choose k.

## The example we will use

Seven people stand in a room:

- **Near the corner:** (1, 1), (2, 1) and (1, 2)
- **Far side:** (6, 5), (7, 5) and (6, 6)
- **In between:** (4, 3)

We want k = 2 groups. The starting centres are deliberately poor: (1, 1) and (2, 1), both in the near corner.

## The equation, piece by piece

```
inertia = sum over people of (distance to their own centre)^2
centre  = average of the positions of its members
```

## The derivation

Why the inertia never goes up:

1. **Assign step:** each person moves to the nearest centre. Their squared distance can only shrink or stay the same.
2. **Update step:** for a fixed group, the point that makes the sum of squared distances smallest is the average. This is the same reason a regression leaf uses the mean, see [Regression tree](../08-trees-and-ensembles/03-regression-tree.md). So moving the centre to the average can only shrink the sum.
3. Both steps lower the inertia or leave it unchanged, and there are only finitely many ways to group the people. So k-means always stops.

But it stops at a **local** best, which depends on the start. It may not be the best grouping possible.

## Walkthrough with numbers

### From a poor start

The inertia at the start, with centres (1, 1) and (2, 1): **123**.

**Round 1.** Assign: (1, 1) and (1, 2) are nearest to the first centre. Everyone else, including the far side, is nearest to (2, 1). Update: the centres move to **(1, 1.5)** and **(5, 4)**. Inertia **15.75**.

**Round 2.** Assign: the three corner people join the first centre, and the other four the second. Update: **(1.333, 1.333)** and **(5.75, 4.75)**. Inertia **10.833**.

**Round 3.** Nobody changes group. The centres stay. Inertia **10.833**. Done.

The person at (4, 3) joined the far-side group.

### Getting stuck with k = 3

- Start with all three centres in the near corner, at (1, 1), (2, 1) and (1, 2). K-means ends with centres **(1.5, 1), (5.75, 4.75) and (1, 2)**: the near corner is split in two, and the far side and the middle share one centre. Inertia **10**.
- Start with one centre in each region, at (1, 1), (6, 5) and (7, 5). It ends with **(1.333, 1.333), (4, 3) and (6.333, 5.333)**. Inertia **2.667**.

Same data, same k, different results. Libraries run k-means several times from different starts and keep the best.

### k-means++

Choose the first centre at random, say (1, 1). Each next centre is chosen at random, with a chance in proportion to its **squared distance** from the nearest centre already chosen.

The squared distances from (1, 1): 0, 1, 1, 41, 52, 50 and 13. Their total is 158. So the chances are:

- the corner people: **0, 0.006 and 0.006**
- the far side: **0.259, 0.329 and 0.316**
- the middle person: **0.082**

The chance that the second centre lands on the far side is **0.905**. Far-away places are preferred, so the starts are spread out.

### Mini-batch

With millions of people, each round uses only a small random batch. Each centre moves a little towards each new member: by 1 / (the number of members it has seen so far).

A centre starting at (5, 5) sees the people at (6, 5), (7, 5) and (6, 6) in turn. It moves fully to the first, half-way to the second, and a third of the way to the third. It ends at **(6.333, 5.333)**, which is exactly their average.

### Choosing k

Inertia for k = 1, 2, 3 and 4: **64.286, 10.083, 2.667 and 1.833**.

The big drop is from 1 to 2; after 3, little is gained. The elbow suggests 2 or 3.

Mean silhouette for k = 2, 3 and 4: **0.656, 0.556 and 0.324**. The silhouette prefers **2**. See [Clustering metrics](../04-measuring-a-model/06-clustering-metrics.md).

## The code

```python
import math


def nearest(p, centres):
    return min(range(len(centres)), key=lambda k: math.dist(p, centres[k]))


def cost(centres):
    return sum(math.dist(p, centres[nearest(p, centres)]) ** 2 for p in POINTS)


def step(centres):
    groups = [[p for p in POINTS if nearest(p, centres) == k] for k in range(len(centres))]
    return [tuple(sum(p[i] for p in g) / len(g) for i in range(2)) for g in groups], groups
```

With scikit-learn: `KMeans(n_clusters=2, init="k-means++", n_init=10)` and `MiniBatchKMeans`. From the same poor start, it finds the same centres.

## What the sighted picture shows

Dots coloured by group, each group's centre marked with a large cross. An animation shows the crosses jumping round by round, and the colours of a few dots changing, until everything settles.

## When it goes wrong

- **Groups that are not round.** K-means draws straight borders halfway between centres, so it cuts long or curved groups wrongly.
- **Groups of very different sizes or spreads.** A big group may be split, and a small one swallowed.
- **Unscaled columns.** Distance decides everything.
- **Outliers.** An average is pulled towards them. See [K-medoids and k-modes](03-k-medoids-and-k-modes.md).
- **Categories.** An average of colours makes no sense.

## The most important line

```python
return [tuple(sum(p[i] for p in g) / len(g) for i in range(2)) for g in groups], groups
```

Every centre moves to the average of its members.

## Mental model to keep

### As a picture

Two ice-cream sellers on a beach. Each walks to the middle of the customers who come to them. Then customers switch to whichever seller is now closer. The sellers walk again. After a few rounds, nobody switches, and the sellers stand still, each in the middle of their own crowd.

### As a rule, without a picture

Assign to the nearest centre, move each centre to its members' average, repeat. Inertia never rises, but the result depends on the start. Use k-means++ and several starts. Choose k with the elbow or the silhouette.

## If you get confused, explore it by touch

Place seven coins on a grid and two markers as centres. Slide each coin a little towards its nearest marker to show its group. Move each marker to the middle of its coins. Repeat until nothing changes.

## Check yourself

1. A group has members at 2, 4 and 9 on a line. Where is its centre?
2. With squared distances 0, 1, 4 and 4, what is the k-means++ chance of choosing one particular point at squared distance 4?
3. Can the inertia go up between rounds?

### Answers

1. 5.
2. 4 / 9 = 0.444.
3. No. Both steps can only lower it or keep it.

## Try next

- [K-medoids and k-modes](03-k-medoids-and-k-modes.md)
