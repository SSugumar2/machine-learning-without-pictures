# Hierarchical clustering

- **Category**: Clustering, reduction and patterns
- **Graphs used**: people standing in a room, given by coordinates. The dendrogram is a nested list.
- **Prerequisites**: [Distance measures](../07-neighbours-probability-and-margins/01-distance-measures.md), [Clustering metrics](../04-measuring-a-model/06-clustering-metrics.md)
- **Code file**: [01-hierarchical-clustering.py](../code/09-clustering-reduction-and-patterns/01-hierarchical-clustering.py)

## The idea in plain words

Hierarchical clustering does not ask how many groups you want. It builds a whole family tree of groups.

- **Agglomerative**, from the bottom up: start with every person as their own group. Repeatedly join the two closest groups, until everyone is in one group.
- **Divisive**, from the top down: start with everyone together, and repeatedly split a group in two.

Agglomerative is far more common. The open question is what "the distance between two groups" means. This choice is called the **linkage**.

The record of who joined whom, and at what distance, is the **dendrogram**. Cutting it at a chosen height gives the groups.

## The example we will use

Five people stand in a room:

- **Asha** at (0, 0)
- **Ben** at (0, 1)
- **Chitra** at (4, 0)
- **Dev** at (4, 3)
- **Esha** at (9, 1)

All ten distances between them:

- Asha to Ben **1**, to Chitra **4**, to Dev **5**, to Esha **9.055**
- Ben to Chitra **4.123**, to Dev **4.472**, to Esha **9**
- Chitra to Dev **3**, to Esha **5.099**
- Dev to Esha **5.385**

## The equation, piece by piece

The distance between group G and group H:

```
single:    the smallest distance between a member of G and a member of H
complete:  the largest such distance
average:   the average of all such distances
centroid:  the distance between the centres of G and H
Ward:      how much the total squared spread grows if G and H are joined
```

For Ward:

```
growth = (size G * size H) / (size G + size H) * (distance between centres)^2
```

## The derivation

Why Ward's growth has that form:

1. The squared spread of a group is the sum of squared distances of its members to its centre.
2. When G and H are joined, the new centre lies between their centres, weighted by their sizes.
3. Every member of G is now further from the centre than before. Adding up the extra for all members of both groups, the inside parts cancel, and only the gap between the two centres remains.
4. The result is (n_G n_H / (n_G + n_H)) times the squared distance between the centres.

For two single people one unit apart: (1 times 1 / 2) times 1 = **0.5**.

## Walkthrough with numbers

### Single linkage

1. **Asha joins Ben** at 1, the smallest distance in the room.
2. **Chitra joins Dev** at 3.
3. **Asha and Ben join Chitra and Dev** at **4**: the closest pair across the two groups is Asha and Chitra.
4. **Esha joins everyone** at **5.099**: her closest person is Chitra.

### Complete linkage

1. Asha joins Ben at 1.
2. Chitra joins Dev at 3.
3. Asha and Ben join Chitra and Dev at **5**: the furthest pair across them is Asha and Dev.
4. Esha joins everyone at **9.055**: her furthest person is Asha.

### Average and centroid

- **Average:** the same order, at heights 1, 3, **4.399** and **7.135**.
- **Centroid:** the same order, at heights 1, 3, **4.123** and **7**.

### Ward

1. Asha joins Ben, growth **0.5**.
2. Chitra joins Dev, growth **4.5**.
3. **Esha joins Chitra and Dev**, growth **16.833**.
4. Asha and Ben join the rest, growth **39.367**.

Ward joined Esha to Chitra and Dev before joining the two pairs. It prefers groups that stay compact, and joining two pairs of two would spread more.

### The dendrogram as a nested list

For single linkage, read from the inside out:

- ( ( (Asha, Ben) at 1, (Chitra, Dev) at 3 ) at 4, Esha ) at 5.099

For Ward:

- ( (Asha, Ben), ( (Chitra, Dev), Esha ) )

### Cutting the tree

Cut at a height of 4.5, which keeps only the joins below 4.5:

- **Single:** two groups: {Asha, Ben, Chitra, Dev} and {Esha}.
- **Complete:** three groups: {Asha, Ben}, {Chitra, Dev} and {Esha}.

### Divisive

A divisive method could split everyone into two first, for example with [K-means](02-k-means.md) for k = 2. Here it puts **Esha** alone on one side, then splits the rest again. This is called bisecting k-means.

### Heights in SciPy

SciPy's `linkage` gives the same heights for single, complete and average. For Ward it reports a different height, the square root of 2 times our growth: **1, 3, 5.802 and 8.873**. The order of joins is the same.

## The code

```python
import math


def link(g, h, how):
    pairs = [d(a, b) for a in g for b in h]
    if how == "single":
        return min(pairs)
    if how == "complete":
        return max(pairs)
    if how == "average":
        return sum(pairs) / len(pairs)
    if how == "centroid":
        return math.dist(centre(g), centre(h))
    if how == "ward":
        # how much the total squared spread grows when g and h are joined
        return len(g) * len(h) / (len(g) + len(h)) * math.dist(centre(g), centre(h)) ** 2


def agglomerate(how):
    groups = [(n,) for n in NAMES]
    steps = []
    while len(groups) > 1:
        i, j = min(((i, j) for i in range(len(groups)) for j in range(i + 1, len(groups))),
                   key=lambda p: link(groups[p[0]], groups[p[1]], how))
        h = link(groups[i], groups[j], how)
        steps.append((groups[i], groups[j], r(h)))
        joined = groups[i] + groups[j]
        groups = [g for k, g in enumerate(groups) if k not in (i, j)] + [joined]
    return steps
```

With SciPy: `scipy.cluster.hierarchy.linkage(X, "single")` and `fcluster(Z, 4.5, "distance")`. With scikit-learn: `AgglomerativeClustering(n_clusters=2, linkage="ward")`.

## What the sighted picture shows

A dendrogram: the names along the bottom, and upside-down U-shaped brackets joining them. The height of each bracket is the distance at which the two groups joined. A horizontal line drawn across the picture at some height cuts the tree, and the brackets it crosses are the groups.

## When it goes wrong

- **Single linkage chains.** A line of people, each close to the next, becomes one long group even if its ends are far apart.
- **Complete linkage is pulled by outliers.** One far person makes a whole group seem far.
- **Slow.** It compares all pairs: with n people, about n squared distances, and more work for every join.
- **No undo.** A join is never reversed, even if it turns out poor later.

## The most important line

```python
return min(pairs)
```

Change this one line, to max, to an average, or to a centre distance, and you have a different linkage.

## Mental model to keep

### As a picture

A party where people arrive as strangers. The two who stand closest start chatting and become a pair. Then the next closest two, perhaps a person and a pair, merge. Small circles keep merging into larger ones until the whole room is one crowd. The dendrogram is the guest book of who joined whom, and when.

### As a rule, without a picture

Start with singles. Join the closest two groups. Single: nearest pair. Complete: furthest pair. Average: mean of all pairs. Centroid: centres. Ward: smallest growth of squared spread. Cut the tree at a height to get groups.

## If you get confused, explore it by touch

Place five coins at the positions of the example on a squared grid. Push together the two closest coins, then the next two, and so on, noting the distance each time. Try again with the "furthest pair" rule and compare the notes.

## Check yourself

1. Three distances between two groups are 2, 5 and 7. What are the single, complete and average linkages?
2. Why can single linkage form long chains?
3. What does cutting the dendrogram lower down do?

### Answers

1. 2, 7 and 4.667.
2. Two groups join if any one pair is close, so a chain of near neighbours links far ends.
3. It gives more, smaller groups.

## Try next

- [K-means](02-k-means.md)
