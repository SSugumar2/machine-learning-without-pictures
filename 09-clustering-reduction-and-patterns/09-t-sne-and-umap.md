# t-SNE and UMAP

- **Category**: Clustering, reduction and patterns
- **Graphs used**: people on a line, and group centres described by distances.
- **Prerequisites**: [Principal component analysis](07-principal-component-analysis.md), [Losses between distributions](../03-loss-and-cost-functions/09-losses-between-distributions.md)
- **Code file**: [09-t-sne-and-umap.py](../code/09-clustering-reduction-and-patterns/09-t-sne-and-umap.py)

## The idea in plain words

PCA squeezes data onto straight directions. Many data sets lie on curved, twisted shapes that straight directions cannot unfold. **t-SNE** and **UMAP** take a different aim: place every point on a flat map so that **each point keeps the same neighbours** it had in the original data.

They keep **neighbours**, not **distances**. Two groups that are close on the map may be far apart in the data, and the size of a group on the map says little. These maps are for looking at groups, not for measuring.

- **t-SNE**, t-distributed stochastic neighbour embedding, turns distances into neighbour chances, then moves points on the map until the map's chances match.
- **UMAP**, uniform manifold approximation and projection, builds a network of fuzzy neighbour links, then lays it out flat. It is faster and often keeps more of the large-scale layout.

## The example we will use

To see the neighbour chances, four people on a line: **Asha at 0**, and others at distances **1, 2 and 10** from her.

To see the maps, three groups of 20 points in 10 columns: groups A and B are **10** apart, and group C is **100** away from A.

## The equation, piece by piece

### Neighbour chances in the data

```
p(j | i) = e^( -d_ij^2 / (2 sigma_i^2) ) / sum over k of e^( -d_ik^2 / (2 sigma_i^2) )
perplexity = 2^(entropy of p(. | i))
```

- **sigma_i** is chosen for each point so that its perplexity equals a setting, often 30. Perplexity is roughly "how many neighbours each point pays attention to".

### Neighbour chances on the map

```
q_ij is proportional to 1 / (1 + distance on the map^2)
```

This is the **Student t** curve with one degree of freedom, which gives the method its "t".

### The cost

```
KL(P || Q) = sum of p * log(p / q)
```

The map is moved by gradient descent to make this small.

### UMAP's links

```
membership = e^( -(d - rho) / sigma )
```

- **rho** is the distance to the nearest neighbour, so the nearest link always has membership 1.

## The derivation

Why the Student t curve on the map:

1. In 10 or 100 columns, a point can have many neighbours at the same moderate distance. On a flat map there is not enough room to keep them all at that distance. This is the **crowding problem**.
2. The t curve has heavier tails than the bell curve: at distance 3, the bell curve gives **0.0111**, the t curve **0.1**.
3. So on the map, a moderate chance is reached at a larger distance. Groups can spread out and separate, instead of piling up in the middle.

Why KL keeps near neighbours but not far ones:

1. A term is p times log(p / q).
2. If p is large and q is small, a true neighbour shown far away, the term is large: 0.6 times log(0.6 / 0.1) = **1.075**.
3. If p is small and q is large, a far point shown near, the term is small: 0.1 times log(0.1 / 0.6) = **-0.179**.
4. So the map works hard to keep neighbours together, and cares little about where distant points go.

## Walkthrough with numbers

### Asha's neighbour chances

With sigma 1, the chances for the people at distances 1, 2 and 10: **0.818, 0.182 and 0**. Perplexity **1.608**: she pays attention to about one and a half people.

With sigma 2: **0.593, 0.407 and 0**. Perplexity **1.966**.

Two equally likely neighbours give a perplexity of exactly **2**, and four give **4**.

### The KL cost

The data's chances are P = 0.6, 0.3 and 0.1.

- A map with Q = 0.5, 0.4 and 0.1: KL **0.023**. Good.
- A map with Q = 0.1, 0.3 and 0.6: KL **0.896**. The nearest neighbour was placed far away.

### UMAP's memberships

Distances 1, 1.5 and 3, with rho = 1 and sigma = 1: memberships **1, 0.607 and 0.135**.

### Three groups on a map

In the data, the centre of A is **10** from B and **100** from C: C is ten times further.

The ratio of the A-to-C gap over the A-to-B gap, on each map:

- Data: **9.8**
- PCA: **9.9**. PCA keeps distances.
- t-SNE: **1.0**. C looks no further away than B.
- UMAP: **1.9**.

But the **neighbours** are kept: the trustworthiness of the five nearest neighbours, from 0 to 1, is **0.94** for PCA, **0.97** for t-SNE and **0.96** for UMAP.

So the groups are correctly separated on all three maps, but only PCA shows that C is far away.

## The code

```python
import math


def p_given(dists, sigma):
    w = [math.exp(-d * d / (2 * sigma * sigma)) for d in dists]
    return [v / sum(w) for v in w]


def perplexity(p):
    h = -sum(v * math.log2(v) for v in p if v > 0)
    return 2 ** h


def kl(p, q):
    return sum(a * math.log(a / b) for a, b in zip(p, q))
```

With scikit-learn: `TSNE(n_components=2, perplexity=30)` and `trustworthiness`. With the package umap-learn: `umap.UMAP(n_neighbors=15, min_dist=0.1)`. Results depend on the random seed.

## What the sighted picture shows

A scatter plot of islands of coloured dots, one island per group, often well separated. It looks like a map of the data, but the empty sea between islands and the size of each island are not to scale.

## When it goes wrong

- **Reading gaps and sizes.** As shown, they can mislead.
- **Perplexity or n_neighbors.** Too small, and noise forms false little groups. Too large, and real groups merge.
- **Different runs, different maps.** Fix the seed, and check that the groups are stable over several runs.
- **New points.** t-SNE has no rule for placing new data; UMAP does, with `transform`.

## The most important line

```python
w = [math.exp(-d * d / (2 * sigma * sigma)) for d in dists]
```

Distances become neighbour chances, and only those are kept.

## Mental model to keep

### As a picture

A seating plan for a wedding. You know who is friends with whom, and you want friends at the same table. Tables of strangers end up in the hall wherever there is room. From the plan you can tell who sits with whom, but not how far apart the families live.

### As a rule, without a picture

Distances become neighbour chances. Arrange a map with similar chances. Heavy t tails stop crowding. KL punishes splitting neighbours, not joining strangers. Read the groups, not the gaps or the sizes.

## If you get confused, explore it by touch

Ask a few people to stand in a line, each next to their two closest friends. Now ask them to form a small circle instead, still standing next to the same friends. Those who were far apart in the line may now be close across the circle: the neighbours were kept, the distances were not.

## Check yourself

1. A point has 8 equally likely neighbours. What is its perplexity?
2. What weight does the t curve give at a map distance of 2?
3. Why can't you compare the gaps between islands on a t-SNE map?

### Answers

1. 8.
2. 1 / 5 = 0.2.
3. t-SNE keeps neighbours, not distances, and places far groups wherever there is room.

## Try next

- [ICA, NMF and factor analysis](10-ica-nmf-and-factor-analysis.md)
