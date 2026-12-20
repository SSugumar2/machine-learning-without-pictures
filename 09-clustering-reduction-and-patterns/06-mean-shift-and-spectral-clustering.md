# Mean shift and spectral clustering

- **Category**: Clustering, reduction and patterns
- **Graphs used**: values on one line, and a network of friends given as a list of links.
- **Prerequisites**: [DBSCAN](04-dbscan.md), [Eigenvalues and eigenvectors](../00-foundations/12-eigenvalues-and-eigenvectors.md)
- **Code file**: [06-mean-shift-and-spectral-clustering.py](../code/09-clustering-reduction-and-patterns/06-mean-shift-and-spectral-clustering.py)

## The idea in plain words

Two more ways to find groups.

**Mean shift** finds **peaks of density**. From every point, look at the points within a radius, the **bandwidth**, and move to their average. Repeat. Each point climbs to the nearest crowded peak. Points that reach the same peak form a group. No k is needed.

**Spectral clustering** looks at **connections** rather than positions. Build a network where close or similar points are linked. Then cut the network into parts so that few links are cut. The best cut comes from an eigenvector of a matrix called the **Laplacian**.

## The example we will use

For mean shift, six values on a line: **1, 2, 3, 7, 8 and 10**, with a bandwidth of **2.5**.

For spectral clustering, six friends in two friendship triangles:

- People 1, 2 and 3 are all friends with each other, links of weight 1.
- People 4, 5 and 6 are all friends with each other, weight 1.
- People 3 and 4 know each other slightly: a weak link of weight **0.1**.

## The equation, piece by piece

### Mean shift

```
new position = average of all points within the bandwidth of the current position
```

This uses a **flat** window. A Gaussian window would weight nearer points more.

### Spectral clustering

```
A = the table of link weights
D = the degrees: the total link weight of each person, on the diagonal
L = D - A, the Laplacian
```

Take the eigenvector of L with the second smallest eigenvalue, the **Fiedler vector**. Split people by its sign.

## The derivation

Why the Fiedler vector finds a good cut:

1. Give each person a number f_i. For any such numbers, f times L times f equals the sum, over all links, of the link weight times (f_i - f_j)^2.
2. This is small when linked people get similar numbers.
3. All equal numbers give 0. That is the smallest eigenvector, and it says nothing.
4. The next smallest eigenvector, at right angles to "all equal", is the most even way to give different numbers while keeping linked people similar.
5. It gives one group positive numbers and the other negative, with few or weak links between them.

## Walkthrough with numbers

### Mean shift

Each path lists the positions as the point climbs:

- From **1**: its window, from -1.5 to 3.5, holds 1, 2 and 3. Move to their average, **2**. The window around 2 holds the same three. Stop at **2**.
- From **3**: window holds 1, 2 and 3. Move to **2**. Stop.
- From **7**: the window from 4.5 to 9.5 holds 7 and 8. Move to **7.5**. The window from 5 to 10 now also holds 10. Move to **8.333**. Stop.
- From **10**: window holds 8 and 10. Move to **9**. Then window holds 7, 8 and 10: **8.333**. Stop.

Peaks: **2**, reached by 1, 2 and 3; and **8.333**, reached by 7, 8 and 10. Two groups. scikit-learn's `MeanShift` with a bandwidth of 2.5 finds the same two peaks.

### Spectral clustering

The degrees: **2, 2, 2.1, 2.1, 2 and 2**. People 3 and 4 have the extra 0.1.

The eigenvalues of L: **0, 0.064, 3, 3, 3 and 3.136**.

The second is very small, 0.064: a sign that the network almost falls into two parts.

The Fiedler vector, for people 1 to 6: **0.417, 0.417, 0.39, -0.39, -0.417 and -0.417**.

Split by sign: people **1, 2 and 3** on one side, **4, 5 and 6** on the other. The links cut have a total weight of **0.1**, only the weak link.

As a check, f L f equals the sum over links of weight times (f_i - f_j)^2: both give **0.064**.

scikit-learn's `SpectralClustering` with this table of links gives the same two groups.

With positions rather than a network, the links are usually made with a similarity, such as the RBF kernel of [Kernels](../07-neighbours-probability-and-margins/07-kernels.md), or by linking each point to its nearest neighbours. Spectral clustering can then find rings and curves that k-means would cut across.

## The code

```python
def shift(p):
    near = [x for x in X if abs(x - p) <= BAND]
    return sum(near) / len(near)


def climb(p):
    path = [p]
    while True:
        q = shift(path[-1])
        if abs(q - path[-1]) < 1e-9:
            return path
        path.append(q)
```

With scikit-learn: `MeanShift(bandwidth=2.5)`, `estimate_bandwidth`, and `SpectralClustering(n_clusters=2, affinity="precomputed")` or `affinity="nearest_neighbors"`.

## What the sighted picture shows

For mean shift: a landscape of density, hills where points are crowded, with arrows from each point climbing to its hilltop. For spectral clustering: a network of dots and lines, with two tight clusters of lines joined by one thin line, and a dashed cut through that thin line.

## When it goes wrong

- **Mean shift bandwidth.** Too small, and every point is its own peak. Too large, and everything climbs to one peak.
- **Mean shift is slow** on large data: every step looks at all points.
- **Spectral clustering on large data.** The table of links has n squared entries, and eigenvectors are costly.
- **The similarity graph.** The result depends strongly on how links are made.

## The most important line

```python
near = [x for x in X if abs(x - p) <= BAND]
```

Look around, then step to the middle of what you see.

## Mental model to keep

### As a picture

Mean shift: people on a dark hillside who can only see a few steps around them. Each one keeps walking to the middle of the people they can see. Soon little crowds form at the hilltops. Spectral: a group of friends tied together by strings of different strength. Pull the two ends apart and the network tears at its weakest strings.

### As a rule, without a picture

Mean shift: move to the average within the bandwidth until still; same peak, same group. Spectral: Laplacian L = D - A; split by the signs of the second smallest eigenvector; the cut crosses few, weak links.

## If you get confused, explore it by touch

Tie six buttons together with string as in the example: three in a tight triangle, three in another, and one thin thread between the triangles. Pull the two triangles apart: the thin thread is what gives.

## Check yourself

1. With a bandwidth of 1.5, among the values 2, 3, 4 and 9, where does the point at 3 move?
2. A network has two parts with no link between them at all. What is its second smallest Laplacian eigenvalue?
3. Why is mean shift a density method?

### Answers

1. To 3, the average of 2, 3 and 4.
2. 0.
3. Points climb to where neighbours are most crowded.

## Try next

- [Principal component analysis](07-principal-component-analysis.md)
