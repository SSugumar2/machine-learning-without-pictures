# Principal component analysis

- **Category**: Clustering, reduction and patterns
- **Graphs used**: one. Five points in a plane, given by coordinates.
- **Prerequisites**: [Covariance and correlation](../00-foundations/15-covariance-and-correlation.md), [Eigenvalues and eigenvectors](../00-foundations/12-eigenvalues-and-eigenvectors.md), [Optimising with limits](../00-foundations/21-optimising-with-limits.md)
- **Code file**: [07-principal-component-analysis.py](../code/09-clustering-reduction-and-patterns/07-principal-component-analysis.py)

## The idea in plain words

Data with many columns is hard to see and slow to use. Often the columns move together, so there are really fewer independent directions. **Principal component analysis**, PCA, finds new directions, called **principal components**, ordered by how much the data spreads along them.

- The first component is the direction of the **largest spread**.
- The second is at right angles to the first, with the largest remaining spread.
- And so on.

Keep only the first few, and you have fewer columns with most of the information.

## The example we will use

Five points: (1, 2), (2, 3), (3, 5), (4, 4) and (5, 6). x and y rise together, roughly along a diagonal.

## The equation, piece by piece

```
1. subtract the mean of each column
2. covariance matrix S
3. eigenvalues and eigenvectors of S
4. eigenvectors = directions, eigenvalues = spread along them
5. score of a point on a direction = (point - mean) dot direction
```

```
explained share of component k = eigenvalue k / sum of all eigenvalues
```

## The graph, step by step

The means are x = 3 and y = 4, so the centre of the cloud is (3, 4).

1. Centred, the points are (-2, -2), (-1, -1), (0, 1), (1, 0) and (2, 2).
2. The first direction points from the centre towards the upper right, at **45 degrees**: (0.707, 0.707).
3. Along it, the points sit at **-2.828, -1.414, 0.707, 0.707 and 2.828**.
4. The second direction is at right angles, towards the upper left: (-0.707, 0.707).

Shape in one sentence: a thin cloud lying along the rising diagonal, long in one direction and short across it.

## The derivation

Why the directions are eigenvectors of the covariance matrix:

1. Let w be a direction of length 1. The scores of the centred points on w are their dot products with w.
2. The variance of those scores is w^T S w.
3. We want the largest w^T S w with the limit w^T w = 1.
4. With a Lagrange multiplier lambda, see [Optimising with limits](../00-foundations/21-optimising-with-limits.md): set the slope of w^T S w - lambda (w^T w - 1) to zero. That gives **S w = lambda w**.
5. So w is an eigenvector of S, and the variance along it, w^T S w = lambda w^T w, is the eigenvalue lambda.
6. The largest eigenvalue gives the direction of most spread.

## Walkthrough with numbers

### The covariance matrix

With n - 1 = 4 at the bottom:

- variance of x: **2.5**
- variance of y: **2.5**
- covariance: **2.25**

### Eigenvalues and directions

- Eigenvalues: **4.75** and **0.25**.
- First direction: **(0.707, 0.707)**. Second: **(-0.707, 0.707)**.

The spread along the diagonal is 4.75, almost twice the spread along x alone, 2.5.

### How much each keeps

- First component: 4.75 / 5 = **0.95**, 95 percent of the spread.
- Second: **0.05**.

### One column instead of two

Each point is now described by one number, its score: -2.828, -1.414, 0.707, 0.707 and 2.828. The variance of these scores is **4.75**, the first eigenvalue.

Rebuilt from that one number, the points become: (1, 2), (2, 3), **(3.5, 4.5)**, **(3.5, 4.5)** and (5, 6).

The first, second and fifth points were exactly on the diagonal and are unchanged. The middle two are moved onto the diagonal. The total squared rebuild error, over n - 1, is **0.25**: exactly the dropped eigenvalue.

### The scree plot as a list

For five components with eigenvalues 5, 3, 1, 0.5 and 0.5, the shares are **0.5, 0.3, 0.1, 0.05 and 0.05**. A scree plot shows these as falling bars or a line. The "elbow" is after the second or third. A common rule keeps enough components for 90 or 95 percent.

## The code

```python
import math

XS = [1, 2, 3, 4, 5]
YS = [2, 3, 5, 4, 6]
n = 5
mx, my = sum(XS) / n, sum(YS) / n
cx = [x - mx for x in XS]
cy = [y - my for y in YS]
sxx = sum(a * a for a in cx) / (n - 1)
syy = sum(b * b for b in cy) / (n - 1)
sxy = sum(a * b for a, b in zip(cx, cy)) / (n - 1)
tr, det = sxx + syy, sxx * syy - sxy ** 2
l1 = tr / 2 + math.sqrt(tr * tr / 4 - det)
l2 = tr / 2 - math.sqrt(tr * tr / 4 - det)
v = (sxy, l1 - sxx)
norm = math.hypot(*v)
w = (v[0] / norm, v[1] / norm)
z = [a * w[0] + b * w[1] for a, b in zip(cx, cy)]
```

The two eigenvalues come from the trace and determinant of the 2 by 2 covariance matrix, and the direction from the first row of S w = lambda w. With scikit-learn: `PCA(n_components=2).fit(X)`, then `explained_variance_`, `explained_variance_ratio_`, `components_` and `transform(X)`. It gives **4.75 and 0.25**, and **0.95 and 0.05**.

## What the sighted picture shows

A scatter of points forming a tilted oval, with two arrows from its centre: a long one along the oval and a short one across it. The scree plot is a bar chart of the eigenvalues, from tall to short.

## When it goes wrong

- **Unscaled columns.** A column in rupees dominates one in years. Scale first, unless the units are the same.
- **Curved patterns.** PCA only finds straight directions. A spiral needs other methods, such as [t-SNE and UMAP](09-t-sne-and-umap.md).
- **Small spread is not always noise.** The direction that separates two classes may have little spread.
- **Reading components as causes.** A component is a mix of columns that spreads the data, not necessarily a meaningful thing.

## The most important line

```python
z = [a * w[0] + b * w[1] for a, b in zip(cx, cy)]
```

A score is just how far a point lies along the new direction.

## Mental model to keep

### As a picture

A long loaf of bread lying at an angle on a table. Its first component is the length of the loaf. The second is its width. If you had to describe where each crumb lies with only one number, you would give its position along the loaf.

### As a rule, without a picture

Centre the data. Covariance matrix. Eigenvectors are the directions, eigenvalues the spread. Keep the largest. Explained share = eigenvalue / total. Dropped eigenvalues = rebuild error.

## If you get confused, explore it by touch

Place five coins on a grid at the example positions. Lay a ruler through them along the direction where they stretch furthest. Slide each coin straight onto the ruler at a right angle. Their positions along the ruler are the scores on the first component.

## Check yourself

1. Eigenvalues are 8, 1.5 and 0.5. What share does the first keep?
2. And the first two together?
3. Why must the directions be at right angles?

### Answers

1. 0.8.
2. 0.95.
3. Each new direction must carry spread the earlier ones have not already counted.

## Try next

- [Singular value decomposition](08-singular-value-decomposition.md)
