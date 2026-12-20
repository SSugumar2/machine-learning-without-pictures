# Singular value decomposition

- **Category**: Clustering, reduction and patterns
- **Graphs used**: none. A table, given row by row.
- **Prerequisites**: [Matrices](../00-foundations/11-matrices.md), [Principal component analysis](07-principal-component-analysis.md)
- **Code file**: [08-singular-value-decomposition.py](../code/09-clustering-reduction-and-patterns/08-singular-value-decomposition.py)

## The idea in plain words

Every table of numbers, of any shape, can be written as a product of three simpler tables:

```
R = U * S * V^T
```

This is the **singular value decomposition**, SVD. It splits a table into **patterns**, each with a strength:

- The columns of **V** are patterns across the columns of the table.
- The columns of **U** say how much each row follows each pattern.
- **S** holds the **singular values**: the strength of each pattern, from strongest to weakest.

Keeping only the strongest few patterns gives the best possible smaller copy of the table. This is **truncated SVD**. It is used for compression, recommendation, text analysis, and inside PCA.

## The example we will use

Four viewers rate three films from 1 to 5:

- Viewer 1: 5, 5, 1
- Viewer 2: 4, 5, 1
- Viewer 3: 1, 1, 5
- Viewer 4: 2, 1, 4

Films 1 and 2 seem to be one kind, and film 3 another. Viewers 1 and 2 like the first kind, and viewers 3 and 4 the second.

## The equation, piece by piece

```
R = s_1 * u_1 * v_1^T  +  s_2 * u_2 * v_2^T  +  s_3 * u_3 * v_3^T
```

**Read aloud:** "the table is the sum of three layers. Each layer is a strength, times a column for the viewers, times a row for the films."

- Each layer is a **rank 1** table: every row is a multiple of the same film pattern.
- The columns of U are at right angles to each other, with length 1, and so are the columns of V.

### Truncated SVD

```
R_k = sum of the first k layers
squared error of R_k = sum of the dropped singular values squared
```

## The derivation

How SVD links to PCA:

1. Centre the table: subtract each column's mean. Call it C.
2. The covariance matrix is C^T C / (n - 1).
3. With C = U S V^T, C^T C = V S U^T U S V^T = V S^2 V^T, because U^T U is the identity.
4. So the columns of V are the eigenvectors of the covariance matrix, which are the PCA directions.
5. And the eigenvalues are **s^2 / (n - 1)**.

So PCA is SVD of the centred table. Libraries compute PCA this way, because it is more accurate than forming the covariance matrix.

## Walkthrough with numbers

### The three strengths

The singular values: **10.471, 5.542 and 0.797**.

The first layer is much stronger than the third.

### The patterns across films

Ignoring the sign, which libraries may flip:

- **First pattern:** 0.636, 0.661 and 0.398. All films together: "how much does this viewer rate films in general".
- **Second pattern:** 0.205, 0.353 and 0.913, with film 3 on the opposite side from films 1 and 2 once the signs are taken into account: "first kind against second kind".

### Copies of the table

**Rank 1**, the first layer alone, row by row:

- 4.38, 4.55, 2.74
- 3.97, 4.13, 2.49
- 2.09, 2.17, 1.31
- 2.24, 2.33, 1.40

It only knows "viewers 1 and 2 rate higher". It misses the taste for film 3.

**Rank 2**, two layers:

- 4.76, 5.21, 1.03
- 4.32, 4.72, 0.96
- 1.27, 0.76, 4.97
- 1.65, 1.31, 4.04

Very close to the real ratings.

### The error

- Rank 1 squared error: **31.35**, which equals 5.542^2 + 0.797^2.
- Rank 2 squared error: **0.635**, which equals 0.797^2.

Share kept, in sums of squares: rank 1 keeps **0.778**, rank 2 keeps **0.995**.

### Saving space

For this small table, rank 2 needs 16 numbers, more than the 12 in the table. But for a table of 1000 by 500, rank 20 needs **30020** numbers instead of **500000**.

### The PCA link

For the centred table, s^2 / 3 gives **12.65, 0.212 and 0.055**: exactly the eigenvalues of its covariance matrix.

## The code

```python
import numpy as np

R = np.array([[5, 5, 1], [4, 5, 1], [1, 1, 5], [2, 1, 4]], float)
U, S, Vt = np.linalg.svd(R, full_matrices=False)
R1 = S[0] * np.outer(U[:, 0], Vt[0])
R2 = R1 + S[1] * np.outer(U[:, 1], Vt[1])
```

`np.outer(u, v)` makes the rank 1 table whose cell (i, j) is u_i times v_j.

 With NumPy: `numpy.linalg.svd(R, full_matrices=False)`. With scikit-learn: `TruncatedSVD(n_components=2)`, which also works on large sparse tables.

## What the sighted picture shows

Three blocks side by side: a tall narrow U, a small square S with numbers only on its diagonal, and a wide flat V^T, together equal to the original table. For truncation, the right parts of U, the lower part of S and the lower rows of V^T are greyed out.

## When it goes wrong

- **Signs.** Each pair of u and v can both be flipped. Do not read meaning into the sign alone.
- **Missing values.** Plain SVD needs a full table. Recommenders use methods that fit only the known entries. See the recommendation walkthroughs.
- **Not centring** when PCA was intended. The first pattern then mostly captures the averages.
- **Cost.** Full SVD of a huge table is slow. Use truncated or randomised SVD.

## The most important line

```python
R2 = R1 + S[1] * np.outer(U[:, 1], Vt[1])
```

A table is built up layer by layer, strongest first.

## Mental model to keep

### As a picture

A choir recording split into its separate voices, from loudest to softest. Play back only the two loudest voices and you hear almost the whole song. The softest voice is the error you lose.

### As a rule, without a picture

R = U S V^T. Singular values from strongest to weakest. Keep k layers for the best rank k copy; its squared error is the sum of the dropped singular values squared. PCA = SVD of the centred table, eigenvalues = s^2 / (n - 1).

## If you get confused, explore it by touch

Make a grid of the ratings with stacks of coins. Build a second grid only from "viewers 1 and 2 like films 1 and 2, viewers 3 and 4 like film 3". Compare the two grids stack by stack: the small differences are what the third layer would add.

## Check yourself

1. The singular values are 3 and 1. What share of the sum of squares does the first keep?
2. What is the squared error of the rank 1 copy?
3. How is SVD related to PCA?

### Answers

1. 9 / 10 = 0.9.
2. 1.
3. PCA is the SVD of the centred table; V holds the directions and s^2 / (n - 1) the eigenvalues.

## Try next

- [t-SNE and UMAP](09-t-sne-and-umap.md)
