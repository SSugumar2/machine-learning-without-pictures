# Eigenvalues and eigenvectors

- **Category**: Foundations
- **Prerequisites**: [Matrices](11-matrices.md)
- **Code file**: [12-eigenvalues-and-eigenvectors.py](../code/00-foundations/12-eigenvalues-and-eigenvectors.py)

## The idea in plain words

A matrix takes in a vector and gives back a new one. Usually the new vector points in another direction. But most matrices have a few special directions that they do **not** turn. Along these, the matrix only stretches or shrinks.

Such a direction is an **eigenvector**. The amount of stretching is its **eigenvalue**. "Eigen" is German and means "own": these are the matrix's own directions.

They matter because they show what a matrix really does, in its simplest form. Principal component analysis, PageRank and the study of cost surfaces are all built on them.

## The example we will use

A has rows (2, 1) and (1, 2). We give it four vectors.

- **(1, 0)** becomes (2, 1). The direction has changed. Not special.
- **(0, 1)** becomes (1, 2). Changed. Not special.
- **(1, 1)** becomes (3, 3). This is 3 times (1, 1). **The same direction, 3 times as long.**
- **(1, -1)** becomes (1, -1). This is 1 times itself. **Nothing has changed.**

So A has two eigenvectors:

- (1, 1), with eigenvalue **3**
- (1, -1), with eigenvalue **1**

Any length along the same direction works too. (5, 5) becomes (15, 15), again 3 times. So an eigenvector is really a direction, and we may choose any length. Often length 1 is chosen.

## The equation

```
A v = lambda * v
```

**Read aloud:** "A times v equals lambda times v."

- **A** is the matrix.
- **v** is the eigenvector. It must not be all zeros.
- **lambda** is the eigenvalue, one ordinary number.

In words: for this v, the whole table of numbers acts like a single number.

What the eigenvalue says:

- Larger than 1: it stretches.
- Between 0 and 1: it shrinks.
- Exactly 1: no change.
- 0: it flattens this direction completely.
- Negative: it turns the direction round to point backwards, and stretches it by the size.

## The derivation

How do we find them, without guessing?

1. Start: `A v = lambda*v`.
2. Bring everything to one side: `A v - lambda*v = 0`.
3. A number times v is the same as that number times the identity matrix times v. So: `(A - lambda*I) v = 0`.
4. This says that the matrix `A - lambda*I` flattens v to zero. A matrix can flatten a vector that is not zero only if its **determinant is 0**.
5. So the condition is `det(A - lambda*I) = 0`.

For our A, the matrix A - lambda I has rows (2 - lambda, 1) and (1, 2 - lambda).

6. The determinant: `(2 - lambda)^2 - 1 = 0`.
7. Move the 1: `(2 - lambda)^2 = 1`.
8. So 2 - lambda is either 1 or -1.
9. That gives **lambda = 1** or **lambda = 3**.

Now find v for lambda = 3. The rows become (-1, 1) and (1, -1). Row 1 says -v1 + v2 = 0, so the two components are equal: **(1, 1)**. For lambda = 1, the rows are (1, 1) and (1, 1). They say v1 + v2 = 0: **(1, -1)**.

## Two quick checks

- The eigenvalues **add up** to the sum of the diagonal: 3 + 1 = 4, and 2 + 2 = 4.
- The eigenvalues **multiply** to the determinant: 3 times 1 = 3, and 2 times 2, minus 1 times 1 = 3.

## Symmetric matrices are the friendly ones

A is symmetric: the number in row 1, column 2 equals the number in row 2, column 1. For every symmetric matrix of real numbers, the eigenvalues are ordinary real numbers, and eigenvectors with different eigenvalues are at **right angles** to each other. Check: (1, 1) dot (1, -1) = 1 - 1 = 0.

The covariance matrix and the Hessian are both symmetric, so this covers most cases in machine learning.

## Why they are useful

### Any vector can be split along them

Take (3, 1). It is 2 times (1, 1), plus 1 times (1, -1): the first component is 2 + 1 = 3, and the second is 2 - 1 = 1.

Now A is easy to apply. The first part is multiplied by 3, and the second by 1.

- 6 times (1, 1), plus 1 times (1, -1) = (7, 5)

The ordinary way gives the same: 2 times 3, plus 1 = 7, and 3 + 2 = 5.

### Repeated multiplication

Start with (1, 0) and multiply by A again and again.

- After 1 time: (2, 1)
- After 2: (5, 4)
- After 3: (14, 13)
- After 4: (41, 40)

The two components become nearly equal. The vector is turning towards (1, 1), the direction with the largest eigenvalue. And the first component grows by a factor of 2, then 2.5, then 2.8, then 2.93. This is moving towards 3, the largest eigenvalue.

This simple method is called **power iteration**. PageRank uses it. It also explains recurrent networks: the same matrix is used at every time step, so an eigenvalue above 1 makes things explode, and below 1 makes them fade.

## When there are none

The matrix with rows (0, -1) and (1, 0) turns everything by a quarter turn. It sends (1, 0) to (0, 1). Every direction is turned, so there is no real eigenvector. The calculation gives complex numbers here.

## What the sighted picture shows

Often you see a circle of arrows, all of length 1, before the matrix acts. Afterwards the circle has become an ellipse, like a flattened hoop. For a symmetric matrix such as ours, the longest direction of the ellipse is the eigenvector with the largest eigenvalue, here (1, 1), and its length from the centre is 3. The shortest direction is (1, -1), with length 1.

## Mental model to keep

### As a picture

Take a piece of cloth that stretches more in one direction than in the other. Pull it. A thread that lies at a slant turns as the cloth stretches. But a thread that lies exactly along the pull stays on its own line and only becomes longer. That thread is an eigenvector, and how much longer it became is the eigenvalue.

### As a rule, without a picture

Multiply the matrix by the vector. If the answer is the same vector times one number, it is an eigenvector, and that number is the eigenvalue.

## Check yourself

1. The matrix has rows (4, 0) and (0, 2). Find two eigenvectors and their eigenvalues.
2. Is (1, 1) an eigenvector of that matrix?
3. A symmetric matrix has eigenvalues 5 and 0. Does it have an inverse?

### Answers

1. (1, 0) becomes (4, 0), so its eigenvalue is 4. (0, 1) becomes (0, 2), so its eigenvalue is 2.
2. No. It becomes (4, 2), which is another direction.
3. No. The determinant is 5 times 0 = 0.

## Try next

- [Covariance and correlation](15-covariance-and-correlation.md)
- [The shape of a cost surface](20-the-shape-of-a-cost-surface.md)
