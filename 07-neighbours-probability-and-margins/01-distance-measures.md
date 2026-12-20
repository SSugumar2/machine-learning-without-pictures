# Distance measures

- **Category**: Neighbours, probability and margins
- **Graphs used**: people standing in a room, given by coordinates.
- **Prerequisites**: [Vectors](../00-foundations/10-vectors.md), [Covariance and correlation](../00-foundations/15-covariance-and-correlation.md)
- **Code file**: [01-distance-measures.py](../code/07-neighbours-probability-and-margins/01-distance-measures.py)

## The idea in plain words

Many models start with one question: how close are two examples? Nearest neighbours, clustering and kernels all need an answer. But "close" can be measured in many ways, and the choice changes the result.

Think of everyone in this category as people standing in a room. Each person has a position, written as (x, y). The distance measures in this file are different rules for saying how far apart two people are.

## The example we will use

- **Asha** stands at (1, 2).
- **Ben** stands at (4, 6).

Ben is 3 steps further along x and 4 steps further along y.

## The equation, piece by piece

The differences along each column are d1 = 3 and d2 = 4.

```
Euclidean:  square root of (d1^2 + d2^2)
Manhattan:  |d1| + |d2|
Minkowski:  (|d1|^p + |d2|^p)^(1/p)
Chebyshev:  the largest of |d1| and |d2|
```

- **Euclidean** is the straight line, as a bird flies.
- **Manhattan** walks along streets laid out in a grid: first all of x, then all of y. It is named after the grid of streets in Manhattan, and is also called city block or taxicab distance.
- **Minkowski** has a knob p. p = 1 gives Manhattan and p = 2 gives Euclidean. As p grows, it approaches Chebyshev.
- **Chebyshev** only counts the biggest difference, as a king moves on a chessboard: one move can change both x and y by 1.

For things that are not positions:

```
Hamming:  the number of places where two lists differ
cosine similarity:  (a . b) / (length of a * length of b)
Jaccard similarity:  shared items / all items
Mahalanobis:  square root of (d^T * inverse covariance * d)
```

- **Cosine** measures the angle between two arrows from the origin, ignoring their lengths. Cosine distance is 1 minus the similarity.
- **Jaccard** compares sets.
- **Mahalanobis** measures distance in units of the data's own spread, and takes correlation into account.

## The derivation

### Why Minkowski moves from Manhattan to Chebyshev

1. With p = 1, the formula is |d1| + |d2|: Manhattan.
2. With p = 2, the square root of the sum of squares: Euclidean.
3. With large p, the largest difference raised to p dwarfs the others. For 3 and 4 with p = 10, 4^10 is about 18 times 3^10.
4. Taking the p-th root of almost only 4^p gives almost 4.
5. So as p grows, Minkowski approaches the largest difference: Chebyshev.

### Why Mahalanobis divides by the spread

1. In one column, Mahalanobis is |d| divided by the standard deviation: a z-score.
2. With several columns, the inverse covariance matrix does the dividing, and also undoes correlation between columns.
3. So a step in a direction where the data naturally spreads a lot counts little, and a step in a direction where the data hardly varies counts a lot.

## Walkthrough with numbers

### Asha and Ben

- Euclidean: the square root of 9 + 16 = **5**
- Manhattan: 3 + 4 = **7**
- Minkowski with p = 3: **4.498**. With p = 10: **4.022**.
- Chebyshev: **4**

Always: Chebyshev is at most Euclidean, and Euclidean is at most Manhattan.

### Hamming

- Two answer sheets: 1, 0, 1, 1, 0 and 1, 1, 1, 0, 0. They differ in the second and fourth answers: **2**.
- The words "karolin" and "kathrin" differ in **3** letters.

### Cosine

- Asha and Ben, as arrows from the origin: (4 + 12) / (2.236 times 7.211) = **0.992**. Almost the same direction, though Ben is much further away.
- (1, 2) and (2, 4): **1**, the same direction.
- (3, 0) and (0, 4): **0**, a right angle.
- (1, 2) and (-1, -2): **-1**, opposite directions.

Cosine is common for text, where a long document and a short one about the same topic should count as close.

### Jaccard

Asha's hobbies are cricket, music and chess. Ben's are music, chess and football. They share 2, and together there are 4 different hobbies. Jaccard similarity **0.5**, distance **0.5**.

### Mahalanobis

**Columns with different spreads.** Suppose x has a variance of 4 and y a variance of 1, with no correlation. The point (2, 1) has a Euclidean distance of **2.236** from the origin, but a Mahalanobis distance of only **1.414**. The step of 2 along x counts as 1, because x is naturally spread out.

**Correlated columns.** Now suppose both columns have variance 1 and a correlation of 0.8: when x is high, y is usually high too.

- (1, 1): Mahalanobis **1.054**. This is an ordinary point, going along with the correlation.
- (1, -1): Mahalanobis **3.162**. This is an unusual point, going against it.

Both have a Euclidean distance of **1.414**. Only Mahalanobis notices that one of them is strange. This is why it is used to find outliers.

### Why scaling matters

Asha is 25 years old and earns 50000. Ben is 45 and earns 51000. Chitra is 26 and earns 60000.

- **Raw:** Asha to Ben is **1000.2**, Asha to Chitra **10000**. Ben is "nearest", although he is 20 years older. Salary, with its large numbers, decides everything.
- **Age in decades and salary in ten thousands:** Asha to Ben is **2.002**, Asha to Chitra **1.005**. Now Chitra is nearest.

Always scale before using distances. See [Scaling](../01-data-preparation/04-scaling.md).

## The code

```python
import math


def minkowski(a, b, p):
    return sum(abs(x - y) ** p for x, y in zip(a, b)) ** (1 / p)


def chebyshev(a, b):
    return max(abs(x - y) for x, y in zip(a, b))


def hamming(a, b):
    return sum(x != y for x, y in zip(a, b))


def cosine_similarity(a, b):
    dot = sum(x * y for x, y in zip(a, b))
    return dot / (math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b)))


def jaccard(a, b):
    return len(a & b) / len(a | b)


def mahalanobis(a, b, cov):
    (p, q), (s, t) = cov
    det = p * t - q * s
    inv = [[t / det, -q / det], [-s / det, p / det]]
    d = [x - y for x, y in zip(a, b)]
    return math.sqrt(sum(d[i] * inv[i][j] * d[j] for i in range(2) for j in range(2)))
```

SciPy has all of these in `scipy.spatial.distance`. Note that its `cosine` returns the distance, 1 minus the similarity: **0.008** for Asha and Ben.

## What the sighted picture shows

Two dots in a square with three paths between them: a straight diagonal line for Euclidean; an L-shaped path along the grid for Manhattan; and a box around both dots for Chebyshev. Another common picture shows all points at distance 1 from the origin: a circle for Euclidean, a diamond for Manhattan, and a square for Chebyshev.

## When it goes wrong

- **Unscaled columns.** The column with the largest numbers decides the distance.
- **Many columns.** In very high dimensions, all distances become similar. See [K-nearest neighbours](02-k-nearest-neighbours.md).
- **Euclidean on categories.** Codes like 1, 2, 3 for cities are not positions. Use Hamming or Jaccard.
- **Mahalanobis with few rows.** The covariance matrix is then unreliable or cannot be inverted.

## The most important line

```python
return sum(abs(x - y) ** p for x, y in zip(a, b)) ** (1 / p)
```

One formula, and a knob that moves from street walking to the straight line to the largest step.

## Mental model to keep

### As a picture

Asha has to reach Ben across the room. A bird flies straight: Euclidean. A person walking along the aisles between desks: Manhattan. A king on a chessboard who moves diagonally for free: Chebyshev. Cosine ignores how far they walk and only asks whether they face the same way.

### As a rule, without a picture

Euclidean: square root of sum of squared differences. Manhattan: sum of absolute differences. Chebyshev: the largest difference. Hamming: count of places that differ. Cosine: angle. Jaccard: shared over all. Mahalanobis: distance in units of the data's own spread. Scale first.

## If you get confused, explore it by touch

On squared paper or a chessboard, put one coin on a square and another 3 squares right and 4 squares up. Walk your finger along the squares: 7 steps. Stretch a string straight between the coins: 5 squares long. Move like a king: 4 moves.

## Check yourself

1. What are the Euclidean and Manhattan distances from (0, 0) to (3, 4)?
2. What is the Jaccard similarity of {a, b} and {b, c}?
3. Why does Mahalanobis call (1, -1) unusual when the columns have a correlation of 0.8?

### Answers

1. 5 and 7.
2. 1 / 3 = 0.333.
3. It goes against the correlation: x is high while y is low, which this data rarely does.

## Try next

- [K-nearest neighbours](02-k-nearest-neighbours.md)
