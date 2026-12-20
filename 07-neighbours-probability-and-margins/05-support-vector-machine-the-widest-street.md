# Support vector machine: the widest street

- **Category**: Neighbours, probability and margins
- **Graphs used**: people standing in a room, given by coordinates. The boundary is a rule you test.
- **Prerequisites**: [Vectors](../00-foundations/10-vectors.md), [Optimising with limits](../00-foundations/21-optimising-with-limits.md)
- **Code file**: [05-support-vector-machine-the-widest-street.py](../code/07-neighbours-probability-and-margins/05-support-vector-machine-the-widest-street.py)

## The idea in plain words

Two teams stand in a room. Many straight rules can separate them. A support vector machine, SVM, picks the one that leaves the **widest empty street** between the teams, with the middle line of the street as the boundary.

Why the widest? A rule that passes very close to someone will misjudge a new person standing slightly differently. A wide street leaves room for such small differences.

Only the people standing on the edges of the street decide where it goes. They are the **support vectors**. Everyone else could move away, or leave the room, and the street would not change.

This file covers the **hard margin**: the teams can be separated perfectly. The next file allows mistakes.

## The example we will use

- **Minus team:** Asha (1, 1), Ben (0, 1), Chitra (1, 0), Dev (0, 0)
- **Plus team:** Esha (3, 3), Farid (4, 3), Gopal (3, 4), Hari (4, 4)

The minus team stands near the origin, the plus team near (4, 4). Asha and Esha are the two who stand closest to the other team.

## The equation, piece by piece

```
f(x) = w1 * x1 + w2 * x2 + b
```

- **w** = (w1, w2) is an arrow that points across the street, towards the plus side.
- **b** moves the street.

The rule: **f above 0 means plus, f below 0 means minus.** The middle line is where f = 0. The two edges of the street are where f = 1 and f = -1.

```
minimise   0.5 * |w|^2
so that    y * f(x) >= 1  for every person
```

- **y** is +1 or -1, the team.
- **y times f(x) at least 1** means: every person is on their own side, on or beyond their edge of the street.

## The derivation

### The street width

1. The distance of a point from the line f = 0 is |f(x)| / |w|.
2. The edges are at f = 1 and f = -1, each at distance 1 / |w| from the middle.
3. So the street is **2 / |w|** wide.
4. A wide street needs a short w. Making |w| small is the same as making 0.5 |w|^2 small, which is easier to work with.

### The support vectors

With the method of [Optimising with limits](../00-foundations/21-optimising-with-limits.md), each person gets a multiplier alpha, and the solution has the form:

```
w = sum of alpha_i * y_i * x_i
sum of alpha_i * y_i = 0
```

alpha is 0 for anyone who is not on an edge of the street. So w is built only from the support vectors.

Here, the support vectors are Asha and Esha:

1. Their alphas must be equal, since the alpha times y values must add up to 0.
2. w = alpha times (Esha - Asha) = alpha times (2, 2).
3. Esha must be on the plus edge and Asha on the minus edge: f(Esha) - f(Asha) = 2.
4. That difference is w dot (2, 2) = alpha times 8. So alpha = **0.25** and w = **(0.5, 0.5)**.
5. From f(Esha) = 0.5 times 3 + 0.5 times 3 + b = 1: b = **-2**.

## Walkthrough with numbers

### The rule

**f(x) = 0.5 x1 + 0.5 x2 - 2.** Test every person:

- Asha: **-1**, on the minus edge. Ben: -1.5. Chitra: -1.5. Dev: -2.
- Esha: **1**, on the plus edge. Farid: 1.5. Gopal: 1.5. Hari: 2.

Everyone is on their own side, and nobody is inside the street.

### The street

- The length of w: **0.707**.
- The street width: 2 / 0.707 = **2.828**.
- The distance from Asha to Esha is also **2.828**. The street fills the whole gap between them.
- Distances from the middle line: Asha and Esha **1.414**, the others 2.121 or 2.828.

The middle line is where x1 + x2 = 4. It passes through (2, 2), halfway between Asha and Esha.

### New people

- Neha at (2, 3): f = **0.5**. Plus, but inside the street, so not with full confidence.
- Omar at (2, 2): f = **0**. Exactly on the middle line.
- Priya at (5, 1): f = **1**. Plus, on the edge.

### A worse rule

The rule f = x1 - 2, a vertical line at x1 = 2, also separates the teams. But its street is only **2** wide, not 2.828. The SVM prefers the wider one.

## The code

```python
def f(p, w=W, b=B):
    return w[0] * p[0] + w[1] * p[1] + b
```

With scikit-learn: `SVC(kernel="linear", C=1e6)`. A very large C stands for a hard margin. It gives w = (0.5, 0.5) and b = -2, with Asha and Esha as support vectors and alphas of 0.25. Its `dual_coef_` holds y times alpha: **-0.25** and **0.25**.

## What the sighted picture shows

Two groups of dots. A solid line between them, and two dashed lines parallel to it, one on each side, just touching the nearest dots of each group. The touching dots are circled: these are the support vectors. The band between the dashed lines is empty.

## When it goes wrong

- **The teams overlap.** A hard margin does not exist. See [Support vector machine: soft margin](06-support-vector-machine-soft-margin.md).
- **Unscaled columns.** The width of the street is measured in the units of the columns.
- **One odd person near the other team.** A hard margin must squeeze past them, and the street becomes narrow.
- **Curved borders.** A straight rule cannot follow them. See [Kernels](07-kernels.md).

## The most important line

```python
return w[0] * p[0] + w[1] * p[1] + b
```

The sign gives the team, and the size says how far into its side a person stands.

## Mental model to keep

### As a picture

Two groups of people stand at opposite ends of a hall. A road builder wants to lay the widest possible road between them without moving anyone. He pushes the two kerbs outward until each touches someone. Those few people decide the road. The white line is painted down the middle.

### As a rule, without a picture

f = w dot x + b. Plus if above 0. Edges at f = 1 and -1. Width 2 / |w|. Minimise |w| while everyone has y times f at least 1. Only support vectors have alpha above 0.

## If you get confused, explore it by touch

Lay two rulers parallel on a table between two groups of coins, and slide them apart until each ruler touches a coin. The coins touching the rulers are the support vectors. Move any other coin outward: the rulers do not need to move.

## Check yourself

1. w = (3, 4). How wide is the street?
2. With the rule f = 0.5 x1 + 0.5 x2 - 2, where does (2, 1) stand?
3. Why does removing Ben not change the street?

### Answers

1. 2 / 5 = 0.4.
2. f = -0.5: minus side, inside the street.
3. Ben is not a support vector. His alpha is 0.

## Try next

- [Support vector machine: soft margin](06-support-vector-machine-soft-margin.md)
