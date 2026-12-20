# Vectors

- **Category**: Foundations
- **Prerequisites**: [The graph picture in your mind](02-the-graph-picture-in-your-mind.md), [Reading equations](04-reading-equations.md)
- **Code file**: [10-vectors.py](../code/00-foundations/10-vectors.py)

## The idea in plain words

A vector is a list of numbers in a fixed order. That is the whole definition.

A ride can be a vector: (4 km, 12 minutes, 90 rupees). A picture can be a vector of 784 brightness values. A word in a language model is a vector of several hundred numbers.

Once things are lists of numbers, we can ask useful questions. How big is this list? How far apart are two of them? **Do two of them point the same way?** This last question is behind recommendation systems, search, and attention in transformers.

## Two ways to think of a vector

Take v = (3, 4).

- **As a list:** the first number is 3, the second is 4.
- **As a movement:** 3 along x and 4 along y. From the origin it ends at the point (3, 4).

The numbers in a vector are called its **components**. How many there are is its **dimension**. Here it is 2. With 784 components nobody can picture the movement, sighted or not. But every calculation below works in the same way, one component at a time.

## Simple calculations

Let v = (3, 4) and w = (1, 2).

- **Add:** component by component. (3 + 1, 4 + 2) = **(4, 6)**. Do one movement, and then the other.
- **Subtract:** (3 - 1, 4 - 2) = **(2, 2)**. This is the movement from w to v.
- **Multiply by a number:** 2 times v = **(6, 8)**. The same direction, twice as long. With -1 the direction turns round.

## The length of a vector

There is more than one way to measure length. They are called **norms**.

### L2 norm: the straight distance

Square each component, add, take the square root.

- 3 squared is 9, and 4 squared is 16. Together 25. The square root is **5**.

This is the ordinary distance from the origin to (3, 4) in a straight line. It is also called the Euclidean length. It is written with two bars on each side of v.

### L1 norm: the distance through the streets

Add the sizes, without signs: 3 + 4 = **7**. It is the distance if you can only move along x and along y, like a car in a city with square blocks. It is also called the Manhattan distance.

### Max norm

The largest component: **4**.

The L1 and L2 norms come back as penalties in lasso and ridge regression.

### Unit vector

Divide every component by the length: (3/5, 4/5) = **(0.6, 0.8)**. Its length is 1. The direction is kept and the size is removed. This is called **normalising**.

## The dot product

Multiply matching components, and add the results.

```
a . b = sum of a_i * b_i
```

**Read aloud:** "a dot b equals the sum of a i times b i."

For a = (1, 2, 3) and b = (4, 5, 6): 4 + 10 + 18 = **32**. Two lists go in and one number comes out.

You use it at every shop. You buy 2 pens, 3 notebooks and 1 bag. The prices are 10, 20 and 50. The bill is 2 times 10, plus 3 times 20, plus 1 times 50 = **130**. That is the dot product of the amounts and the prices.

It is also what one neuron does: inputs dot weights.

## What the dot product tells us

It measures **how much two vectors point the same way**. Compare v = (3, 4) with several others.

- With (6, 8), the same direction: 18 + 32 = **50**. Large and positive.
- With (4, 3), a nearby direction: 12 + 12 = **24**. Positive.
- With (-4, 3), at a right angle: -12 + 12 = **0**.
- With (-3, -4), the opposite direction: -9 - 16 = **-25**. Negative.

So the sign already tells a lot. Positive: they agree. Zero: they have nothing in common. Negative: they disagree.

## Cosine similarity

The dot product also grows when the vectors are longer. To compare only the direction, divide by both lengths.

```
cosine = (a . b) / (length of a * length of b)
```

It is always between -1 and 1.

- (3, 4) and (6, 8): 50 divided by 5 times 10 = **1**. Exactly the same direction.
- (3, 4) and (4, 3): 24 divided by 25 = **0.96**.
- (1, 0) and (1, 1): **0.707**, which is an angle of 45 degrees.
- A right angle: **0**.
- Opposite: **-1**.

### An example with taste

Three people rate songs of three kinds: film songs, rock, classical.

- Asha: (5, 1, 0)
- Bala: (10, 2, 0). He uses a scale twice as large, but his taste is the same.
- Chitra: (0, 1, 5)

The straight distance from Asha to Bala is 5.10, and from Asha to Chitra 7.07. So distance says that Bala is also quite far away. The cosine says: Asha and Bala **1**, Asha and Chitra **0.04**. The cosine sees that Asha and Bala like exactly the same things.

This is why recommendation and search use the cosine so often.

## The derivation

Why does the dot product know about the angle?

1. Take two vectors a and b. The straight line between their ends is the vector a - b.
2. Work out its squared length from the components. For each component, `(a_i - b_i)^2 = a_i^2 + b_i^2 - 2*a_i*b_i`.
3. Add over all components: `|a - b|^2 = |a|^2 + |b|^2 - 2*(a . b)`.
4. Geometry has its own rule for the same triangle, the law of cosines: `|a - b|^2 = |a|^2 + |b|^2 - 2*|a|*|b|*cos(angle)`.
5. Both lines describe the same thing, so the last parts must be equal: **`a . b = |a| * |b| * cos(angle)`**.

Check line 3 with (3, 4) and (4, 3). The difference is (-1, 1), with squared length 2. And 25 + 25 - 2 times 24 = **2**.

## The shadow of one vector on another

The dot product with a **unit** vector gives the length of the shadow in that direction. This is called a projection. The shadow of (3, 4) along the x axis, (1, 0), is 3 times 1, plus 4 times 0 = **3**. Principal component analysis is built on this idea.

## What the sighted picture shows

Vectors are drawn as arrows that start at the origin. (3, 4) is an arrow from (0, 0) to the point (3, 4), in quadrant 1. Two arrows with a small gap between them have a cosine near 1. Adding is drawn by putting the start of the second arrow at the end of the first.

## Mental model to keep

### As a picture

Two people push the same heavy cupboard. If both push the same way, all their strength adds up: a large positive dot product. If one pushes sideways, at a right angle, it does not help at all: 0. If they push against each other, it is negative.

### As a rule, without a picture

- A vector is an ordered list.
- L2 length: square, add, square root. L1 length: add the sizes.
- Dot product: multiply matching components, then add.
- Cosine: the dot product divided by both lengths. 1 is the same direction, 0 is unrelated, -1 is opposite.

## Check yourself

1. What are the L2 and L1 lengths of (6, 8)?
2. What is (1, 2) dot (2, -1), and what does it mean?
3. Two documents have a cosine of 0.95. Are they about similar things?

### Answers

1. L2 is 10. L1 is 14.
2. 2 - 2 = 0. They are at a right angle to each other.
3. Very likely, if their vectors were made from their words.

## Try next

- [Matrices](11-matrices.md)
