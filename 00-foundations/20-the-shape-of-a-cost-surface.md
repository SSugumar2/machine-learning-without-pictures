# The shape of a cost surface

- **Category**: Foundations
- **Prerequisites**: [The graph language](03-the-graph-language.md), [Partial derivatives and gradients](09-partial-derivatives-and-gradients.md)
- **Code file**: [20-the-shape-of-a-cost-surface.py](../code/00-foundations/20-the-shape-of-a-cost-surface.py)

## The idea in plain words

Training means looking for the lowest point of the cost. How hard this is depends on the shape of the ground. With one clean valley, every way down leads to the bottom. With many valleys, long flat areas and narrow gorges, the same method can stop in a bad place or hardly move.

This file names the shapes, and for each one tells you **how to recognise it from numbers**, because the computer cannot see them either.

## Convex: one valley

`y = x^2` gives 4, 1, 0, 1, 4 for x = -2 to 2. One bottom, at x = 0.

**The test.** Choose any two points on the graph and join them with a straight line. If the graph never goes **above** that line, it is convex.

- Take x = -1, with height 1, and x = 3, with height 9. Halfway between them, at x = 1, the line has height 5.
- The graph at x = 1 has height 1. It is below the line. This is true for every pair.

On a convex surface, every lowest point that you find is the lowest of all. Linear regression and logistic regression have convex costs. Neural networks do not.

## Local and global minimum

`y = x^4 - 4x^2 + x`

- x = -2: -2
- x = -1.5: -5.44
- x = -1: -4
- x = 0: 0
- x = 1: -2
- x = 1.5: -2.44
- x = 2: 2

Read the heights in order. They fall to about -5.44, rise to 0, fall again to about -2.44, and rise. So there are **two valleys** with a small hill between them.

- The deeper bottom is near x = -1.47, with height -5.44. It is the **global minimum**, the lowest of all.
- The other is near x = 1.35, with height -2.62. It is a **local minimum**: the lowest in its own neighbourhood only.

It is not convex. Between -1.5 and 1.5 the joining line has height -3.94 in the middle, but the graph there is at 0, above the line.

**What gradient descent does.** It only goes down from where it starts.

- Start at x = 2: it ends at **1.35**. It is in the wrong valley, and the gradient there is 0, so it stays.
- Start at x = -2: it ends at **-1.47**, the best place.

The same method and the same function, and only the start was different. This is why networks are often trained several times with different random starts.

## Saddle point

With two inputs there is a new shape. `height = x^2 - y^2`

- At the origin: 0
- At (1, 0) and (-1, 0): **1**. Along x, you go up on both sides.
- At (0, 1) and (0, -1): **-1**. Along y, you go down on both sides.

So the origin is the bottom of a valley in one direction, and at the same time the top of a hill in the other. The gradient there is (0, 0), but it is neither a minimum nor a maximum. It is named after the saddle of a horse: it rises towards the head and the tail, and falls on both sides where the legs hang.

In a network with millions of weights, a point with gradient 0 is much more often a saddle than a true minimum. To be a minimum, the ground must rise in **every** direction. For a saddle, one falling direction is enough. The good news is that there is a way down. The bad news is that near the saddle the ground is almost level, so progress is slow.

## Plateau

A plateau is a large area that is almost level. The gradient is nearly 0, although the lowest point is far away.

The sigmoid causes this. Its slope is:

- at x = 0: 0.25
- at x = 5: 0.00665
- at x = 10: about 0.00005

A neuron with an input of 10 hardly passes on any gradient, so its weights hardly change. We say it is **saturated**. This is one reason why ReLU replaced the sigmoid inside deep networks.

## Ravine

A ravine is a long, narrow valley: very steep across, and nearly level along its length.

`cost = x^2 + 25y^2`

One unit away from the bottom along x costs 1. One unit away along y costs 25. On a contour map the rings are long and thin.

Start at (10, 1) and use gradient descent with a learning rate of 0.035:

- after step 1: (9.30, -0.75)
- after step 2: (8.65, 0.56)
- after step 3: (8.04, -0.42)
- after step 4: (7.48, 0.32)

Look at y: its sign changes at every step. It jumps from one wall of the ravine to the other. Meanwhile x, which has the long way to go, creeps forward.

Now use a larger rate, 0.05, to help x:

- y goes -1.5, 2.25, -3.38. It grows and grows. The steps jump out of the ravine.

So one learning rate cannot suit both directions: what is right for x is too much for y. Momentum, RMSprop and Adam were made for this problem. Scaling the data before training also helps, because it makes the rings rounder.

## How to tell them apart with numbers

Wherever the gradient is 0, look at the second derivatives, the bending.

**With one input:**

- positive: a bottom
- negative: a top

In our example with two valleys, the second derivative is 12x^2 - 8. At x = 1.35 it is positive, a bottom. At x = 0.13, between the valleys, it is negative: the top of the small hill.

**With many inputs:** take the Hessian and find its eigenvalues. Each one is the bending along one of its own directions.

- all positive: a minimum
- all negative: a maximum
- some positive and some negative: a **saddle**
- some very large and some very small: a **ravine**
- all near 0: a **plateau**

For x^2 - y^2 the eigenvalues are 2 and -2, so it is a saddle. For x^2 + 25y^2 they are 2 and 50, so it is a ravine. The largest divided by the smallest is called the **condition number**, here 25. The larger it is, the harder the work for gradient descent.

## The derivation

Why does a positive second derivative mean a bottom?

1. Near a point a, a smooth function can be written as: `f(a + d) = f(a) + slope * d + (1/2) * bending * d^2`, plus parts that are tiny when d is tiny. This is called the Taylor expansion.
2. Where the gradient is 0, the slope part disappears: `f(a + d) = f(a) + (1/2) * bending * d^2`.
3. d^2 is positive, whether you go left or right.
4. So with positive bending, f is **larger on both sides**. The point a is a bottom.
5. With negative bending, f is smaller on both sides. The point a is a top.

The same formula gives the limit for the learning rate. In a valley with bending b, gradient descent multiplies the distance from the bottom by `1 - rate * b` at every step. It comes closer only if the rate is below 2 / b. For the ravine, the steep direction has b = 50, so the rate must stay below **0.04**. That is why 0.035 worked and 0.05 did not.

## What the sighted picture shows

- Convex: a smooth bowl.
- Local minima: an egg tray, with many hollows.
- Saddle: a horse saddle, or a mountain pass between two peaks.
- Plateau: a table top.
- Ravine: half of a long water pipe, lying almost level. The path of gradient descent is drawn as a zigzag from wall to wall.

## Mental model to keep

### As a picture

You are on unknown ground at night, and you want to reach the lowest place. With each foot you feel which way is down. In a bowl, that is enough. Among many hollows, you may settle in a small one. On a table top, you feel nothing. In a narrow gutter, every step sends you against the other wall.

### As a rule, without a picture

- Gradient 0 means: level here. Nothing more.
- Then look at the bending. All up is a minimum, all down is a maximum, mixed is a saddle.
- Very different bending in different directions is a ravine. Use scaling, momentum or Adam.

## Check yourself

1. For y = x^2, join the points at x = 0 and x = 4 with a line. What is its height at x = 2, and is the graph below it?
2. The gradient is 0, and the Hessian has eigenvalues 3, 7 and -1. What is this point?
3. During training, the cost jumps up and down but hardly falls. Which shape could it be?

### Answers

1. The line has height 8, and the graph has height 4. Yes, it is below.
2. A saddle.
3. A ravine, with a learning rate that is too large for its steep direction.

## Try next

- [Optimising with limits](21-optimising-with-limits.md)
