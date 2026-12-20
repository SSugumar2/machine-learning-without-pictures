# Partial derivatives and gradients

- **Category**: Foundations
- **Prerequisites**: [Derivatives by the nudge test](07-derivatives-by-the-nudge-test.md), [The chain rule](08-the-chain-rule.md)
- **Code file**: [09-partial-derivatives-and-gradients.py](../code/00-foundations/09-partial-derivatives-and-gradients.py)

## The idea in plain words

Most functions in machine learning have many inputs. A small network may have a thousand weights, and all of them affect one cost.

The method stays simple. **Nudge one input and hold all the others still.** The answer is called a partial derivative. Do this for each input in turn and write the answers in a list. That list is the **gradient**.

## The example we will use

`f(x, y) = x^2 + 3xy` at x = 2 and y = 1.

The value is 4 + 6 = **10**.

You can think of x and y as two knobs on a radio, and of f as the loudness.

## Partial derivatives

### Nudge x, hold y

y stays at 1. Move x from 2 to 2.01. The value goes from 10 to 10.0701. The change is 0.0701, and divided by 0.01 that is about 7.

By the rules: treat y as if it were an ordinary fixed number. The derivative of x^2 is 2x. The derivative of 3xy is 3y, because 3y is just a multiplier of x. So the partial derivative for x is `2x + 3y`. At (2, 1): 4 + 3 = **7**.

### Nudge y, hold x

x stays at 2. Move y from 1 to 1.01. The value goes from 10 to 10.06. So the answer is 6.

By the rules: x^2 has no y in it, so it is a constant and gives 0. The derivative of 3xy for y is `3x`. At (2, 1): **6**.

### How it is written

A partial derivative uses a curly d, to remind you that other inputs are being held still. In LaTeX it is `\frac{\partial f}{\partial x}`. It is read "partial f by partial x", or simply "d f by d x".

## The gradient

```
gradient of f = (df/dx, df/dy) = (7, 6)
```

It is a list with one number for each input. Its sign is an upside-down triangle, called nabla: `\nabla f`.

If a model has a million weights, its gradient has a million numbers. Each one says what would happen to the cost if only that weight were nudged.

## The gradient points uphill

The two numbers (7, 6) can also be read as a direction: 7 parts in x for every 6 parts in y. This direction is special. **It is the direction in which f rises fastest.**

Test it. From (2, 1), make a move of total length 0.01 in different directions, and see how much f rises.

- Only x: rises by 0.070
- Only y: rises by 0.060
- Along the gradient, 7 to 6: rises by **0.092**, the most
- Exactly opposite to the gradient: **falls** by 0.092, the most
- At a right angle to the gradient, 6 to -7: no change that we can notice

So if f is a cost and we want it to fall, we move **opposite to the gradient**. This is the whole reason why the update rule of gradient descent has a minus sign.

The **length** of the gradient says how steep the place is. Here it is the square root of 49 + 36, about 9.22. When the length is 0, every partial derivative is 0, and the ground is level in all directions.

## The derivation

Why is the gradient the steepest direction?

1. Make a tiny move: a in x, and b in y.
2. The x part changes f by 7 times a. The y part changes f by 6 times b.
3. For tiny moves the effects add up: `change = 7*a + 6*b`.
4. This is the dot product of the gradient (7, 6) and the move (a, b).
5. A dot product equals length times length times the cosine of the angle between the two. (See [Vectors](10-vectors.md).)
6. The lengths are fixed, so only the angle matters. The cosine is largest, 1, when the angle is 0.
7. So f rises most when the move points the **same way as the gradient**. It falls most when the cosine is -1, which is the opposite way. At a right angle the cosine is 0, and f does not change.

## Many outputs: the Jacobian

If a function has several outputs as well as several inputs, we need a table. One **row for each output**, one **column for each input**. It is called the Jacobian.

Take two outputs at (x, y) = (3, 1):

- a = x + 2y
- b = x times y

The table:

- Row a: how a answers x and y: 1, 2
- Row b: how b answers x and y: y = 1, x = 3

So the Jacobian is (1, 2) in row 1, and (1, 3) in row 2. A layer of a network has many inputs and many outputs, so its derivative is a Jacobian. The gradient is the special case with only one output.

## The change of the change: the Hessian

With one input, the second derivative told us how the slope bends. With two inputs there are two slopes, and each can change in two directions. That gives a 2 by 2 table, called the **Hessian**.

For our f, the slopes are 2x + 3y and 3x.

- Row 1, the x slope: nudged by x it changes by 2, and nudged by y by 3.
- Row 2, the y slope: nudged by x it changes by 3, and nudged by y by 0.

The Hessian is (2, 3) in row 1, and (3, 0) in row 2. The two 3s are not an accident. For ordinary smooth functions, "x, then y" and "y, then x" always give the same number, so the table is symmetric.

The Hessian tells a bowl from a hill and from a saddle. It is also what second-order optimisers use. With a million weights it would have a million times a million numbers, and that is why most deep learning works with the gradient alone.

## What the sighted picture shows

A sighted learner sees a surface like hilly ground, with a small arrow lying on it at each place. The arrow points uphill along the steepest way, and it is longer where the ground is steeper. On a contour map, every arrow crosses the rings at a right angle. This matches our test: along a ring the height does not change, and the gradient is at a right angle to that.

## Mental model to keep

### As a picture

You are at a sound mixer with many sliders and one speaker. Touch one slider only, move it slightly, and listen: louder or softer, and by how much? Put it back, and try the next one. When you have tried them all, you have the gradient. Then move every slider a little, each in the direction that made it softer, and the strong ones more than the weak ones.

### As a rule, without a picture

- Partial derivative: nudge one input, hold the others.
- Gradient: the list of all partial derivatives. It points to the fastest rise. Minus the gradient points to the fastest fall.
- Jacobian: a table, outputs by inputs.
- Hessian: a table of second derivatives, inputs by inputs.

## Check yourself

1. For f(x, y) = x^2 times y, what are the two partial derivatives at (1, 3)?
2. The gradient of a cost is (4, -2). In which direction should each weight move?
3. What does a gradient of (0, 0) mean?

### Answers

1. For x: 2xy = 6. For y: x^2 = 1.
2. Opposite to the gradient: the first weight down, the second up.
3. The ground is level in every direction. It may be the bottom of a valley, the top of a hill, or a saddle.

## Try next

- [Vectors](10-vectors.md)
- [The shape of a cost surface](20-the-shape-of-a-cost-surface.md)
