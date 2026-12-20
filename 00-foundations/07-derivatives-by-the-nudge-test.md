# Derivatives by the nudge test

- **Category**: Foundations
- **Prerequisites**: [Functions and their shapes](05-functions-and-their-shapes.md), [Powers, the number e, and logarithms](06-powers-e-and-logarithms.md)
- **Code file**: [07-derivatives-by-the-nudge-test.py](../code/00-foundations/07-derivatives-by-the-nudge-test.py)

## The idea in plain words

A derivative answers one question: **if I change the input a tiny bit, how much does the output change, compared with my change?**

That is all. Textbooks usually begin with a drawing of a line touching a curve. You do not need it. You need two outputs, one subtraction and one division. We call this the **nudge test**.

All of deep learning runs on this question. The input is a weight, the output is the cost, and the derivative tells us which way to change the weight.

## The nudge test

Take `f(x) = x^2` at x = 3. The output is 9.

### With a nudge of 1

- New input 4, new output 16.
- The output changed by 7.
- 7 divided by 1 = **7**.

### With a nudge of 0.1

- New input 3.1, new output 9.61.
- The output changed by 0.61.
- 0.61 divided by 0.1 = **6.1**.

### With a nudge of 0.01

- The result is **6.01**.

### With a nudge of 0.001

- The result is **6.001**.

As the nudge shrinks, the results go 7, 6.1, 6.01, 6.001. They settle at **6**. That is the derivative of x^2 at x = 3.

Read it as: "near x = 3, the output changes 6 times as fast as the input."

### Why must the nudge be tiny?

The graph of x^2 bends. With a nudge of 1 we moved to a place where the graph is already steeper, and that spoiled the answer. With a tiny nudge we stay so close to 3 that the bending does not matter.

### A better nudge: both sides

Nudge down and up, and take the difference. From 2.99 to 3.01, the output goes from 8.9401 to 9.0601. The change is 0.12, and 0.12 divided by 0.02 is exactly **6**. All our code files use this version to check derivatives.

## How it is written

All of these mean the same thing:

- `f'(x)`, read "f prime of x"
- `df/dx`, read "d f by d x". The small d means "a tiny change in". So this is a tiny change in f, divided by the tiny change in x that caused it.
- "the slope of f at x"
- "the derivative of f with respect to x"

LaTeX: `\frac{df}{dx} = \lim_{d \to 0} \frac{f(x + d) - f(x)}{d}`

**Read aloud:** "d f by d x equals the limit, as d goes to 0, of f of x plus d, minus f of x, all divided by d." The word **limit** means the number that the results settle at.

## What the sign and the size tell you

Derivatives of x^2 at different places:

- x = -2: **-4**
- x = -1: **-2**
- x = 0: **0**
- x = 1: **2**
- x = 2: **4**
- x = 3: **6**

- **Negative**: the output falls as x grows. The graph is going down here.
- **Positive**: the output rises as x grows.
- **Zero**: the graph is level here. For this valley, it is the bottom.
- **Size**: how steep it is. -4 is steeper than -2.

Look at the list again. The derivatives are always 2 times x. So the derivative is itself a function: **the derivative of x^2 is 2x**. We found it at six places, and the derivation below shows that it holds everywhere.

## The rules

Nobody nudges by hand each time. These rules give the answer directly. Each one was also checked with the nudge test at the place given.

1. **A constant.** The derivative of 5 is 0. It never changes.
2. **Power rule.** The derivative of x^n is n times x^(n - 1). Bring the exponent to the front, and make it one smaller. For x^3 this is 3x^2. At x = 2: 12.
3. **A multiplier stays.** The derivative of 5x^3 is 5 times 3x^2. At x = 2: 60.
4. **Sum rule.** Take the parts one by one and add. For x^3 + x^2 it is 3x^2 + 2x. At x = 2: 12 + 4 = 16.
5. **Product rule.** For u times v: (derivative of u) times v, plus u times (derivative of v). For x^2 times (x + 1) at x = 2: 4 times 3, plus 4 times 1 = 16.
6. **Quotient rule.** For u divided by v: ((derivative of u) times v, minus u times (derivative of v)), all divided by v^2. For x / (x + 1) at x = 1: (1 times 2, minus 1 times 1), divided by 4 = 0.25.
7. **Exponential.** The derivative of e^x is e^x. At x = 1: 2.72, the same as its height.
8. **Natural log.** The derivative of ln(x) is 1 / x. At x = 2: 0.5. At x = 4: 0.25. The log rises more and more slowly.
9. **One over x.** The derivative of 1 / x is -1 / x^2. At x = 2: -0.25.

For a function inside another function you need one more rule, the chain rule. It has its own file.

## The derivation

### Why the derivative of x^2 is 2x

1. Nudge x by d: the new output is `(x + d)^2`.
2. Multiply out: `x^2 + 2*x*d + d^2`.
3. Take away the old output, x^2. The change is `2*x*d + d^2`.
4. Divide by the nudge, d: `2*x + d`.
5. Let d shrink to 0. What remains is **2x**.

Now the numbers from the beginning make sense. At x = 3, line 4 says 6 + d. With d = 1 it was 7. With d = 0.1 it was 6.1.

### Why the product rule has two parts

Think of a rectangle 2 long and 5 wide. Its area is 10. Both sides grow by 0.1.

1. The new area is 2.1 times 5.1 = 10.71. It grew by **0.71**.
2. The extra length adds a strip of 0.1 times 5 = 0.5.
3. The extra width adds a strip of 2 times 0.1 = 0.2.
4. A tiny corner is left: 0.1 times 0.1 = 0.01.
5. 0.5 + 0.2 + 0.01 = 0.71.

When the nudge shrinks, the corner becomes so small that it does not count. The two strips remain. They are the two parts of the product rule: one side changes while the other stays, plus the reverse.

## The second derivative

The derivative is a function, so we can take its derivative again. The second derivative says **how the slope itself is changing**.

For x^2, the slope is 2x, and the slope of 2x is 2 everywhere. So the second derivative is 2.

- **Positive**: the slope is growing. The graph bends upward, like a bowl.
- **Negative**: the slope is shrinking. The graph bends downward, like a hill.
- **Zero**: no bending, as on a straight line.

This is how we tell the bottom of a valley from the top of a hill. At both, the first derivative is 0. At the bottom the second derivative is positive, and at the top it is negative.

If the output is distance and the input is time, the first derivative is speed and the second is how quickly the speed changes.

## Where the derivative does not exist

At a kink, the two sides disagree. Take ReLU, which is 0 for negative x, and x itself for positive x.

- Just left of 0, the slope is 0.
- Just right of 0, the slope is 1.
- Exactly at 0 there is no single answer.

In practice, deep learning libraries simply choose one, usually 0. An input of exactly 0 is rare, so it does no harm.

## What the sighted picture shows

The usual drawing is a curve with a straight line that touches it at one point and has the same slant there. It is called the **tangent line**. Its slope is the derivative. For x^2 at x = 3, the line goes through (2, 3), (3, 9) and (4, 15). It rises by 6 for each 1 of x, and it meets the curve only at (3, 9).

## Mental model to keep

### As a picture

You are in a car and turn the steering wheel a very small amount. The derivative is how strongly the car answers. In one car a small turn changes the direction a lot. In another it hardly matters. And if the derivative is negative, the car goes the opposite way to your hand.

### As a rule, without a picture

Derivative = change in output divided by change in input, for a change that is almost 0. Positive means they move together. Negative means they move in opposite directions. Zero means the output does not answer at all, for now.

## Check yourself

1. What is the derivative of 4x^2 + 3x, and what is it at x = 1?
2. What is the derivative of x^4 at x = 1?
3. A cost has derivative -8 at the present weight. Should the weight go up or down?

### Answers

1. 8x + 3. At x = 1 it is 11.
2. 4x^3, which is 4.
3. Up. The cost falls as the weight grows.

## Try next

- [The chain rule](08-the-chain-rule.md)
- [Simple linear regression](../06-regression-models/01-simple-linear-regression.md), where the nudge test trains a model
