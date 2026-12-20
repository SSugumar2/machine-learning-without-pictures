# Functions and their shapes

- **Category**: Foundations
- **Prerequisites**: [The graph picture in your mind](02-the-graph-picture-in-your-mind.md), [Reading equations](04-reading-equations.md)
- **Code file**: [05-functions-and-their-shapes.py](../code/00-foundations/05-functions-and-their-shapes.py)

## The idea in plain words

A function is a machine. You put in a number, it follows a fixed rule, and one number comes out. The same input always gives the same output.

Every model in this repository is a function. Some are simple, like the fare of an auto. A deep network is also a function, only with millions of learned numbers inside.

This file gives you a way to know the shape of a function **without seeing its graph**: write the outputs in a row, and look at the changes between neighbours.

## The method: look at the changes

1. Take inputs that are equally spaced, such as 0, 1, 2, 3.
2. Calculate the outputs.
3. Write the change from each output to the next.

- Positive change: the graph is rising there.
- Negative change: it is falling.
- Changes that stay the same: a straight line.
- Changes that grow: the graph is getting steeper, or bending upward.

## Straight line

`y = 2x + 1`

- Outputs for x = 0 to 4: 1, 3, 5, 7, 9
- Changes: 2, 2, 2, 2

The changes are equal, so it is straight. The change is the slope.

## Square, or quadratic

`y = x^2`

- Outputs for x = -3 to 3: 9, 4, 1, 0, 1, 4, 9
- Changes: -5, -3, -1, 1, 3, 5

The changes are negative, then positive, so the graph falls and then rises. It is a valley, and its bottom is where the changes go from negative to positive, at x = 0.

Now look at the changes of the changes: 2, 2, 2, 2, 2. They are all equal. That is the mark of a quadratic. A straight line has equal changes. A quadratic has equal changes **of changes**.

If the x^2 term has a minus sign, the valley turns over and becomes a hill.

## Higher powers: polynomials

A polynomial is a sum of powers of x, each with its own multiplier.

`y = x^3`

- Outputs for x = -2 to 2: -8, -1, 0, 1, 8

It rises all the way, but it is almost level around the origin. It goes from quadrant 3 to quadrant 1.

`y = x^3 - 3x`

- Outputs for x = -2 to 2: -2, 2, 0, -2, 2

It rises to a top at (-1, 2), falls to a bottom at (1, -2), and rises again. So it has one hill and one valley. The higher the largest power, the more bends a polynomial can have. A model with too many bends follows every small accident in the data, which is called overfitting.

## Exponential: repeated multiplication

`y = 2^x`

- Outputs for x = 0 to 4: 1, 2, 4, 8, 16

The changes are 1, 2, 4, 8, so they keep growing. Look at the **ratios** instead: each output is 2 times the one before. Equal ratios are the mark of an exponential.

With a base below 1, it shrinks: `0.5^x` gives 1, 0.5, 0.25, 0.125. It comes closer and closer to 0 but never reaches it.

## Logarithm: the opposite of exponential

`y = log2(x)` asks: 2 to which power gives x?

- log2 of 1 is 0
- log2 of 2 is 1
- log2 of 4 is 2
- log2 of 8 is 3

x has to **double** to raise y by 1. So the graph rises quickly near 0 and then more and more slowly. It lies only to the right of the y axis, because there is no logarithm of 0 or of a negative number. Close to x = 0, it drops down without end.

## S shape

The sigmoid takes any number and gives a number between 0 and 1.

- Outputs for x = -4, -2, 0, 2, 4: 0.02, 0.12, 0.5, 0.88, 0.98

The changes are 0.10, 0.38, 0.38, 0.10. Small, large, large, small. So it is almost level at both ends and steepest in the middle.

## Pieces joined together

Some functions follow one rule in one range and another rule in the next. Here is an auto that charges 30 for anything up to 2 km, and 15 more for each km after that.

- 0 km: 30
- 1 km: 30
- 2 km: 30
- 3 km: 45
- 4 km: 60
- 5 km: 75

The graph is level up to (2, 30), and then it is a straight rising line. The point where the rule changes is called a **kink** or a corner. ReLU, the most common activation in deep learning, is built this way.

The absolute value, |x|, also has a kink. It gives 2, 1, 0, 1, 2 for x = -2 to 2: a valley with straight sides and a sharp bottom, like the letter V.

## Moving and stretching a shape

You can change where a shape sits without changing what it is.

- **Add outside: moves it up.** x^2 + 5 gives 9, 6, 5, 6, 9 for x = -2 to 2. The same valley, 5 higher.
- **Subtract inside: moves it right.** (x - 3)^2 gives 4, 1, 0, 1, 4 for x = 1 to 5. The bottom is now at x = 3. Many people expect "minus 3" to move it left. Ask instead: which x makes the inside 0? It is 3, so the bottom is at 3.
- **Multiply outside: stretches it upward.** 2 times x^2 gives 8, 2, 0, 2, 8. The same bottom, with steeper sides.

## A function inside a function

The output of one machine can be the input of the next. Let the first be "double and add 1", and the second be "square".

- Input 3, double and add 1: 7. Then square: **49**.
- The other order: square 3 first, 9. Then double and add 1: **19**.

The order matters. A deep network is exactly this: the output of layer 1 goes into layer 2, and so on.

## The opposite of a function

The inverse runs the machine backwards. "Double and add 1" turned 3 into 7. To go back, undo the last thing first: take away 1, which is 6, and halve it, which is 3.

The exponential and the logarithm are inverses of each other. So are the sigmoid and the log-odds, which you will meet in logistic regression.

## The derivation

Why are the changes of the changes always 2 for x^2?

1. The output at x is `x^2`. The output at the next place is `(x + 1)^2`.
2. Multiply out: `(x + 1)^2 = x^2 + 2x + 1`.
3. The change is the second minus the first: `2x + 1`.
4. This change is itself a straight line with slope 2. So each time x grows by 1, the change grows by **2**.

Check at x = 2: the change is 2 times 2, plus 1 = 5. And indeed, from 4 to 9 is 5.

## Mental model to keep

### As a picture

A function is a kitchen mixer with one setting. The same things go in, and the same thing comes out. Its graph is a road, and the list of changes tells you how the road feels: level, climbing evenly, climbing harder, or going down.

### As a rule, without a picture

Write the outputs for equally spaced inputs.

- Equal changes: straight line.
- Equal changes of changes: quadratic.
- Equal ratios: exponential.
- Doubling the input adds a fixed amount: logarithm.
- Small, large, small changes: S shape.

## Check yourself

1. The outputs are 5, 8, 11, 14. Which shape is it?
2. The outputs are 3, 6, 12, 24. Which shape is it?
3. Where is the bottom of (x + 2)^2?

### Answers

1. A straight line. Every change is 3.
2. An exponential. The changes 3, 6, 12 are not equal, but every output is 2 times the one before.
3. At x = -2, because that makes the inside 0.

## Try next

- [Powers, the number e, and logarithms](06-powers-e-and-logarithms.md)
- [Derivatives by the nudge test](07-derivatives-by-the-nudge-test.md)
