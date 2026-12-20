# Coordinate, subgradient, proximal and projected descent

- **Category**: Gradient descent and optimisers
- **Graphs used**: none. Places are given by coordinates.
- **Prerequisites**: [Gradient descent with one knob, then two](01-gradient-descent-with-one-knob-then-two.md), [Optimising with limits](../00-foundations/21-optimising-with-limits.md)
- **Code file**: [10-coordinate-subgradient-proximal-and-projected-descent.py](../code/05-gradient-descent-and-optimisers/10-coordinate-subgradient-proximal-and-projected-descent.py)

## The idea in plain words

Ordinary gradient descent needs a smooth cost and no forbidden areas. Classical machine learning often has neither. Lasso has a corner at 0, and some weights must stay inside a limit.

Here are four types of descent, each for one such situation:

- **Coordinate descent:** move one weight at a time, and solve it exactly.
- **Subgradient descent:** at a corner there is no slope, so choose one that is acceptable.
- **Proximal descent:** a normal step for the smooth part, and then an exact repair for the part with the corner.
- **Projected descent:** a normal step, and if you land in a forbidden place, go back to the nearest allowed one.

## The example we will use

- **Coordinate:** `x^2 + y^2 + x*y - 5x - 4y`. The lowest point is (2, 1), with the value -7.
- **Subgradient:** `|w - 3|`, with a corner at 3.
- **Proximal:** `0.5*(w - target)^2 + |w|`. This is the lasso question for a single weight.
- **Projected:** `(w - 5)^2`, but w may be at most 3.

## The equation, piece by piece

### Coordinate descent

Hold all the others, set the slope for one weight to 0, and solve:

```
x = (5 - y) / 2
y = (4 - x) / 2
```

There is no learning rate.

### Subgradient descent

```
w = w - rate * s
```

s is the slope where it exists. At the corner, s may be any number between the slope on the left and the slope on the right.

### Proximal descent

```
w = w - rate * slope of the smooth part
w = soft_threshold(w, rate * penalty)
```

The **soft threshold** pulls a value towards 0 by a fixed amount. If that would take it past 0, the result is exactly 0.

- 5 with amount 1 becomes 4
- 1.5 becomes 0.5
- 0.6 becomes **0**
- -0.3 becomes **0**
- -3 becomes -2

### Projected descent

```
w = w - rate * slope
w = the nearest allowed value
```

For "at most 3", the nearest allowed value is the smaller one of w and 3.

## The derivation

### Where does the soft threshold come from?

We want the lowest point of `0.5*(w - a)^2 + p*|w|`.

1. **Suppose w is positive.** Then |w| is w. The slope is `w - a + p`. It is 0 at `w = a - p`. This fits our assumption only if a is larger than p.
2. **Suppose w is negative.** Then |w| is -w. The slope is `w - a - p`. It is 0 at `w = a + p`. This fits only if a is smaller than -p.
3. **Otherwise**, if a lies between -p and p, neither case works. The lowest point is at the corner: **w = 0**.

Together: pull a towards 0 by p, and stop at 0. This is the reason why lasso makes some weights **exactly** 0, and ridge does not.

## Walkthrough with numbers

### Coordinate descent, from (0, 0)

- Solve x with y = 0: (2.5, 0). Value -6.25.
- Solve y with x = 2.5: (2.5, 0.75). Value -6.8125.
- Solve x: (2.125, 0.75). Value -6.9531.
- Solve y: (2.125, 0.9375). Value -6.9883.
- Solve x: (2.0312, 0.9375). Then y: (2.0312, 0.9844).

Only one coordinate changes at a time. The path is a staircase towards (2, 1). In scikit-learn, `Lasso` and `ElasticNet` work this way.

### Subgradient descent on |w - 3|

The slope is -1 on the left and 1 on the right, never anything between.

**With a fixed step of 0.7:** 0.7, 1.4, 2.1, 2.8, 3.5, 2.8, 3.5, 2.8. It jumps over the corner for ever. The slope does not become smaller near the goal, so it cannot tell that it is near.

**With steps of 2/k**, that is 2, 1, 0.667, 0.5 and so on: 2, 3, 2.333, 2.833, and after 10 steps 2.958. Later it stays at 3.000. With subgradients, the steps **must** shrink.

### Proximal descent, penalty 1, rate 0.5

**Target 5**, from w = 0:

- Step 1: the smooth step goes to 2.5. The soft threshold takes away 0.5: **2**.
- Then 3, 3.5, 3.75, 3.875, and on towards **4**.

The answer is 4 and not 5: the penalty costs 1.

**Target 0.6**, from w = 2:

- 0.8, then 0.2, then **0**, and it stays there.

A target smaller than the penalty is not worth it, so the weight is switched off completely.

### Projected descent, at most 3, rate 0.2

- Step 1: from 0 to 2. Allowed.
- Step 2: from 2 to 3.2. Not allowed, so back to **3**.
- Step 3: again pushed beyond 3, and again back to **3**.

It stands at the wall, as near to 5 as the rule permits.

## The code

```python
def coordinate_descent(x, y, rounds):
    """Lowest point of x^2 + y^2 + x*y - 5x - 4y, one knob at a time."""
    path = [(x, y)]
    for _ in range(rounds):
        x = (5 - y) / 2
        path.append((x, y))
        y = (4 - x) / 2
        path.append((x, y))
    return path


def soft_threshold(value, amount):
    if value > amount:
        return value - amount
    if value < -amount:
        return value + amount
    return 0.0


def proximal_descent(target, penalty, w, rate, steps):
    """Lowest point of 0.5*(w - target)^2 + penalty*|w|."""
    path = [w]
    for _ in range(steps):
        w = w - rate * (w - target)
        w = soft_threshold(w, rate * penalty)
        path.append(w)
    return path


def projected_descent(target, limit, w, rate, steps):
    """Lowest point of (w - target)^2, with w at most limit."""
    path = [w]
    for _ in range(steps):
        w = w - rate * 2 * (w - target)
        w = min(w, limit)
        path.append(w)
    return path
```

## What the sighted picture shows

- Coordinate descent: a staircase of level and upright lines on a contour map.
- Subgradient: the letter V, with a dot that jumps from one side to the other.
- Soft threshold: a line that rises, lies flat on the x axis between -1 and 1, and rises again.
- Projected: a path that reaches a wall and slides along it.

## When it goes wrong

- **Coordinate descent in a narrow diagonal ravine.** Moving along only one axis at a time, it needs a very large number of tiny steps.
- **Plain gradient descent on lasso.** The weights tremble around 0, at 0.001 or -0.002, but are never exactly 0. Use the proximal or the coordinate method.
- **Projection after every step, together with Adam.** Adam's memory knows nothing about the wall and keeps pushing. That can slow the training down.

## The most important line

```python
w = soft_threshold(w, rate * penalty)
```

This single line is able to make a weight exactly 0.

## Mental model to keep

### As a picture

- Coordinate: opening a safe with several dials. Turn one until it clicks, then the next, and go round again.
- Subgradient: walking to a lamp post in the dark with steps of fixed length. You always pass it, unless you make your steps shorter.
- Proximal: every weight pays a fixed tax after each step. Whoever owns less than the tax ends with nothing.
- Projected: a dog on a lead.

### As a rule, without a picture

One at a time and exact: coordinate. A corner: subgradient with shrinking steps. Smooth part plus absolute value: step, then soft threshold. A limit: step, then go back inside.

## If you get confused, explore it by touch

Take five small heaps with 5, 3, 2, 1 and 1 coins. Remove 2 coins from each heap, or all of them if there are fewer. You have 3, 1, 0, 0 and 0. The small heaps are gone. That is the soft threshold.

## Check yourself

1. What is the soft threshold of -2.5 with amount 2?
2. What is it for 1.9 with amount 2?
3. Why must the steps shrink in subgradient descent?

### Answers

1. -0.5.
2. 0.
3. The slope stays equally large near the corner, so fixed steps jump over it for ever.

## Try next

- [Second-order methods](11-second-order-methods.md)
