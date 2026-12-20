# Gradient descent with one knob, then two

- **Category**: Gradient descent and optimisers
- **Graphs used**: one. x is the weight w, and y is the cost.
- **Prerequisites**: [Derivatives by the nudge test](../00-foundations/07-derivatives-by-the-nudge-test.md), [Partial derivatives and gradients](../00-foundations/09-partial-derivatives-and-gradients.md)
- **Code file**: [01-gradient-descent-with-one-knob-then-two.py](../code/05-gradient-descent-and-optimisers/01-gradient-descent-with-one-knob-then-two.py)

## The idea in plain words

You want the lowest point of a cost, but you do not know where it is. At any place you can find out only one thing: which way is down, and how steep it is.

Gradient descent uses just that. **Look at the slope, take a step downhill, and repeat.** Every neural network in the world is trained with some form of this.

## The example we will use

**One knob:** `cost = (w - 3)^2`. We can see that the best w is 3, with cost 0. The computer does not know it. It starts at w = 0.

**Two knobs:** `cost = (a - 3)^2 + 2*(b + 1)^2`. The best place is a = 3 and b = -1. We start at a = 0 and b = 0.

The learning rate is 0.1.

## The equation, piece by piece

```
w_new = w - rate * slope
```

**Read aloud:** "new w equals w, minus the learning rate times the slope."

- **slope** is the derivative of the cost at the present w. For our cost it is `2*(w - 3)`.
- **The minus sign** turns us downhill, because the slope points to where the cost rises.
- **rate** is how boldly we move.

With many weights the same line is used for each one, with its own slope. All slopes are calculated first, at the same place. Only then do all the weights move.

LaTeX: `\theta \leftarrow \theta - \eta \nabla J(\theta)`

Here theta stands for all the weights together, eta is the learning rate, and the triangle is the gradient.

## The graph, step by step

These are the places that gradient descent visits. x is w and y is the cost.

- (0, 9), the start
- (0.6, 5.76)
- (1.08, 3.69)
- (1.46, 2.36)
- (1.77, 1.51)
- (2.02, 0.97)

They lie on the left side of a valley whose bottom is at (3, 0). The steps become shorter and shorter: 0.6, 0.48, 0.38, 0.31, 0.25. Nobody told them to. The slope itself becomes smaller near the bottom.

## The derivation

### Why a small step always goes down

1. For a tiny move d, the cost changes by about `slope * d`.
2. We choose `d = -rate * slope`.
3. So the change is about `-rate * slope^2`.
4. A square is never negative. So the change is **negative**, unless the slope is 0.

Check the first step: the slope is -6, so we expect a fall of 0.1 times 36 = 3.6. The real fall was 9 - 5.76 = 3.24. It is less, because the valley bends. With a rate of 0.001 we expect 0.036 and get 0.036.

### Why the steps shrink at a steady pace here

1. The distance from the goal is `w - 3`.
2. After a step: `w - 0.1 * 2 * (w - 3) - 3`.
3. Take out the common part: `(w - 3) * (1 - 0.2)`.
4. So **the distance is multiplied by 0.8 at every step**.

It comes closer for ever and never exactly arrives. After 10 steps we are at 2.678, after 20 at 2.965, and after 30 at 2.996.

## Walkthrough with numbers

### One knob

- **Step 1.** w = 0. Slope 2 times (0 - 3) = -6. New w: 0 - 0.1 times -6 = **0.6**.
- **Step 2.** Slope 2 times (0.6 - 3) = -4.8. New w: 0.6 + 0.48 = **1.08**.
- **Step 3.** Slope -3.84. New w: **1.464**.

Now start on the other side, at w = 5. The slope is 4, which is positive, so the steps go down: 5, 4.6, 4.28, 4.024. The same rule works from both sides, because the sign of the slope turns it round.

### Two knobs

The gradient is `(2*(a - 3), 4*(b + 1))`.

- **Start** (0, 0), cost 11. Gradient (-6, 4). a must go up, and b must go down.
- **Step 1:** a = 0.6, b = -0.4. Cost **6.48**. Gradient (-4.8, 2.4).
- **Step 2:** a = 1.08, b = -0.64. Cost **3.946**. Gradient (-3.84, 1.44).
- **Step 3:** a = 1.464, b = -0.784. Cost **2.453**.
- **Step 20:** a = 2.965, b = -1.000.

b arrives sooner, because the valley is steeper in its direction.

### When to stop

Use one or more of these:

- The gradient is very small.
- The cost has hardly changed for several steps.
- A fixed number of steps is reached.
- The cost on **new** data has stopped falling. In deep learning this is the most useful one.

## The code

```python
def descend(slope, w, rate, steps):
    path = [w]
    for _ in range(steps):
        w = w - rate * slope(w)
        path.append(w)
    return path


def descend_many(gradient, weights, rate, steps):
    path = [tuple(weights)]
    for _ in range(steps):
        slopes = gradient(*weights)
        weights = [w - rate * g for w, g in zip(weights, slopes)]
        path.append(tuple(weights))
    return path
```

## What the sighted picture shows

A ball or a dot on the side of a U-shaped curve, with small arrows jumping towards the bottom, each shorter than the one before. With two knobs, a path crosses the rings of a contour map and bends towards the centre.

## When it goes wrong

- **The sign is wrong.** With a plus in place of the minus, the cost grows from the first step.
- **The weights are updated one by one, and the next slope already uses the new value.** Calculate all slopes first.
- **The method stops in a place that is not the best.** It only goes down from where it started. See [The shape of a cost surface](../00-foundations/20-the-shape-of-a-cost-surface.md).
- **The cost jumps or grows.** The learning rate is too large. This has its own walkthrough.

## The most important line

```python
w = w - rate * slope(w)
```

All other optimisers in this category only change what stands after the minus sign.

## Mental model to keep

### As a picture

You are tuning an old radio with a knob, and you want the least noise. Turn it slightly: is it quieter or louder? Go on in the quieter direction. Far from the station you turn boldly. Near it, small turns are enough. You stop when turning either way makes it worse.

### As a rule, without a picture

Slope negative: increase the weight. Slope positive: decrease it. Step = rate times slope. Repeat until the slope is almost 0.

## If you get confused, explore it by touch

Put a marble on the inside wall of a bowl and let go. It rolls to the bottom. Gradient descent is a marble that moves in separate jumps, and that feels the steepness anew before every jump.

## Check yourself

1. w = 5 with cost (w - 3)^2 and rate 0.1. What is the next w?
2. The gradient is 0. What does the method do?
3. Why do the steps become shorter, although the rate is fixed?

### Answers

1. The slope is 4, so w = 5 - 0.4 = 4.6.
2. Nothing. It stays, whether this is a bottom, a top or a saddle.
3. Because the slope becomes smaller near the bottom.

## Try next

- [Gradient descent by amount of data](02-gradient-descent-by-amount-of-data.md)
