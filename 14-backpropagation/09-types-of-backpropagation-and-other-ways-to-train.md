# Types of backpropagation and other ways to train

- **Category**: Backpropagation
- **Graphs used**: none.
- **Prerequisites**: [Backpropagation through one neuron](01-backpropagation-through-one-neuron.md), [Gradient descent by amount of data](../05-gradient-descent-and-optimisers/02-gradient-descent-by-amount-of-data.md)
- **Code file**: [09-types-of-backpropagation-and-other-ways-to-train.py](../code/14-backpropagation/09-types-of-backpropagation-and-other-ways-to-train.py)

## The idea in plain words

"Backpropagation" covers a family of variations, and some useful relatives:

- **Static and recurrent:** static backpropagation for networks without loops, mapping one input to one output; recurrent backpropagation, through time, for networks with memory. See [Through time](07-through-time.md).
- **Online and batch:** update after every single example, or after the whole data set. Mini-batch sits between.
- **Numerical gradient check:** compare backpropagation's gradients with the nudge test, to catch bugs.
- **Straight-through estimator:** for steps with no useful slope, such as rounding, pretend the slope is 1 on the way back.
- **Feedback alignment:** send errors back through a **fixed random** table instead of the real weights. Surprisingly, it still learns. It is studied because brains probably cannot do exact backpropagation.

## The example we will use

A straight line y = w x + b, trained on three points: **(1, 3), (2, 5) and (3, 7)**, which lie on y = 2x + 1. The learning rate is **0.1**, starting at w = 0 and b = 0.

## The equation, piece by piece

### Gradient check

```
relative difference = |analytic - numeric| / larger of |analytic| and |numeric|
```

Below about 0.0000001: fine. Around 0.01: almost surely a bug.

### Straight-through estimator

```
forward:  y = round(x)
backward: pretend dy/dx = 1
```

### Feedback alignment

```
normal backprop: hidden error = output error times W2 transposed
feedback alignment: hidden error = output error times B, a fixed random table
```

## The derivation

Why feedback alignment can work: the output layer still learns with its true gradient. As it learns, its weights W2 tend to line up with the fixed table B, so that the random feedback becomes a useful direction. The hidden layer then moves roughly downhill, though not exactly.

## Walkthrough with numbers

### Batch: one step using all three points

From w = 0 and b = 0: w = **1.1333**, b = **0.5**.

### Online: one step per point

- After (1, 3): w **0.3**, b **0.3**
- After (2, 5): w **1.12**, b **0.71**
- After (3, 7): w **1.999**, b **1.003**

Three small steps already took w almost to 2. Online updates move more often, but each one follows a single, noisy point.

### Gradient check

At w = 1.5 and b = 0.5, the gradient for w from the formula: **-3.333333**. From the nudge test: **-3.333333**. Relative difference: below 0.0000001.

A bug that makes the formula 1 percent too large gives a relative difference of **0.0099**: easily caught.

### Straight-through estimator

Rounding 0.7 gives **1**. The true slope, by the nudge test, is **0**: rounding is flat almost everywhere. The estimator uses **1** instead, so gradients can still flow. It is used to train networks with rounded, low-precision weights.

### Feedback alignment

A small network with 3 inputs, 8 hidden tanh neurons and 1 output, learning a straight rule from 64 examples. With a fixed random table for the feedback, the mean squared error falls from **5.31** to **0.01** in 2000 steps.

## The code

```python
def grad(w, b, batch):
    gw = sum((w * x + b - y) * x for x, y in batch) / len(batch)
    gb = sum((w * x + b - y) for x, y in batch) / len(batch)
    return gw, gb
```

PyTorch offers `torch.autograd.gradcheck` for the gradient check; the straight-through estimator is often written as `x + (x.round() - x).detach()`.

## What the sighted picture shows

For online and batch: two paths down a bowl-shaped valley, one with many short wobbly steps, one with few long straight steps. For feedback alignment: the network diagram with the backward arrows drawn as separate, randomly weighted wires.

## When it goes wrong

- **Gradient checks with too big or too small a nudge.** About 0.00001 is usual; use double precision.
- **Online updates with a large rate** bounce around.
- **Straight-through** gives a biased gradient; it works in practice but has no guarantee.
- **Feedback alignment** works less well in deep or convolutional networks.

## The most important line

```python
gw = sum((w * x + b - y) * x for x, y in batch) / len(batch)
```

Online, mini-batch and batch differ only in how many examples go into this sum.

## Mental model to keep

### As a picture

Learning to throw darts. Online: adjust after every throw. Batch: throw a whole round, then adjust once. The gradient check is a friend with a measuring tape, confirming your sense of how far off you were. Feedback alignment is a coach who gives slightly wrong advice in a consistent way, and you still improve.

### As a rule, without a picture

Online: update per example. Batch: per data set. Mini-batch: in between. Check gradients with the nudge test; relative difference below 0.0000001. Straight-through: slope 1 for flat steps. Feedback alignment: a random fixed table carries the error back.

## If you get confused, explore it by touch

Walk across a room towards a sound, once stopping and turning after every step, and once after every five steps. Both reach the sound; the first path wobbles more.

## Check yourself

1. Analytic gradient 2.0 and numeric 2.02. What is the relative difference?
2. Is that likely a bug?
3. Why is the straight-through estimator needed for rounding?

### Answers

1. 0.02 / 2.02 = 0.0099.
2. Yes, it is far above 0.0000001.
3. Rounding has slope 0 almost everywhere, so no gradient would flow back through it.

## Try next

- [Vanishing and exploding gradients](10-vanishing-and-exploding-gradients.md)
