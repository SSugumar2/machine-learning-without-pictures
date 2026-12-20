# Gradient clipping

- **Category**: Gradient descent and optimisers
- **Graphs used**: none.
- **Prerequisites**: [Vectors](../00-foundations/10-vectors.md), [The chain rule](../00-foundations/08-the-chain-rule.md)
- **Code file**: [12-gradient-clipping.py](../code/05-gradient-descent-and-optimisers/12-gradient-clipping.py)

## The idea in plain words

Sometimes a single gradient is enormous. One step with it throws all the weights far away, and hours of training are lost. Recurrent networks and transformers know this problem well.

Clipping is a safety rule: **if the gradient is larger than a limit, cut it down before taking the step.**

There are two types:

- **By value:** each number is cut on its own.
- **By norm:** the whole gradient is made shorter, and its direction is kept.

## The example we will use

A gradient for three weights: **(30, 4, -40)**. The limit is 5.

## The equation, piece by piece

### By value

```
g_i = limit   if g_i is above the limit
g_i = -limit  if g_i is below minus the limit
g_i stays as it is otherwise
```

### By norm

```
length = square root of the sum of g_i^2
if length > limit: g = g * limit / length
```

**Read aloud:** "if the length of the gradient is more than the limit, multiply the gradient by the limit divided by the length."

- **length** is the L2 norm of the gradient, over **all** weights of the model together.
- **limit / length** is a number below 1. Every part of the gradient is multiplied by the same number.

LaTeX: `g \leftarrow g \cdot \min\left(1, \frac{c}{\|g\|}\right)`

## The derivation

Why does the new gradient have exactly the right length?

1. Multiply every part by the same positive number k. Each square is then multiplied by k^2.
2. The sum of the squares is multiplied by k^2 too.
3. The root of it, the length, is multiplied by **k**.
4. We want the new length to be the limit: `k * length = limit`.
5. So **`k = limit / length`**.

Since all parts are multiplied by the same number, the ratios between them stay the same. And the ratios are the direction.

### Where do such large gradients come from?

A recurrent network uses the same weight at every time step, so the chain rule multiplies the same factor again and again. With a factor of 1.5 over 20 steps, the result is **3325**. With 0.5 it is 0.000001. Clipping helps against the first. It cannot help against the second, because a gradient that has disappeared cannot be cut back into life.

## Walkthrough with numbers

### The length

30 squared is 900, 4 squared is 16, and 40 squared is 1600. The sum is 2516, and the root is **50.16**. That is ten times the limit.

### By value

- 30 becomes **5**
- 4 stays **4**
- -40 becomes **-5**

Result: (5, 4, -5). Before, the third weight had a slope ten times as strong as the second. Now they are almost equal. **The direction has changed.**

### By norm

The factor is 5 divided by 50.16 = 0.0997.

- 30 becomes **2.990**
- 4 becomes **0.399**
- -40 becomes **-3.987**

The length is now exactly 5. The third part divided by the first is still -1.333, as before. **The direction is the same.**

A small gradient such as (0.3, 0.4) has length 0.5. It is below the limit and is not changed.

### All layers together

Layer 1 has the gradient (3, 4), with length 5. Layer 2 has (12), with length 12. The limit is 6.5.

- **Together:** the length of (3, 4, 12) is 13. The factor is 0.5. Result: (1.5, 2) and (6).
- **Each layer alone:** layer 1 stays (3, 4), because 5 is below 6.5. Layer 2 becomes (6.5).

Only the first way keeps the direction of the whole step. This is called clipping by **global** norm, and it is the usual choice.

### What it prevents

A weight is at 1, and the rate is 0.1. On a cliff the slope is suddenly 500.

- Without clipping: 1 - 50 = **-49**. The weight has been thrown out of its region.
- With a limit of 1: 1 - 0.1 = **0.9**. A normal step.

## The code

```python
import math


def clip_by_value(gradient, limit):
    return [max(-limit, min(limit, g)) for g in gradient]


def clip_by_norm(gradient, limit):
    length = math.sqrt(sum(g * g for g in gradient))
    if length <= limit:
        return list(gradient)
    return [g * limit / length for g in gradient]
```

In PyTorch, between `loss.backward()` and `optimizer.step()`, call `torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)`. In Keras, give the optimiser `global_clipnorm=1.0`. Its option `clipnorm` cuts each weight tensor alone.

## What the sighted picture shows

A cost surface with a steep wall like a cliff. Without clipping, a long arrow leads from the edge of the cliff far out of the page. With clipping, the arrow has the same direction, but it is short, and the path goes on near the cliff.

## When it goes wrong

- **The limit is too small.** Then nearly every step is cut, and the training becomes slow. Record the length of the gradient for a while, and choose a limit somewhat above its usual values. For many transformers, 1.0 is used.
- **The clipping is in the wrong place.** It must come after the gradients are calculated and before the step.
- **Mixed precision in PyTorch.** The gradients are scaled up there. Unscale them first, or the limit means nothing.
- **It covers up a real mistake.** If the gradients explode all the time, look at the learning rate, the starting weights and the data.

## The most important line

```python
return [g * limit / length for g in gradient]
```

One common factor for all. Shorter, but the same direction.

## Mental model to keep

### As a picture

A speed limiter in a bus. The driver can steer wherever he wants, but the bus will not go faster than 60. Clipping by norm limits the speed and leaves the steering alone. Clipping by value would also pull at the steering wheel.

### As a rule, without a picture

Measure the length over all weights. If it is above the limit, multiply everything by limit / length. It helps against exploding gradients, not against vanishing ones.

## If you get confused, explore it by touch

Cut a strip of paper that is too long for an envelope. You can fold it evenly so that all its parts become shorter in the same way: that is by norm. Or you can cut off only what sticks out: that is by value, and the proportions are lost.

## Check yourself

1. The gradient is (6, 8) and the limit is 5. What is the result by norm?
2. And by value?
3. Does clipping help if the gradients are nearly 0?

### Answers

1. The length is 10 and the factor 0.5. The result is (3, 4).
2. (5, 5).
3. No.

## Try next

- [Simple linear regression](../06-regression-models/01-simple-linear-regression.md)
