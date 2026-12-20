# The Adam family

- **Category**: Gradient descent and optimisers
- **Graphs used**: none.
- **Prerequisites**: [Adam](08-adam.md), [Loss, cost and objective](../03-loss-and-cost-functions/01-loss-cost-and-objective.md)
- **Code file**: [09-the-adam-family.py](../code/05-gradient-descent-and-optimisers/09-the-adam-family.py)

## The idea in plain words

Adam works well, but people found weak points and repaired them one at a time. Each repair has its own name. You do not have to learn them as separate methods. Each one changes **a single line** of Adam.

- **AdamW:** weight decay is done separately. This is the most important one, and large language models are usually trained with it.
- **AMSGrad:** never forgets the largest slope size, so steps cannot suddenly grow.
- **AdaMax:** uses the largest recent slope in place of the average of squares.
- **Nadam:** Adam with Nesterov's look ahead.

## The example we will use

- For AdamW: a weight with the value 1, and a slope of 10 or of -10.
- For AMSGrad and AdaMax: one large slope of 10, and then 40 small ones of 0.1.

The learning rate is 0.1.

## The equation, piece by piece

### AdamW

```
w = w - rate * decay * w
w = w - rate * m_fair / (square root of v_fair + tiny)
```

**Read aloud:** "first shrink w by the rate times the decay times w. Then make the normal Adam step."

**decay** says how strongly every weight is pulled towards 0. It keeps weights small and so prevents overfitting.

### AMSGrad

```
largest = the larger of (largest, v)
w       = w - rate * m / (square root of largest + tiny)
```

### AdaMax

```
u = the larger of (b2 * u, |slope|)
w = w - rate * m_fair / u
```

### Nadam

```
direction = b1 * m + (1 - b1) * slope
```

In place of the present average m, it uses the average as it will look one step later, if the slope stays the same. (The repair factors are left out here.)

## The derivation

### Why did weight decay fail inside Adam?

The old way was to add the pull to the slope. That is the L2 penalty.

1. The slope becomes `slope + decay * w`.
2. For plain gradient descent this is exactly right: w loses `rate * decay * w` in every step.
3. In Adam, the whole sum is divided by the root of v, which is the usual size of **this weight's** slopes.
4. So the pull is divided too. A weight with large slopes feels almost no pull, and a weight with small slopes feels a strong one.
5. But we wanted the same share of shrinking for all weights.
6. The solution: keep the pull out of the division. **Shrink first, then step.** The W stands for this "weight decay, decoupled".

## Walkthrough with numbers

### AdamW against the old way

The weight is 1, the decay is 0.1, and this is the first step.

**Slope 10:**

- Adam without decay: 1 - 0.1 = **0.9**
- decay inside the slope: the slope becomes 10.1. The first step is still exactly 0.1. Result **0.9**. The decay had no effect at all.
- AdamW: first 1 - 0.1 times 0.1 = 0.99. Then minus 0.1: **0.89**.

**Slope -10:**

- without decay: **1.1**
- inside the slope: **1.1**, again no effect
- AdamW: **1.09**

With AdamW the weight is always a little nearer to 0, whatever the slope is. If nothing else happened for 100 steps, only the decay, the weight would shrink to 0.366 of its value.

### AMSGrad after one large slope

We use a shorter memory, b2 = 0.9, so that the effect is visible in few steps, and we leave out the repair of the first steps.

How to read this table: each row is a step, and the columns give the length of the step for the two methods. The second row says: at step 10, Adam moves 0.0228 and AMSGrad 0.0142.

| step | Adam | AMSGrad |
|---|---|---|
| 1 | 0.0316 | 0.0316 |
| 10 | 0.0228 | 0.0142 |
| 20 | 0.0190 | 0.0070 |
| 40 | 0.0275 | 0.0036 |

Adam forgets the large slope, and its steps grow again. Sometimes that is wanted. But if large slopes are rare and important, Adam forgets them too quickly and can walk away from the goal. With AMSGrad the divisor never becomes smaller, so this cannot happen.

### AdaMax on the same slopes

u is 10 after the first slope, then 9.99, and after 40 small slopes still 9.608. It falls only by the factor 0.999 in each step. It needs no square and no root, and it is calm when the slopes contain wild single values.

### Nadam

The old m is 0.6, and the new slope is 6.

- Adam's m: 0.9 times 0.6, plus 0.1 times 6 = **1.14**
- Nadam goes one step further: 0.9 times 1.14, plus 0.1 times 6 = **1.626**

So it reacts sooner to the new slope.

## The code

```python
import math


def adam_step(w, g, decay_in_slope=0.0, decay_apart=0.0, rate=0.1):
    """One first step of Adam, with weight decay in two different places."""
    g = g + decay_in_slope * w
    w = w - rate * decay_apart * w
    return w - rate * g / (abs(g) + 1e-8)      # in step 1 the fair averages are g and g squared


def step_sizes(gradients, keep_largest=False, rate=0.1, b1=0.9, b2=0.9):
    m, v, largest, out = 0.0, 0.0, 0.0, []
    for g in gradients:
        m = b1 * m + (1 - b1) * g
        v = b2 * v + (1 - b2) * g * g
        largest = max(largest, v)
        out.append(rate * m / (math.sqrt(largest if keep_largest else v) + 1e-8))
    return out


def adamax_scale(gradients, b2=0.999):
    u = 0.0
    for g in gradients:
        u = max(b2 * u, abs(g))
    return u


def nadam_direction(m, g, b1=0.9):
    return b1 * m + (1 - b1) * g
```

`adam_step` is only for the first step. There the fair averages are simply the slope and its square, and this keeps the code short. PyTorch has `AdamW`, `Adamax`, `NAdam`, and `Adam(amsgrad=True)`. Keras has `AdamW`, `Adamax` and `Nadam`.

## What the sighted picture shows

Usually a graph with one line for each method: the epochs on the x axis and the cost on new data on the y axis. The lines mostly lie close together. The line of AdamW often ends a little lower than the line of Adam with the old weight decay.

## When it goes wrong

- **`weight_decay` in PyTorch's `Adam`** is the old way, inside the slope. If you want real weight decay, take `AdamW`.
- **Decay on everything.** Biases and the weights of normalisation layers are usually left out of the decay.
- **Changing the optimiser in the hope of a miracle.** The learning rate and the schedule nearly always matter more than the choice inside this family.

## The most important line

```python
w = w - rate * decay_apart * w
```

It stands alone, outside the division. That is the whole idea of AdamW.

## Mental model to keep

### As a picture

Brothers in one workshop, all using the same machine. AdamW sweeps the floor before each job, whatever the job is. AMSGrad remembers the worst accident for ever and never works faster after it. AdaMax remembers only the heaviest load of recent days. Nadam starts turning the wheel a moment before the corner.

### As a rule, without a picture

AdamW: shrink, then step. AMSGrad: divide by the largest average so far. AdaMax: divide by the fading largest slope. Nadam: use the next average. If you are unsure, take AdamW.

## If you get confused, explore it by touch

Let some air out of a balloon, the same share each time, while a friend pushes the balloon around the table. The shrinking does not depend on how hard your friend pushes. That is decoupled decay.

## Check yourself

1. The weight is 2, the rate 0.01 and the decay 0.5. What is the weight after the decay part of AdamW?
2. Why does decay inside the slope hardly affect weights with large slopes in Adam?
3. Which member prevents steps from growing again after a quiet period?

### Answers

1. 2 - 0.01 times 0.5 times 2 = 1.99.
2. Because the pull is divided by the large usual size of these slopes.
3. AMSGrad.

## Try next

- [Coordinate, subgradient, proximal and projected descent](10-coordinate-subgradient-proximal-and-projected-descent.md)
