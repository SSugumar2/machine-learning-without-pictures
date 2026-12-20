# Through time

- **Category**: Backpropagation
- **Graphs used**: none. A sequence is given step by step.
- **Prerequisites**: [Backpropagation through one neuron](01-backpropagation-through-one-neuron.md), [Through convolution and pooling](06-through-convolution-and-pooling.md)
- **Code file**: [07-through-time.py](../code/14-backpropagation/07-through-time.py)

## The idea in plain words

A **recurrent network** reads a sequence one step at a time. At each step, it mixes the new input with its own memory from the step before, called the **hidden state**, using the **same weights** every time.

To train it, **unroll** it: write the steps out one after another, like a very deep network where every layer shares the same weights. Then backpropagate through the unrolled steps. This is **backpropagation through time**, BPTT.

Because the weights are shared across steps, their gradients **add up** over the steps, just like a convolution kernel's gradients add up over positions.

For long sequences, BPTT is often **truncated**: the gradient is only sent back a fixed number of steps.

## The example we will use

A tiny network with one hidden number:

- Inputs, three steps: **1, 0.5 and -1**
- Memory weight w = **0.8**, input weight u = **0.5**
- Start memory h0 = **0**
- Target for the last memory: **0.2**

## The equation, piece by piece

```
h(t) = tanh( w * h(t - 1) + u * x(t) )
L    = 0.5 (h(3) - target)^2
```

Backward, starting from dL/dh(3) = h(3) - target, for t = 3, 2, 1:

```
dz(t)   = dL/dh(t) * (1 - h(t)^2)
dL/dw  += dz(t) * h(t - 1)
dL/du  += dz(t) * x(t)
dL/dh(t - 1) = dz(t) * w
```

## The derivation

1. w is used at every step. The loss depends on w through h(3), which depends on w directly, and also through h(2), which itself depends on w, and so on.
2. The chain rule adds a term for each step where w was used.
3. To reach step t from the end, the gradient is multiplied by w times the tanh slope once per step in between. This repeated product is what makes long-range gradients vanish or explode.

## Walkthrough with numbers

### Forward

- h0 = **0**
- h1 = tanh(0.8 times 0 + 0.5 times 1) = **0.4621**
- h2 = tanh(0.8 times 0.4621 + 0.5 times 0.5) = **0.5509**
- h3 = tanh(0.8 times 0.5509 + 0.5 times -1) = **-0.0592**
- Loss: **0.0336**

### Backward, step by step

The contribution of each step to dL/dw and dL/du:

- Step 3: **-0.1423** and **0.2583**
- Step 2: **-0.0665** and **-0.072**
- Step 1: **0** and **-0.0905**. Step 1's memory came from h0 = 0, so w had no effect there.

Totals: dL/dw = **-0.2088**, dL/du = **0.0958**. The nudge test: **-0.2088** and **0.0958**.

### Truncated

- Back 1 step only: **-0.1423** and **0.2583**.
- Back 2 steps: **-0.2088** and **0.1863**.

Truncation saves work and memory, but misses longer links: here, dL/du even has the wrong size.

### How far back can a gradient reach?

If each step multiplies the gradient by about w = 0.8 times a tanh slope of about 0.9, after 20 steps only (0.72)^20 = **0.0014** remains. LSTM and GRU cells were designed to fix this.

## The code

```python
import math


def run(w, u):
    h = [0.0]
    for x in XS:
        h.append(math.tanh(w * h[-1] + u * x))
    return h


def loss(w, u):
    return 0.5 * (run(w, u)[-1] - TARGET) ** 2
```

The backward loop is written out in the code file. In PyTorch, `nn.RNN` handles BPTT automatically; truncation is done by calling `hidden.detach()` between chunks of a long sequence.

## What the sighted picture shows

The recurrent network drawn once, with a loop arrow from the hidden state back to itself. Then the same network unrolled: a row of identical boxes for steps 1, 2 and 3, each passing its memory to the next, with the gradient flowing back along the row from right to left.

## When it goes wrong

- **Vanishing gradients** over long sequences: early inputs barely affect learning.
- **Exploding gradients** when w is large: use [Gradient clipping](../05-gradient-descent-and-optimisers/12-gradient-clipping.md).
- **Memory.** Every step's values must be kept for the backward pass.
- **Truncation too short** misses long-range patterns.

## The most important line

```python
dh = dz * W
```

At each step back, the blame for the memory passes through the same weight again.

## Mental model to keep

### As a picture

A chain of people passing a whispered message, each adding a word from their own card. When the final message is wrong, the correction is whispered back down the chain. Everyone used the same rule for passing on, so the rule collects corrections from every link. The further back, the fainter the correction.

### As a rule, without a picture

Unroll the steps. Backpropagate as in a deep network. Shared weights add their gradient over all steps. Each step back multiplies by w times the local slope. Truncate to a fixed number of steps for long sequences.

## If you get confused, explore it by touch

Lay three cards in a row for the three steps. Move a bead backwards from card 3 to card 1, and at each card, take a little off for w times the slope. Each card also drops a bead into a shared bowl for w.

## Check yourself

1. If each step back multiplies by 0.5, what remains after 3 steps?
2. Why do shared weights add their gradients over time?
3. What does truncation give up?

### Answers

1. 0.125.
2. The same weight affects the loss at every step, and the chain rule adds the paths.
3. Links between the loss and inputs further back than the cut-off.

## Try next

- [Through batch norm, dropout and skip connections](08-through-batch-norm-dropout-and-skip-connections.md)
