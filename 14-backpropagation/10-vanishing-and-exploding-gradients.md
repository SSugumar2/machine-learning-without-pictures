# Vanishing and exploding gradients

- **Category**: Backpropagation
- **Graphs used**: none.
- **Prerequisites**: [Backpropagation in matrix form](03-backpropagation-in-matrix-form.md), [Starting weights](../13-neural-network-basics/06-starting-weights.md)
- **Code file**: [10-vanishing-and-exploding-gradients.py](../code/14-backpropagation/10-vanishing-and-exploding-gradients.py)

## The idea in plain words

On the way back, a gradient is **multiplied** at every layer: by a weight and by an activation's slope. Multiply many numbers below 1, and it **vanishes**: early layers stop learning. Multiply many numbers above 1, and it **explodes**: the weights jump wildly and training breaks.

The cures:

- **ReLU-like activations,** whose slope is 1 for positive values.
- **Good starting weights,** He or Xavier, which keep the spread steady.
- **Skip connections,** which give the gradient a path that is never multiplied down.
- **Normalisation layers,** which keep values in a steady range.
- **Gradient clipping,** which caps the size of the gradient.
- **Gated cells,** LSTM and GRU, for sequences.

## The example we will use

Stacks of 20 layers with 64 neurons each, with a batch of 256 random inputs. We send a gradient of ones back from the top and measure the average size of the gradient that reaches layers 19, 10 and 1.

## The equation, piece by piece

```
gradient at layer 1 = gradient at the top * product over layers of (slope * weight)
```

- The sigmoid's slope is at most **0.25**.
- ReLU's slope is 1 or 0.

## The derivation

1. By the chain rule, each layer multiplies the gradient by its local slope and its weight table.
2. If each factor is about c, after n layers the gradient is about c^n.
3. With c below 1, c^n goes to 0 quickly. With c above 1, it grows quickly.
4. With a skip connection, y = x + f(x), the factor is 1 + f'(x): at least about 1, so the product cannot collapse to 0.

## Walkthrough with numbers

### Simple products

- Sigmoid slope at best, through 5, 10 and 20 layers: **0.00098**, **0.00000095** and **0.0000000000009**.
- Weights of 0.5 through 20 layers: **0.00000095**. Weights of 1.5: **3325.3**.

### Twenty-layer networks

The average size of the gradient reaching layers 19, 10 and 1:

- **Sigmoid with Xavier weights:** 10 to the power **-0.7**, **-6.4** and **-12.9**. By the first layer, the gradient is about a ten-millionth of a millionth. Vanished.
- **ReLU with He weights:** **0.838, 1.316 and 1.328**. Steady.
- **ReLU with skip connections**, each branch scaled by 0.1: **1.023, 1.237 and 1.431**. Steady.

### Clipping

A gradient of (30, 40) has length 50. Clipped to a length of 5: **(3, 4)**. Same direction, safe size. See [Gradient clipping](../05-gradient-descent-and-optimisers/12-gradient-clipping.md).

### Which cure for which problem

- Vanishing in deep feed-forward networks: ReLU, He weights, skip connections, normalisation.
- Vanishing in recurrent networks: LSTM or GRU cells.
- Exploding, especially in recurrent networks: clipping, smaller learning rates, good starting weights.

## The code

```python
import math


def grad_norms(kind, layers=20, n=64):
    Ws = []
    for _ in range(layers):
        std = math.sqrt(2 / n) if kind == "relu he" else math.sqrt(1 / n)
        Ws.append(rng.normal(0, std, size=(n, n)))
    x = rng.normal(size=(256, n))
    acts, pre = [x], []
    for W in Ws:
        z = acts[-1] @ W
        pre.append(z)
        if kind == "sigmoid":
            a = 1 / (1 + np.exp(-z))
        elif kind == "residual":
            a = acts[-1] + 0.1 * np.maximum(z, 0)
        else:
            a = np.maximum(z, 0)
        acts.append(a)
    g = np.ones_like(acts[-1])
    norms = []
    for W, z, a_prev in zip(reversed(Ws), reversed(pre), reversed(acts[:-1])):
        if kind == "sigmoid":
            s = 1 / (1 + np.exp(-z))
            g_in = (g * s * (1 - s)) @ W.T
        elif kind == "residual":
            g_in = g + (0.1 * g * (z > 0)) @ W.T
        else:
            g_in = (g * (z > 0)) @ W.T
        g = g_in
        norms.append(float(np.abs(g).mean()))
    return norms
```

In PyTorch, `torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)`; in Keras, `optimizer = keras.optimizers.Adam(clipnorm=5.0)`. Watching the gradient size of each layer during training is the best way to spot either problem.

## What the sighted picture shows

A bar chart with one bar per layer, showing the gradient size. For a sigmoid network, the bars shrink from right to left until the left ones are invisible. For a ReLU network with He weights, all bars are about the same height.

## When it goes wrong

- **Not noticing.** A network whose early layers never change looks like it is learning, just slowly.
- **Loss becoming "not a number".** Usually an explosion. Clip, or lower the rate.
- **Over-clipping.** Too small a cap slows learning.

## The most important line

```python
g_in = g + (0.1 * g * (z > 0)) @ W.T
```

With a skip connection, the gradient keeps its own copy, g, plus what passes through the layer.

## Mental model to keep

### As a picture

A rumour passed through a long line of people. If each person passes on only a quarter of what they heard, it is gone after a few people. If each exaggerates by half, it becomes absurd. A skip connection is a loudspeaker that lets the original message reach everyone directly.

### As a rule, without a picture

The gradient is multiplied once per layer. Below 1: vanishes. Above 1: explodes. Cures: ReLU, He or Xavier weights, skips, normalisation, clipping, LSTM or GRU.

## If you get confused, explore it by touch

Start with a stack of 64 coins. Halve it at each step: after 6 steps, one coin is left. Double one coin six times instead: 64. That is how fast a gradient vanishes or explodes.

## Check yourself

1. What is the best case for 3 sigmoid layers?
2. What is 0.9 to the power 50?
3. Why do skip connections help?

### Answers

1. 0.25^3 = 0.015625.
2. About 0.0052.
3. They add a path with slope 1, so the gradient is not only multiplied down.

## Try next

- The next category: training deep networks well
