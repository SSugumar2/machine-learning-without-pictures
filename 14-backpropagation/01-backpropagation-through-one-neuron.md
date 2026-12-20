# Backpropagation through one neuron

- **Category**: Backpropagation
- **Graphs used**: none. Values go forward wire by wire, and gradients come back.
- **Prerequisites**: [The chain rule](../00-foundations/08-the-chain-rule.md), [One neuron and the perceptron](../13-neural-network-basics/01-one-neuron-and-the-perceptron.md)
- **Code file**: [01-backpropagation-through-one-neuron.py](../code/14-backpropagation/01-backpropagation-through-one-neuron.py)

## The idea in plain words

To train a network, we need to know how the loss changes when each weight changes: the **gradient**. **Backpropagation** computes it efficiently, with the chain rule, starting at the loss and working backwards.

It works like a **recursive call**: values go in on the way down, the forward pass, and gradients return on the way back up, the backward pass. Each step back multiplies by the local slope of that step.

Every gradient in these walkthroughs is checked with the **nudge test** from [Derivatives by the nudge test](../00-foundations/07-derivatives-by-the-nudge-test.md).

## The example we will use

One neuron with a sigmoid:

- Inputs: x1 = **2**, x2 = **3**
- Wires: from x1 **0.5**, from x2 **-0.4**
- Bias **0.1**
- Target **1**
- Loss: half the squared error, 0.5 (a - target)^2

## The equation, piece by piece

Forward:

```
z = w1 x1 + w2 x2 + b
a = sigmoid(z)
L = 0.5 (a - target)^2
```

Backward:

```
dL/da = a - target
da/dz = a (1 - a)
dL/dz = dL/da * da/dz
dL/dw1 = dL/dz * x1,  dL/dw2 = dL/dz * x2,  dL/db = dL/dz
```

## The derivation

1. The loss depends on w1 only through z, and z only through a.
2. The chain rule: dL/dw1 = dL/da times da/dz times dz/dw1.
3. dz/dw1 is x1, because z = w1 x1 + the rest.
4. The shared part, dL/da times da/dz, is called the **signal** at the neuron, dL/dz. Each wire's gradient is the signal times the value that came in on that wire.

## Walkthrough with numbers

### Forward

- z = 0.5 times 2 - 0.4 times 3 + 0.1 = **-0.1**
- a = sigmoid(-0.1) = **0.475**
- L = 0.5 times (0.475 - 1)^2 = **0.1378**

### Backward

- dL/da = 0.475 - 1 = **-0.525**
- da/dz = 0.475 times 0.525 = **0.2494**
- dL/dz = **-0.1309**

### Each wire

- dL/dw1 = -0.1309 times 2 = **-0.2618**
- dL/dw2 = -0.1309 times 3 = **-0.3928**
- dL/db = **-0.1309**

The nudge test gives exactly **-0.2618, -0.3928 and -0.1309**.

All negative: increasing each would lower the loss.

### One step

With a learning rate of 0.5, subtract 0.5 times each gradient:

- w1: **0.6309**
- w2: **-0.2036**
- b: **0.1655**

The loss falls from **0.1378** to **0.047**.

## The code

```python
import math


def sigmoid(z):
    return 1 / (1 + math.exp(-z))


def loss_of(w1, w2, b):
    a = sigmoid(w1 * X[0] + w2 * X[1] + b)
    return 0.5 * (a - TARGET) ** 2
```

The backward steps are written out line by line in the code file, each followed by its nudge test.

## What the sighted picture shows

A small diagram: two input circles with arrows into one neuron circle, labelled with the weights, then an arrow to the loss. The forward values are written above the arrows, and the gradients below them in another colour, flowing right to left.

## When it goes wrong

- **Forgetting a local slope.** Every step back multiplies by one.
- **Signs.** dL/da = a - target, not target - a, for this loss.
- **Saturation.** If a is near 0 or 1, a (1 - a) is tiny and learning slows.

## The most important line

```python
grads = [dL_dz * X[0], dL_dz * X[1], dL_dz]
```

Each wire's gradient: the signal at the neuron times what came in on that wire.

## Mental model to keep

### As a picture

A message relayed back down a staircase. At the top, the loss says how wrong the answer was. At each step down, the message is multiplied by how sensitive that step is. When it reaches a wire, multiplying by what flowed through the wire tells how much to blame it.

### As a rule, without a picture

Forward: compute and keep every value. Backward: start with dL/da, multiply by each local slope, and at each wire multiply by its input. Check with the nudge test.

## If you get confused, explore it by touch

Line up three cards: weight, sum, output. Write the forward value on the front of each. Turn them over from the last to the first and write each gradient on the back, multiplying as you go.

## Check yourself

1. dL/da = -0.5, da/dz = 0.25 and the input on a wire is 4. What is the gradient of that wire?
2. Why is the bias gradient equal to dL/dz?
3. What does a negative gradient tell you?

### Answers

1. -0.5 times 0.25 times 4 = -0.5.
2. The bias is like a wire whose input is always 1.
3. Increasing that weight would lower the loss.

## Try next

- [Backpropagation through a two-layer network](02-backpropagation-through-a-two-layer-network.md)
