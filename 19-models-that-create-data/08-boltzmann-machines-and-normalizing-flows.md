# Boltzmann machines and normalizing flows

- **Category**: Models that create data
- **Graphs used**: none.
- **Prerequisites**: [Probability distributions](../00-foundations/17-probability-distributions.md), [Activations with an S shape](../13-neural-network-basics/03-activations-with-an-s-shape.md)
- **Code file**: [08-boltzmann-machines-and-normalizing-flows.py](../code/19-models-that-create-data/08-boltzmann-machines-and-normalizing-flows.py)

## The idea in plain words

Two older or more mathematical ways to model data.

### Restricted Boltzmann machine

An **RBM** has visible units v, the data, and hidden units h, all 0 or 1. Every pattern of v and h has an **energy**. Low energy means likely: the chance of a pattern is e to the minus energy, divided by the total over all patterns, **Z**. "Restricted" means no links within a layer, only between visible and hidden.

Training lowers the energy of real data. It is done with **contrastive divergence**, which compares the data with a few steps of sampling from the model. Stacked RBMs formed the first **deep belief networks**.

### Normalizing flow

A **flow** turns simple noise z into data x with a chain of steps that can be **undone exactly**. Because each step can be undone, the exact chance of any x can be computed, using how much each step stretches space.

## The example we will use

### The RBM

Two visible units and one hidden unit. Visible biases **0.5, -0.5**, hidden bias **0.2**, weights from v1 and v2 to h: **1 and -1**.

### The flow

z from a standard bell curve, and one step x = 2 z + 1.

## The equation, piece by piece

```
energy(v, h) = - a . v - b . h - v . W . h
chance(v, h) = e^(-energy) / Z,        Z = sum over all patterns of e^(-energy)
chance(h = 1 | v) = sigmoid(b + v . W)

flow:  density of x = density of z at f_inverse(x) / |stretch of f|
log density of x = log density of z - sum over steps of log |stretch|
```

## The derivation

### Why chance(h = 1 | v) is a sigmoid

With v fixed, only two patterns remain: h = 0 and h = 1. Their energies differ by -(b + v . W). So the chance of h = 1 is e^(b + v W) / (1 + e^(b + v W)) = sigmoid(b + v W).

### Why the flow divides by the stretch

Chance in a small interval is kept: density of x times width in x equals density of z times width in z. If x = 2 z + 1, a width in z becomes twice as wide in x, so the density halves.

## Walkthrough with numbers

### Energies of all 8 patterns

Listed as v1, v2, h, then energy:

- 0, 0, 0: **0**
- 0, 0, 1: **-0.2**
- 0, 1, 0: **0.5**
- 0, 1, 1: **1.3**
- 1, 0, 0: **-0.5**
- 1, 0, 1: **-1.7**
- 1, 1, 0: **0**
- 1, 1, 1: **-0.2**

### Z and chances

Z = **12.4445**. Chances in the same order: **0.0804, 0.0981, 0.0487, 0.0219, 0.1325, 0.4399, 0.0804, 0.0981**.

The most likely pattern is **1, 0, 1**, with the lowest energy, -1.7.

### Hidden given visible

For v = 1, 0: sigmoid(0.2 + 1) = **0.7685**. From the table: 0.4399 divided by (0.1325 + 0.4399) = **0.7685** too.

### Why Z is hard

With 100 units, Z adds up 2 to the power 100 patterns, more than 10 to the power 30. That is why RBMs are trained by sampling.

### The flow

- Density of x at 1 and at 3: **0.1995 and 0.121**. Integrated over all x, it adds up to **1**.
- Log likelihood of x = 3: **-2.1121**. Flows are trained by making this large for real data.
- Two steps with stretches 2, 0.5 and 3: total stretch **3**, log **1.0986**, the sum of the three logs.

## The code

```python
def energy(v, h):
    v, h = np.array(v, float), np.array(h, float)
    return float(-(a @ v) - (b @ h) - v @ W @ h)


def px(x):
    return pz((x - B_) / A_) / abs(A_)
```

## What the sighted picture shows

For an RBM, two rows of circles, visible below and hidden above, every circle in one row joined to every circle in the other, none within a row. For a flow, a simple round blob of points being bent, step by step, into the shape of the data.

## When it goes wrong

- **RBM:** Z cannot be computed for real sizes; sampling is slow and training is fiddly.
- **Flows:** every step must be undoable with a stretch that is easy to compute, which limits the layers you can use; they need as many numbers in z as in x.

## The most important line

```python
return pz((x - B_) / A_) / abs(A_)
```

Undo the step, then correct for how much it stretched space.

## Mental model to keep

### As a picture

RBM: a landscape where likely patterns sit in low valleys, and a ball settles in the deepest. Flow: a lump of dough rolled and folded in steps you can unroll exactly, so you always know how thin it got at each place.

### As a rule, without a picture

RBM: chance = e^(-energy) / Z; hidden given visible is a sigmoid. Flow: undoable steps; density of x = density of z divided by stretch; log likelihood adds the log stretches.

## If you get confused, explore it by touch

Stretch a rubber band marked with dots evenly. The dots move apart: the same number of dots now covers twice the length, so they are half as dense.

## Check yourself

1. Two patterns with energies 1 and 2, and no others. What is the chance of the first?
2. Flow x = 4 z. Density of z at 0 is 0.3989. What is the density of x at 0?
3. Why is it called restricted?

### Answers

1. e^-1 / (e^-1 + e^-2) = 0.731.
2. 0.3989 / 4 = 0.0997.
3. There are no links within the visible layer or within the hidden layer.

## Try next

- [Agent, states, actions and rewards](../20-reinforcement-learning/01-agent-states-actions-and-rewards.md)
