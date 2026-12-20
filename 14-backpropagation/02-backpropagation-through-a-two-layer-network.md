# Backpropagation through a two-layer network

- **Category**: Backpropagation
- **Graphs used**: none. Layers are rooms, and every wire has a name.
- **Prerequisites**: [Backpropagation through one neuron](01-backpropagation-through-one-neuron.md), [Multi-layer network: the forward pass](../13-neural-network-basics/02-multi-layer-network-the-forward-pass.md)
- **Code file**: [02-backpropagation-through-a-two-layer-network.py](../code/14-backpropagation/02-backpropagation-through-a-two-layer-network.py)

## The idea in plain words

In a network with a hidden room, an output neuron's signal is found as before. A hidden neuron is different: it sends its value to **every** output neuron, so its signal collects the blame from all of them, each weighted by the wire it used.

That is the whole of backpropagation: the signal at a neuron is the sum of the signals of the neurons it feeds, times the wires between them, times its own local slope.

## The example we will use

A 2-2-2 network with sigmoids everywhere:

- Inputs: x1 = **0.05**, x2 = **0.1**
- Wires into the hidden room: x1-h1 **0.15**, x2-h1 **0.2**, x1-h2 **0.25**, x2-h2 **0.3**. Hidden bias **0.35**.
- Wires into the output room: h1-o1 **0.4**, h2-o1 **0.45**, h1-o2 **0.5**, h2-o2 **0.55**. Output bias **0.6**.
- Targets: o1 should be **0.01** and o2 **0.99**.
- Loss: half the squared error, summed over both outputs.

## The equation, piece by piece

```
signal at an output:  d_o = (o - target) * o (1 - o)
signal at a hidden neuron:  d_h = (sum over outputs of d_o * wire h-o) * h (1 - h)
gradient of a wire from A to B = value at A * signal at B
```

## The derivation

1. The loss depends on h1 through both o1 and o2.
2. By the chain rule, dL/dh1 = dL/dz_o1 times dz_o1/dh1, plus dL/dz_o2 times dz_o2/dh1.
3. dz_o1/dh1 is the wire h1-o1, and dz_o2/dh1 is the wire h1-o2.
4. So dL/dh1 = d_o1 times w(h1-o1) + d_o2 times w(h1-o2). Multiplied by h1's own slope, h1 (1 - h1), this gives d_h1.

Paths that branch out on the way forward **add up** on the way back.

## Walkthrough with numbers

### Forward

- h1 = **0.59327**, h2 = **0.596884**
- o1 = **0.751365**, o2 = **0.772928**
- Loss = **0.298371**

### Signals at the outputs

- d_o1 = (0.751365 - 0.01) times 0.751365 times 0.248635 = **0.138499**
- d_o2 = **-0.038098**: o2 is too low, so it should rise.

### Signals at the hidden neurons

- d_h1 = (0.138499 times 0.4 + (-0.038098) times 0.5) times 0.59327 times 0.40673 = **0.008771**
- d_h2 = **0.009954**

### Every wire's gradient

- x1-h1: **0.000439**
- x2-h1: **0.000877**
- x1-h2: **0.000498**
- x2-h2: **0.000995**
- h1-o1: 0.59327 times 0.138499 = **0.082167**
- h2-o1: **0.082668**
- h1-o2: **-0.022603**
- h2-o2: **-0.02274**

The nudge test gives the same eight numbers.

The input wires have much smaller gradients: the inputs are small, 0.05 and 0.1, and the blame has passed through an extra sigmoid slope.

### One step of 0.5

New wires, in the same order: **0.149781, 0.199561, 0.249751, 0.299502, 0.358916, 0.408666, 0.511301 and 0.56137**.

The loss falls from **0.298371** to **0.291028**.

### Many steps

After 10000 steps, the loss is **0.000035**: o1 = **0.0159** and o2 = **0.9841**, close to the targets.

## The code

```python
def forward(w):
    h1 = sigmoid(w["x1-h1"] * X1 + w["x2-h1"] * X2 + BH)
    h2 = sigmoid(w["x1-h2"] * X1 + w["x2-h2"] * X2 + BH)
    o1 = sigmoid(w["h1-o1"] * h1 + w["h2-o1"] * h2 + BO)
    o2 = sigmoid(w["h1-o2"] * h1 + w["h2-o2"] * h2 + BO)
    loss = 0.5 * (o1 - T1) ** 2 + 0.5 * (o2 - T2) ** 2
    return h1, h2, o1, o2, loss


def loss_with(name, v):
    w = dict(W0)
    w[name] = v
    return forward(w)[4]
```

The signals and gradients are written out step by step in the code file.

## What the sighted picture shows

The network diagram with each wire labelled twice: its weight, and below it its gradient, the arrows of the backward pass running right to left. The output wires carry the large gradients; the input wires the small ones.

## When it goes wrong

- **Using new weights too soon.** Compute every gradient with the old weights, then update all together.
- **Forgetting the sum** for hidden neurons with several outputs.
- **Small gradients deep down**, as seen here. In deeper networks they can vanish.

## The most important line

```python
d_h1 = (d_o1 * W0["h1-o1"] + d_o2 * W0["h1-o2"]) * h1 * (1 - h1)
```

A hidden neuron's blame is the blame of everyone it spoke to, weighted by how loudly it spoke to them.

## Mental model to keep

### As a picture

A company. The final result is wrong, so the managers in the last room are told how wrong their parts were. Each manager passes blame back to the workers who reported to them, in proportion to how much they relied on each one. A worker who reported to two managers adds up the blame from both.

### As a rule, without a picture

Output signal = (o - target) o (1 - o). Hidden signal = (sum of next signals times their wires) h (1 - h). Wire gradient = value at its start times signal at its end. Update all wires after all gradients are found.

## If you get confused, explore it by touch

Draw the network with strings between buttons. Put a bead on each output button for its signal. Slide beads back along each string to the hidden buttons, adding a bead for every string they arrive by.

## Check yourself

1. A hidden neuron feeds two outputs with signals 0.2 and 0.1, through wires 0.5 and 0.3. Before its own slope, what is its total?
2. Why do branches add on the way back?
3. Why compute all gradients before changing any weight?

### Answers

1. 0.1 + 0.03 = 0.13.
2. The loss depends on the neuron through each branch, and the chain rule adds the paths.
3. Every gradient was computed for the old weights; mixing old and new gives wrong steps.

## Try next

- [Backpropagation in matrix form](03-backpropagation-in-matrix-form.md)
