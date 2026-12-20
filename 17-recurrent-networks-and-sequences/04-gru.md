# GRU

- **Category**: Recurrent networks and sequences
- **Graphs used**: none. A sequence is given step by step.
- **Prerequisites**: [LSTM](03-lstm.md)
- **Code file**: [04-gru.py](../code/17-recurrent-networks-and-sequences/04-gru.py)

## The idea in plain words

The **gated recurrent unit**, GRU, is a simpler cousin of the LSTM. It has no separate cell; the hidden state itself is the memory. Two gates:

- **Update gate z:** how much of the old memory to keep, and so how much of the new candidate to take.
- **Reset gate r:** how much of the old memory to use when making the candidate.

It has fewer parameters than an LSTM and often works about as well.

## The example we will use

The same inputs as the LSTM, **1 then -0.5**, with one memory number starting at 0.

- Update gate: input weight **0.5**, memory weight **0.4**
- Reset gate: **0.6**, **0.3**
- Candidate: **0.9**, **0.5**, with tanh

## The equation, piece by piece

```
z = sigmoid(Wz x + Uz h)
r = sigmoid(Wr x + Ur h)
n = tanh(Wn x + Un (r * h))
h(t) = (1 - z) * n + z * h(t - 1)
```

Parameters: 3 times (inputs times hidden + hidden squared + hidden). Keras's default version keeps a second bias per gate, which adds 3 times hidden more.

## The derivation

How the update gate plays both LSTM roles: in the LSTM, forget and input are separate. In the GRU, keeping z of the old means taking exactly 1 - z of the new. Forgetting and writing are tied together, which saves one gate.

## Walkthrough with numbers

### Step 1, input 1

- z = sigmoid(0.5) = **0.6225**
- r = sigmoid(0.6) = **0.6457**
- n = tanh(0.9) = **0.7163**
- h = 0.3775 times 0.7163 + 0.6225 times 0 = **0.2704**

### Step 2, input -0.5

- z **0.4646**, r **0.4455**, n **-0.3712**
- h = **-0.0731**

### Keeping memory

With z = 1, the old value 0.7 is kept exactly: **0.7**.

### Size, for 10 inputs and 32 units

- GRU, classic: **4128**
- GRU, Keras's default with an extra bias: **4224**
- LSTM: **5504**

## The code

```python
import math


def gru_step(x, h):
    z = sigmoid(P["z"][0] * x + P["z"][1] * h + P["z"][2])
    rr = sigmoid(P["r"][0] * x + P["r"][1] * h + P["r"][2])
    n = math.tanh(P["n"][0] * x + P["n"][1] * (rr * h) + P["n"][2])
    return z, rr, n, (1 - z) * n + z * h
```

In Keras: `layers.GRU(32)`. In PyTorch: `nn.GRU(10, 32, batch_first=True)`.

## What the sighted picture shows

A box like the LSTM's, but with no separate conveyor belt: one line for the hidden state, with an update gate that blends the old line with a new candidate.

## When it goes wrong

- **Not always as strong as LSTM** on tasks needing very precise long memory.
- **Different libraries' versions** differ slightly in where the reset gate is applied, so their parameter counts and results differ.

## The most important line

```python
return z, rr, n, (1 - z) * n + z * h
```

Blend old and new memory with one dial.

## Mental model to keep

### As a picture

A notebook with one dial on the cover. Turned towards "keep", the old notes stay. Turned towards "replace", the new notes take over. A second dial decides how much of the old notes to look at while drafting the new ones.

### As a rule, without a picture

z keeps old, 1 - z takes new. r controls how much old memory goes into the candidate. 3 gate-sized blocks of parameters, against the LSTM's 4.

## If you get confused, explore it by touch

Mix two cups of water, hot and cold, using one measuring jug: whatever share of hot you pour, the rest of the jug is cold. That single share is the update gate.

## Check yourself

1. z = 0.5, candidate 0.2, old 0.8. New hidden value?
2. Parameters of a classic GRU with 1 input and 1 unit?
3. What does the GRU drop compared with the LSTM?

### Answers

1. 0.1 + 0.4 = 0.5.
2. 3 times (1 + 1 + 1) = 9.
3. The separate cell state and the output gate; forgetting and writing share one gate.

## Try next

- [Bidirectional and stacked RNNs](05-bidirectional-and-stacked-rnns.md)
