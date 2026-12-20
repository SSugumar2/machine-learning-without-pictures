# LSTM

- **Category**: Recurrent networks and sequences
- **Graphs used**: none. A sequence is given step by step.
- **Prerequisites**: [Simple RNN](02-simple-rnn.md), [Activations with an S shape](../13-neural-network-basics/03-activations-with-an-s-shape.md)
- **Code file**: [03-lstm.py](../code/17-recurrent-networks-and-sequences/03-lstm.py)

## The idea in plain words

The **long short-term memory** network, LSTM, adds a second memory, the **cell state**, that can carry information across many steps almost unchanged. Three **gates**, each a sigmoid between 0 and 1, decide what fraction to keep:

- **Forget gate:** what fraction of the old cell to keep.
- **Input gate:** what fraction of a new **candidate** to write in.
- **Output gate:** what fraction of the cell to show as the hidden state.

In the notebook picture: each person may erase part of the notebook (forget), write some new notes (input), and read out part of it to the next person (output). Gates say what fraction to keep.

## The example we will use

One input number and one memory number, to trace every value. Each gate has an input weight, a memory weight and a bias:

- Forget: **0.5, 0.4, bias 1**. A positive bias makes it keep by default.
- Input: **0.6, 0.3, 0**
- Output: **0.7, 0.2, 0**
- Candidate: **0.9, 0.5, 0**, with tanh

Inputs: **1, then -0.5**, starting with h = 0 and c = 0.

## The equation, piece by piece

```
f = sigmoid(Wf x + Uf h + bf)        forget
i = sigmoid(Wi x + Ui h + bi)        input
o = sigmoid(Wo x + Uo h + bo)        output
g = tanh(Wg x + Ug h + bg)           candidate
c(t) = f * c(t - 1) + i * g
h(t) = o * tanh(c(t))
```

Parameters: 4 times (inputs times hidden + hidden squared + hidden).

## The derivation

Why the cell keeps memory over long gaps:

1. c(t) = f times c(t - 1) + new writing.
2. The slope of c(t) with respect to c(t - 1) is just **f**.
3. When the forget gate is near 1, the gradient passes back almost undiminished, step after step. Compare the simple RNN, where every step multiplies by a weight and a tanh slope.

## Walkthrough with numbers

### Step 1, input 1

- forget f = sigmoid(0.5 + 1) = **0.8176**
- input i = **0.6457**
- output o = **0.6682**
- candidate g = tanh(0.9) = **0.7163**
- cell c = 0.8176 times 0 + 0.6457 times 0.7163 = **0.4625**
- hidden h = 0.6682 times tanh(0.4625) = **0.2887**

### Step 2, input -0.5

- f **0.7038**, i **0.4469**, o **0.4275**, g **-0.2965**
- c = 0.7038 times 0.4625 + 0.4469 times -0.2965 = **0.193**
- h = **0.0815**

### Keeping memory

With forget 1 and input 0, a cell of 0.8 stays **0.8**.

After 50 steps, a forget gate of 0.99 keeps **0.605** of the cell; one of 0.5 keeps **0.00000000000000089**.

### The gradient along the cell

At step 2, the nudge test of c(2) with respect to c(1) gives **0.7038**: exactly the forget gate.

### Size

10 inputs and 32 units: 4 times 1376 = **5504** parameters.

## The code

```python
import math


def lstm_step(x, h, c):
    s = {k: w * x + u * h + b for k, (w, u, b) in P.items()}
    f, i, o, g = sigmoid(s["f"]), sigmoid(s["i"]), sigmoid(s["o"]), math.tanh(s["g"])
    c_new = f * c + i * g
    h_new = o * math.tanh(c_new)
    return f, i, o, g, c_new, h_new
```

In Keras: `layers.LSTM(32)`. In PyTorch: `nn.LSTM(10, 32, batch_first=True)`. Both start the forget bias at a value that favours keeping, or let you set it.

## What the sighted picture shows

A cell drawn as a box with a straight line running across its top: the cell state, a conveyor belt. Three small sigmoid gates sit along it, marked with multiply signs, controlling what is removed, added and read out.

## When it goes wrong

- **More parameters and slower** than a simple RNN or GRU.
- **Still sequential**, so long sequences are slow to process.
- **Very long ranges**, hundreds of steps, are still hard; attention and transformers do better.

## The most important line

```python
c_new = f * c + i * g
```

Keep a fraction of the old memory, add a fraction of the new.

## Mental model to keep

### As a picture

A notebook passed along a line of people, with a pencil and an eraser. Each person decides how much of the old notes to erase, how much new to write, and how much to read aloud to the next person. Pages nobody erases survive the whole line.

### As a rule, without a picture

Three sigmoid gates and a tanh candidate. c = f c + i g. h = o tanh(c). Gradient along the cell is f. Parameters: 4 times a simple RNN's.

## If you get confused, explore it by touch

Hold a cup of water with a small hole. The forget gate is how much of the hole you cover; the input gate is how much you pour in. With the hole fully covered and no pouring, the water stays forever.

## Check yourself

1. f = 0.5, old cell 2, i = 1, g = 0.3. What is the new cell?
2. f = 0.9, i = 0. Old cell 0. New cell?
3. Why does the LSTM forget less over long gaps than a simple RNN?

### Answers

1. 1 + 0.3 = 1.3.
2. 0.
3. Its cell is passed on through a multiplication by the forget gate only, which can stay near 1.

## Try next

- [GRU](04-gru.md)
