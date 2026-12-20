# Multi-layer network: the forward pass

- **Category**: Neural network basics
- **Graphs used**: none. Layers are rooms of people, joined by named wires.
- **Prerequisites**: [One neuron and the perceptron](01-one-neuron-and-the-perceptron.md), [Matrices](../00-foundations/11-matrices.md)
- **Code file**: [02-multi-layer-network-the-forward-pass.py](../code/13-neural-network-basics/02-multi-layer-network-the-forward-pass.py)

## The idea in plain words

One neuron draws one straight line. Put several neurons in a **hidden layer**, feed their outputs into another neuron, and the network can combine several lines into any shape.

Think of it as rooms of people:

- The **input room** holds the inputs, x1 and x2.
- The **hidden room** holds neurons h1 and h2. Each one listens to everyone in the input room.
- The **output room** holds o1, who listens to everyone in the hidden room.

Every listening path is a **wire** with a weight, such as "wire from x1 to h1". The **forward pass** sends values from room to room until the output.

## The example we will use

Two networks:

1. A step network that solves XOR.
2. A small sigmoid network with these wires: x1 to h1 **0.15**, x2 to h1 **0.2**, x1 to h2 **0.25**, x2 to h2 **0.3**, h1 to o1 **0.4**, h2 to o1 **0.45**. Hidden bias **0.35**, output bias **0.6**. Inputs x1 = **0.05**, x2 = **0.1**.

## The equation, piece by piece

For each neuron in a room:

```
sum = sum over wires coming in of (weight * value at the other end) + bias
value = activation(sum)
```

In matrix form, for a whole batch of examples at once:

```
H = activation(X W1 + b1)
O = activation(H W2 + b2)
```

- **X** has one row per example and one column per input.
- **W1** has one row per input and one column per hidden neuron.

### Counting parameters

A layer from n_in people to n_out people has n_in times n_out wires and n_out biases.

## The derivation

How two layers solve XOR:

1. XOR is "at least one" **and** "not both".
2. h1 can compute "at least one": OR, with wires 1 and 1 and bias -0.5.
3. h2 can compute "not both": NAND, with wires -1 and -1 and bias 1.5.
4. o1 can compute "both h1 and h2": AND, with wires 1 and 1 and bias -1.5.
5. Each is one straight line; together they cut out the two XOR corners.

## Walkthrough with numbers

### XOR

For inputs (0, 0), (0, 1), (1, 0) and (1, 1), the values of h1, h2 and the output:

- (0, 0): h1 **0**, h2 **1**, output **0**
- (0, 1): h1 **1**, h2 **1**, output **1**
- (1, 0): h1 **1**, h2 **1**, output **1**
- (1, 1): h1 **1**, h2 **0**, output **0**

### The same, in matrix form

X holds all four inputs as 4 rows. Shapes: X is **4 by 2**, W1 **2 by 2**, H **4 by 2**, W2 **1 by 2**, used turned around, and the output **4 by 1**. One multiplication computes all four examples at once.

### The sigmoid network

- Sum into h1: 0.15 times 0.05 + 0.2 times 0.1 + 0.35 = **0.3775**. After the sigmoid: **0.5933**.
- Sum into h2: **0.3925**. After the sigmoid: **0.5969**.
- Sum into o1: 0.4 times 0.5933 + 0.45 times 0.5969 + 0.6 = **1.1059**. Output: **0.7514**.

This network is used again in [Backpropagation through a two-layer network](../14-backpropagation/02-backpropagation-through-a-two-layer-network.md).

### Parameter counts

- 2-2-1: 2 times 2 + 2, plus 2 times 1 + 1 = **9**
- 784-128-10, for 28 by 28 images and 10 digits: **101770**
- 784-256-128-10: **235146**

## The code

```python
import math


def step(z):
    return 1 if z > 0 else 0


def xor_net(x1, x2):
    h1 = step(1 * x1 + 1 * x2 - 0.5)      # OR
    h2 = step(-1 * x1 - 1 * x2 + 1.5)     # NAND
    o = step(1 * h1 + 1 * h2 - 1.5)       # AND
    return h1, h2, o


def sigmoid(z):
    return 1 / (1 + math.exp(-z))


def params(sizes):
    return sum(a * b + b for a, b in zip(sizes, sizes[1:]))
```

In Keras: `keras.Sequential([layers.Dense(2, activation="sigmoid"), layers.Dense(1, activation="sigmoid")])`. In PyTorch: `nn.Sequential(nn.Linear(2, 2), nn.Sigmoid(), nn.Linear(2, 1), nn.Sigmoid())`. These library lines are not run here; the code file uses NumPy.

## What the sighted picture shows

Circles in columns: inputs on the left, the hidden layer in the middle, the output on the right, with a line from every circle in one column to every circle in the next. The lines are often drawn thicker for larger weights and coloured for sign.

## When it goes wrong

- **Shapes that do not match.** The number of columns of one table must equal the rows of the next. Most beginners' errors are here.
- **No activation.** Without one, two layers collapse into one linear layer: W2 times W1 is just another table.
- **Too many parameters** for the data, which leads to overfitting.

## The most important line

```python
H = (X @ W1.T + b1 > 0).astype(float)
```

A whole room computes at once, for a whole batch.

## Mental model to keep

### As a picture

A relay of rooms. In each room, every person listens to everyone in the room before, through wires of different strengths, adds up what they hear, and decides how loudly to speak. The last room's voice is the answer.

### As a rule, without a picture

Each neuron: weighted sum of the previous room, plus bias, through an activation. Matrix form: H = act(X W1 + b1), O = act(H W2 + b2). Parameters per layer: in times out plus out.

## If you get confused, explore it by touch

Put two coins for the inputs, two cups for the hidden room and one bowl for the output. Run a string from each coin to each cup, and from each cup to the bowl. Count the strings: they are the weights.

## Check yourself

1. How many parameters does a 3-4-2 network have?
2. X is 5 by 3 and W1 is 3 by 4. What is the shape of X W1?
3. Why does a network without activations collapse to one layer?

### Answers

1. 3 times 4 + 4, plus 4 times 2 + 2 = 26.
2. 5 by 4.
3. A product of linear maps is a linear map.

## Try next

- [Activations with an S shape](03-activations-with-an-s-shape.md)
