# Building networks in code

- **Category**: Neural network basics
- **Graphs used**: none.
- **Prerequisites**: [Multi-layer network: the forward pass](02-multi-layer-network-the-forward-pass.md)
- **Code file**: [07-building-networks-in-code.py](../code/13-neural-network-basics/07-building-networks-in-code.py)

## The idea in plain words

The two main libraries for neural networks are **Keras**, part of TensorFlow and now also running on other back ends, and **PyTorch**. Each gives several ways to describe a network:

- **Sequential:** a straight stack of layers, one after another. The simplest.
- **Functional** (Keras): connect layers like a diagram, so a network can have several inputs, several outputs, or branches that join.
- **Subclassing** (Keras) and **Module** (PyTorch): write a class with a method that says how the values flow. The most flexible.

This walkthrough builds small versions of each in plain NumPy, so every step is visible, and shows the matching Keras and PyTorch code.

## The example we will use

A digit classifier: 784 inputs, a room of 128 neurons, a room of 64 neurons, and 10 outputs. ReLU in the hidden rooms, and logits at the end.

## The equation, piece by piece

Each dense layer:

```
output = activation(input @ W + b)
parameters = inputs * outputs + outputs
```

## The derivation

Why the parameter count matters: every parameter must be learned from data and stored. For this network:

1. 784 to 128: 784 times 128 + 128 = 100480.
2. 128 to 64: 128 times 64 + 64 = 8256.
3. 64 to 10: 64 times 10 + 10 = 650.
4. Total: **109386**. Most of them are in the first layer, which sees every pixel.

## Walkthrough with numbers

### Sequential

The NumPy version has a `Dense` class and a `Sequential` class that calls each layer in turn.

- Parameters per layer: **100480, 8256 and 650**.
- Total: **109386**.
- A batch of 32 images, each with 784 pixels, gives an output of shape **32 by 10**: 10 scores for each image.

The same in Keras:

```python
model = keras.Sequential([
    keras.Input(shape=(784,)),
    layers.Dense(128, activation="relu"),
    layers.Dense(64, activation="relu"),
    layers.Dense(10),
])
```

And in PyTorch:

```python
model = nn.Sequential(
    nn.Linear(784, 128), nn.ReLU(),
    nn.Linear(128, 64), nn.ReLU(),
    nn.Linear(64, 10),
)
```

`model.summary()` in Keras, and `sum(p.numel() for p in model.parameters())` in PyTorch, give the parameter count: 109386.

### Two inputs joined: the Functional style

A model with one input of 10 numbers and another of 5, each passed through its own layer of 8, joined into 16, then one output. Parameters: **153**. For a batch of 4, the output shape is **4 by 1**.

In Keras:

```python
a = keras.Input(shape=(10,))
b = keras.Input(shape=(5,))
joined = layers.Concatenate()([layers.Dense(8, activation="relu")(a), layers.Dense(8, activation="relu")(b)])
out = layers.Dense(1)(joined)
model = keras.Model(inputs=[a, b], outputs=out)
```

### Subclassing and Module

In PyTorch:

```python
class TwoInputs(nn.Module):
    def __init__(self):
        super().__init__()
        self.a = nn.Linear(10, 8)
        self.b = nn.Linear(5, 8)
        self.head = nn.Linear(16, 1)

    def forward(self, x1, x2):
        return self.head(torch.cat([torch.relu(self.a(x1)), torch.relu(self.b(x2))], dim=1))
```

Keras subclassing is the same idea, with `keras.Model` and a `call` method.

The Keras and PyTorch code in this walkthrough is not run here, because those libraries could not be installed in this environment; the NumPy versions in the code file are run and checked.

## The code

```python
import math


class Dense:
    def __init__(self, n_in, n_out, act, rng):
        self.W = rng.normal(0, math.sqrt(2 / n_in), size=(n_in, n_out))
        self.b = np.zeros(n_out)
        self.act = act

    def __call__(self, x):
        return self.act(x @ self.W + self.b)

    def count(self):
        return self.W.size + self.b.size


class Sequential:
    def __init__(self, layers):
        self.layers = layers

    def __call__(self, x):
        for layer in self.layers:
            x = layer(x)
        return x

    def count(self):
        return sum(layer.count() for layer in self.layers)
```

## What the sighted picture shows

Keras's `plot_model` draws the network as boxes joined by arrows, each box showing a layer's name and the shapes going in and out. For the two-input model, two arrows start separately and meet at the concatenate box.

## When it goes wrong

- **Shape mismatches.** Read the summary and check each layer's input and output shapes.
- **Forgetting the activation** between layers.
- **Softmax in the model and in the loss.** Choose one.
- **PyTorch modules not registered.** Layers stored in a plain Python list are not seen as parameters; use `nn.ModuleList`.

## The most important line

```python
return self.act(x @ self.W + self.b)
```

Every library layer is this line, plus bookkeeping for gradients and devices.

## Mental model to keep

### As a picture

Building with blocks. Sequential is stacking blocks in a single tower. Functional is building with blocks and connectors, so towers can split and join. Subclassing is carving your own blocks when the standard ones do not fit.

### As a rule, without a picture

Sequential for straight stacks. Functional for several inputs, outputs or branches. Subclass or Module for anything custom. Count parameters: in times out plus out, per layer.

## If you get confused, explore it by touch

Stack three boxes of different widths, wide at the bottom and narrow at the top, for 784, 128 and 64, and a small box for 10. Each box must accept what the one below hands it.

## Check yourself

1. How many parameters does a dense layer from 20 to 30 have?
2. And from 30 to 1?
3. When do you need the Functional style instead of Sequential?

### Answers

1. 630.
2. 31.
3. When the network has several inputs or outputs, or branches that join.

## Try next

- [Backpropagation through one neuron](../14-backpropagation/01-backpropagation-through-one-neuron.md)
