# Activations with an S shape

- **Category**: Neural network basics
- **Graphs used**: curves, given by their values at a few points.
- **Prerequisites**: [Functions and their shapes](../00-foundations/05-functions-and-their-shapes.md), [Derivatives by the nudge test](../00-foundations/07-derivatives-by-the-nudge-test.md)
- **Code file**: [03-activations-with-an-s-shape.py](../code/13-neural-network-basics/03-activations-with-an-s-shape.py)

## The idea in plain words

An activation turns a neuron's sum into its output. The first activations were S-shaped: flat at both ends, rising in the middle.

- **Step:** jumps from 0 to 1 at zero. No slope to learn from.
- **Sigmoid:** a smooth S from 0 to 1.
- **Tanh:** a smooth S from -1 to 1, centred on zero.
- **Hard sigmoid:** a cheap straight-line version of the sigmoid, flat beyond plus and minus 3.

For learning, what matters most is the **slope**: training passes gradients back through these slopes.

## The example we will use

The values at **-4, -1, 0, 1 and 4**.

## The equation, piece by piece

```
sigmoid(z) = 1 / (1 + e^-z)          slope = s (1 - s)
tanh(z)    = (e^z - e^-z) / (e^z + e^-z)   slope = 1 - t^2
hard sigmoid(z) = z / 6 + 0.5, kept between 0 and 1
```

## The graph, step by step

Sigmoid at the five points:

1. At -4: **0.018**, almost 0.
2. At -1: **0.2689**.
3. At 0: **0.5**, the middle.
4. At 1: **0.7311**.
5. At 4: **0.982**, almost 1.

Shape in one sentence: a flat floor at 0 on the left, a smooth climb through 0.5 at zero, and a flat ceiling at 1 on the right.

## The derivation

### The sigmoid's slope

1. s = (1 + e^-z)^-1.
2. By the chain rule, the slope is (1 + e^-z)^-2 times e^-z.
3. Write it as [1 / (1 + e^-z)] times [e^-z / (1 + e^-z)].
4. The first part is s. The second is 1 - s.
5. So the slope is **s (1 - s)**, largest at s = 0.5, where it is **0.25**.

### Tanh and sigmoid are related

tanh(z) = 2 sigmoid(2z) - 1. Tanh is a sigmoid stretched to the range -1 to 1. Its largest slope is **1**, at zero.

## Walkthrough with numbers

### Values

- Step: 0, 0, 0, 1, 1
- Tanh: **-0.9993, -0.7616, 0, 0.7616, 0.9993**
- Hard sigmoid: **0, 0.3333, 0.5, 0.6667, 1**

### Slopes

- Sigmoid: **0.0177, 0.1966, 0.25, 0.1966, 0.0177**
- Tanh: **0.0013, 0.42, 1, 0.42, 0.0013**

The nudge test at 1 gives the same: **0.1966** and **0.42**.

tanh(1) = **0.761594**, and 2 sigmoid(2) - 1 = **0.761594**.

### The problem with S shapes

At the flat ends, the slope is almost zero: **0.0177** for the sigmoid at 4. A neuron there is **saturated**: it hardly learns.

And even at best, each sigmoid layer multiplies a gradient by at most 0.25. Through 5 layers: **0.00098**. This is why deep networks moved to the [ReLU family](04-the-relu-family.md). See [Vanishing and exploding gradients](../14-backpropagation/10-vanishing-and-exploding-gradients.md).

S shapes are still used where an output between 0 and 1 or -1 and 1 is needed: for chances, and inside the gates of LSTMs.

## The code

```python
import math


def sigmoid(z):
    return 1 / (1 + math.exp(-z))


def hard_sigmoid(z):
    return min(1.0, max(0.0, z / 6 + 0.5))
```

In Keras: `activation="sigmoid"`, `"tanh"` and `"hard_sigmoid"`. In PyTorch: `nn.Sigmoid()`, `nn.Tanh()` and `nn.Hardsigmoid()`. Note that PyTorch's hard sigmoid uses the same z / 6 + 0.5.

## What the sighted picture shows

Three S curves on one chart: the step as a sharp corner, the sigmoid as a gentle S between 0 and 1, and tanh as a steeper S between -1 and 1, crossing zero at zero. Their slopes are drawn as bell-shaped bumps, tallest at zero.

## When it goes wrong

- **Saturation.** Large sums push neurons to the flat ends, where learning stops.
- **Sigmoid's outputs are all positive.** The next layer's gradients all share a sign, which slows learning. Tanh, centred on zero, is better for hidden layers.
- **Deep stacks of S shapes** make gradients vanish.

## The most important line

```python
return 1 / (1 + math.exp(-z))
```

A smooth switch with a slope everywhere, but a slope that fades at the ends.

## Mental model to keep

### As a picture

A dimmer switch on a light. Turned far down, the light is off and turning further does nothing. Turned far up, it is fully on and turning further does nothing. Only in the middle does a turn change the brightness.

### As a rule, without a picture

Sigmoid: 0 to 1, slope s(1 - s), at most 0.25. Tanh: -1 to 1, slope 1 - t^2, at most 1. Both flatten at the ends, so gradients vanish there.

## If you get confused, explore it by touch

Slide your finger up a ramp that starts flat, rises steeply in the middle, and flattens again at the top, such as a sheet of paper curled over a book. The steep middle is where the slope is.

## Check yourself

1. What is the sigmoid of 2?
2. What is its slope there?
3. Why do S-shaped activations make deep networks hard to train?

### Answers

1. 0.881.
2. 0.881 times 0.119 = 0.105.
3. Their slopes are small, at most 0.25 for the sigmoid, and multiplying many small slopes makes the gradient vanish.

## Try next

- [The ReLU family](04-the-relu-family.md)
