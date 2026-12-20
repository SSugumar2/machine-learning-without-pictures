# The ReLU family

- **Category**: Neural network basics
- **Graphs used**: curves, given by their values at a few points.
- **Prerequisites**: [Activations with an S shape](03-activations-with-an-s-shape.md)
- **Code file**: [04-the-relu-family.py](../code/13-neural-network-basics/04-the-relu-family.py)

## The idea in plain words

**ReLU**, the rectified linear unit, is the most used activation in deep learning: keep positive sums, and turn negative sums into 0. Its slope is exactly 1 for positive sums, so gradients pass through many layers without shrinking.

Its weakness: a neuron whose sum is always negative outputs 0 and has a slope of 0. It stops learning, called a **dead ReLU**. Many variants fix this by letting a little through on the negative side:

- **Leaky ReLU** and **PReLU:** a small straight slope for negatives. In PReLU, the slope is learned.
- **ELU** and **SELU:** a smooth curve that flattens towards a negative floor.
- **GELU**, **Swish** and **Mish:** smooth curves that dip slightly below zero and then rise.
- **Softplus:** a smooth version of ReLU, always positive.

## The example we will use

The values at **-2, -0.5, 0.5 and 2**.

## The equation, piece by piece

```
ReLU(z)      = max(0, z)
Leaky(z)     = z if z > 0, else 0.01 z
PReLU(z)     = z if z > 0, else a z        (a is learned)
ELU(z)       = z if z > 0, else e^z - 1
SELU(z)      = 1.0507 * (z if z > 0, else 1.6733 (e^z - 1))
GELU(z)      = z * P(normal value below z) = 0.5 z (1 + erf(z / square root of 2))
Swish(z)     = z * sigmoid(z)
Softplus(z)  = ln(1 + e^z)
Mish(z)      = z * tanh(softplus(z))
```

## The derivation

Why softplus is a smooth ReLU, and its slope is the sigmoid:

1. For large z, 1 + e^z is about e^z, so ln(1 + e^z) is about z.
2. For very negative z, e^z is near 0, so ln(1 + e^z) is near 0.
3. Its slope is e^z / (1 + e^z) = 1 / (1 + e^-z): the sigmoid.

Why SELU's odd constants: they are chosen so that if the inputs to a layer have mean 0 and variance 1, so do the outputs. Layers then keep their values in a steady range without extra normalisation.

## Walkthrough with numbers

### Values at -2, -0.5, 0.5 and 2

- ReLU: **0, 0, 0.5, 2**
- Leaky ReLU, 0.01: **-0.02, -0.005, 0.5, 2**
- PReLU with a = 0.25: **-0.5, -0.125, 0.5, 2**
- ELU: **-0.865, -0.393, 0.5, 2**
- SELU: **-1.52, -0.692, 0.525, 2.101**
- GELU: **-0.046, -0.154, 0.346, 1.954**
- Swish: **-0.238, -0.189, 0.311, 1.762**
- Softplus: **0.127, 0.474, 0.974, 2.127**
- Mish: **-0.253, -0.221, 0.375, 1.944**

### Slopes at -2, by the nudge test

ReLU **0**, Leaky **0.01**, PReLU **0.25**, ELU **0.135**, SELU **0.238**, GELU **-0.085**, Swish **-0.091**, Softplus **0.119**, Mish **-0.108**.

GELU, Swish and Mish have a slightly negative slope there: they dip below zero and come back up.

### Slopes at 2

ReLU, Leaky, PReLU and ELU: **1**. SELU **1.051**, GELU **1.085**, Swish **1.091**, Softplus **0.881**, Mish **1.069**.

### Checks

- Softplus slope at 1: **0.7311**, the sigmoid of 1.
- SELU on 200000 standard normal inputs: mean **0**, variance **1**.
- ReLU on the same inputs: **0.5** of the outputs are exactly 0.

## The code

```python
import math


def relu(z):
    return max(0.0, z)


def elu(z, a=1.0):
    return z if z > 0 else a * (math.exp(z) - 1)


def selu(z):
    return SELU_L * (z if z > 0 else SELU_A * (math.exp(z) - 1))


def gelu(z):
    return 0.5 * z * (1 + math.erf(z / math.sqrt(2)))


def swish(z):
    return z / (1 + math.exp(-z))


def softplus(z):
    return math.log(1 + math.exp(z))


def mish(z):
    return z * math.tanh(softplus(z))
```

In Keras: `activation="relu"`, `"elu"`, `"selu"`, `"gelu"`, `"swish"` and `layers.LeakyReLU`, `layers.PReLU`. In PyTorch: `nn.ReLU`, `nn.LeakyReLU`, `nn.PReLU`, `nn.ELU`, `nn.SELU`, `nn.GELU`, `nn.SiLU` for Swish, `nn.Softplus` and `nn.Mish`.

## What the sighted picture shows

A family of curves on one chart that all match the line y = z on the right. On the left, ReLU lies flat on zero, Leaky ReLU slopes gently below it, ELU and SELU curve down to a floor, and GELU, Swish and Mish dip just below zero near -1 before returning to zero.

## When it goes wrong

- **Dead ReLUs.** A large learning rate can push many neurons into the always-negative region. Leaky ReLU or a smaller rate helps.
- **SELU needs its conditions:** standard scaled inputs, LeCun initialisation and its own dropout, `AlphaDropout`.
- **Cost.** GELU, Swish and Mish need exponentials, slower than ReLU.

## The most important line

```python
return max(0.0, z)
```

Pass positives straight through, block negatives.

## Mental model to keep

### As a picture

A one-way valve: water flowing forward passes freely, water pushed backward is stopped. The variants let a small trickle flow backward, so the valve never seizes up.

### As a rule, without a picture

ReLU: max(0, z), slope 1 or 0. Leaky and PReLU: small slope for negatives. ELU and SELU: smooth negative floor. GELU, Swish, Mish: smooth with a small dip. Softplus: smooth ReLU, slope = sigmoid.

## If you get confused, explore it by touch

Lay a ruler flat on the table from the left up to a point, then tilt it upward from that point at 45 degrees. That bent ruler is ReLU. Lift the flat part slightly at its far left end, and you have Leaky ReLU.

## Check yourself

1. What are ReLU, Leaky ReLU with 0.01, and ELU at -3?
2. What is the slope of ReLU at 2?
3. Why does ReLU help deep networks train?

### Answers

1. 0, -0.03, and e^-3 - 1 = -0.95.
2. 1.
3. Its slope is 1 for positive sums, so gradients do not shrink as they pass back.

## Try next

- [Output activations](05-output-activations.md)
