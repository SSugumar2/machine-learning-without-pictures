# Types of convolution

- **Category**: Convolutional networks
- **Graphs used**: none.
- **Prerequisites**: [Convolution](02-convolution.md)
- **Code file**: [06-types-of-convolution.py](../code/16-convolutional-networks/06-types-of-convolution.py)

## The idea in plain words

A standard convolution looks at a window in space **and** at all channels at once. Some variants split that work to save computation:

- **1 by 1 convolution:** a window of a single pixel. It only mixes channels, separately at every position. Used to shrink or grow the number of channels cheaply.
- **Grouped convolution:** split the channels into groups, and convolve each group separately.
- **Depthwise separable convolution:** first a **depthwise** step, one small kernel per channel, looking only in space; then a **pointwise** 1 by 1 step that mixes the channels.

## The example we will use

- One pixel with 3 channels: **0.5, 1 and 2**, mixed into 2 channels by a 1 by 1 layer with weights: column 1 is 1, 0.5, 0; column 2 is 0, 1, -1.
- A layer from 64 to 128 channels with 3 by 3 kernels, built in different ways.

## The equation, piece by piece

Weights, without biases:

```
standard:   k * k * C_in * C_out
grouped:    k * k * (C_in / g) * (C_out / g) * g
separable:  k * k * C_in  +  C_in * C_out
```

## The derivation

Why separable saves so much: divide its weights by the standard count:

1. (k^2 C_in + C_in C_out) / (k^2 C_in C_out) = 1 / C_out + 1 / k^2.
2. With k = 3 and C_out = 128: 1/128 + 1/9, about **0.119**.
3. So a depthwise separable layer needs about one eighth of the weights and multiplications.

## Walkthrough with numbers

### 1 by 1

The pixel 0.5, 1, 2 becomes:

- channel 1: 0.5 times 1 + 1 times 0.5 + 2 times 0 = **1**
- channel 2: 0 + 1 - 2 = **-1**

The same mixing happens at every pixel of the image.

### Weights for 3 by 3, 64 to 128

- Standard: **73728**
- 4 groups: **18432**, a quarter
- Depthwise separable: **8768**, a share of **0.119**

### The bottleneck

Shrinking 256 channels to 64 with a 1 by 1, doing a 3 by 3 at 64, and growing back to 256 with a 1 by 1 costs **69632** weights. A single 3 by 3 at 256 channels costs **589824**. This "bottleneck" is used in ResNet-50 and deeper.

### Depthwise then pointwise

Two channels of a 3 by 3 window, holding 0 to 8 and 9 to 17, each averaged by its own depthwise kernel: **4** and **13**. Then a pointwise step with weights 1 and -1: **-9**.

## The code

```python
def standard(k, cin, cout):
    return k * k * cin * cout


def grouped(k, cin, cout, g):
    return k * k * (cin // g) * (cout // g) * g


def separable(k, cin, cout):
    return k * k * cin + cin * cout
```

In Keras: `layers.Conv2D(64, 1)`, `layers.Conv2D(128, 3, groups=4)`, `layers.DepthwiseConv2D(3)` and `layers.SeparableConv2D(128, 3)`. In PyTorch: `nn.Conv2d(64, 128, 3, groups=4)`, and for depthwise, `groups` equal to the number of input channels, followed by a 1 by 1 `nn.Conv2d`.

## What the sighted picture shows

A block of channels stacked like slices of bread. A standard filter is a block reaching through all slices. A depthwise filter is a thin square on each slice alone. A 1 by 1 filter is a single thin skewer through all slices at one point.

## When it goes wrong

- **Separable layers learn less per layer.** They are usually used in larger numbers.
- **Grouped convolutions** stop information flowing between groups, unless the channels are shuffled or mixed afterwards.
- **Fewer weights does not always mean faster** on every device; memory access matters too.

## The most important line

```python
return k * k * cin + cin * cout
```

Look in space per channel, then mix channels, instead of doing both at once.

## Mental model to keep

### As a picture

A team of translators. The standard way: every translator reads every language and every page. Depthwise separable: each translator first reads only one language closely, then a meeting combines their notes. Much less reading, nearly as good a result.

### As a rule, without a picture

1 by 1: mixes channels per pixel. Grouped: separate groups of channels. Depthwise separable: per-channel spatial kernel, then 1 by 1 mixing; about 1/C_out + 1/k^2 of the cost.

## If you get confused, explore it by touch

Stack three sheets of paper for three channels. Poke one pin straight through all three at one spot: that is a 1 by 1 convolution, reading one point on every sheet.

## Check yourself

1. Weights of a 1 by 1 layer from 512 to 128 channels?
2. Weights of a depthwise separable 3 by 3 layer from 32 to 32?
3. Why use 1 by 1 layers in bottlenecks?

### Answers

1. 65536.
2. 288 + 1024 = 1312.
3. They cheaply shrink the channels before the costly 3 by 3 layer, and grow them back after.

## Try next

- [A full CNN, traced end to end](07-a-full-cnn-traced-end-to-end.md)
