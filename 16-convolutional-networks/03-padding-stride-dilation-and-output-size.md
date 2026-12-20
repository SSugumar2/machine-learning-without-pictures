# Padding, stride, dilation and output size

- **Category**: Convolutional networks
- **Graphs used**: none. Sizes are given as numbers.
- **Prerequisites**: [Convolution](02-convolution.md)
- **Code file**: [03-padding-stride-dilation-and-output-size.py](../code/16-convolutional-networks/03-padding-stride-dilation-and-output-size.py)

## The idea in plain words

Three settings change where the window goes and what it covers:

- **Padding:** add a border of zeros around the image, so the window can be centred on edge pixels too. With "same" padding, the output keeps the input's size.
- **Stride:** how many steps the window moves each time. Stride 2 skips every other position and halves the size.
- **Dilation:** spread the kernel's cells apart, with gaps, so a 3 by 3 kernel covers a 5 by 5 area with only 9 weights.

The **receptive field** of an output cell is the patch of the original image that can affect it. It grows with each layer.

## The example we will use

Inputs of size 28, 7, 5 and 224, with kernels of 3 or 7.

## The equation, piece by piece

```
output size = floor( (n + 2p - d(k - 1) - 1) / s ) + 1
```

- **n**: input size. **k**: kernel size. **p**: padding on each side. **s**: stride. **d**: dilation.
- d(k - 1) + 1 is the span the kernel really covers.

Receptive field, layer by layer, starting at 1:

```
field = field + (k - 1) * d * jump,     then jump = jump * s
```

**jump** is how far apart neighbouring cells of the current layer are, measured in input pixels.

## The derivation

1. With padding, the input is n + 2p long.
2. The kernel covers d(k - 1) + 1 cells, so it fits in n + 2p - d(k - 1) positions, one step apart.
3. With stride s, only every s-th of those positions is used: floor of (that minus 1) divided by s, plus 1.

## Walkthrough with numbers

### Output sizes

- 28, kernel 3, no padding: **26**
- 28, kernel 3, padding 1: **28**. "Same" padding for a 3 by 3 kernel is 1.
- 28, kernel 3, padding 1, stride 2: **14**
- 7, kernel 3, stride 2: **3**
- 7, kernel 3, dilation 2, which covers 5 cells: **3**
- 224, kernel 7, padding 3, stride 2: **112**. The first layer of ResNet.

For a length of 5, kernel 3, stride 2 and padding 1, the window starts at positions **-1, 1 and 3**, where -1 is in the padding.

### Receptive fields

- 1, 2, 3 and 5 stacked 3 by 3 layers: **3, 5, 7 and 11**. Each layer adds 2.
- 3 by 3, then a 2 by 2 pool with stride 2, then 3 by 3: **8**. After the pool, each step covers 2 pixels.
- Three 3 by 3 layers with dilation 1, 2 and 4: **15**. Dilation grows the field fast without extra weights.

### Why stacks of small kernels

Three 3 by 3 layers have the same receptive field as one 7 by 7 layer. With 64 channels in and out, the 7 by 7 needs **200704** weights; the three 3 by 3s need **110592**, and add two more activations. This is the idea behind VGG.

## The code

```python
def out_size(n, k, p=0, s=1, d=1):
    return (n + 2 * p - d * (k - 1) - 1) // s + 1


def receptive(layers):
    rf, jump = 1, 1
    for k, s, d in layers:
        rf += (k - 1) * d * jump
        jump *= s
    return rf
```

In Keras: `layers.Conv2D(16, 3, strides=2, padding="same", dilation_rate=1)`. In PyTorch: `nn.Conv2d(3, 16, 3, stride=2, padding=1, dilation=1)`. Keras's padding is "valid" or "same"; PyTorch's is a number, or "same" with stride 1.

## What the sighted picture shows

A grid with a grey border of zero cells around it for padding, a window jumping two cells at a time for stride, and a kernel whose nine cells are spaced out with gaps for dilation.

## When it goes wrong

- **Sizes that do not divide evenly.** The floor drops the last cells. Check the formula.
- **"Same" padding with stride 2** gives size n / 2 rounded up, not n.
- **Dilation leaves gaps**, which can make a checkerboard pattern of blind spots when stacked badly.

## The most important line

```python
return (n + 2 * p - d * (k - 1) - 1) // s + 1
```

Every shape in a convolutional network comes from this one line.

## Mental model to keep

### As a picture

A stamp on a strip of paper. Padding adds blank margin so the stamp can sit at the very edge. Stride is how far you move your hand between stamps. Dilation is a stamp with its letters spread apart.

### As a rule, without a picture

Output = floor((n + 2p - d(k - 1) - 1) / s) + 1. "Same" padding for kernel 3 is 1. Stacked 3 by 3 layers grow the receptive field by 2 each, more after strides and with dilation.

## If you get confused, explore it by touch

Lay 7 coins in a row. Hold a 3-coin card over them and count how many positions it fits, moving one coin at a time, then two coins at a time.

## Check yourself

1. 32, kernel 5, no padding, stride 1. Output size?
2. 32, kernel 5, padding 2, stride 2?
3. Receptive field of four stacked 3 by 3 layers?

### Answers

1. 28.
2. 16.
3. 9.

## Try next

- [Pooling](04-pooling.md)
