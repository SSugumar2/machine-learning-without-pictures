# Transposed convolution and upsampling

- **Category**: Convolutional networks
- **Graphs used**: small grids, given row by row.
- **Prerequisites**: [Padding, stride, dilation and output size](03-padding-stride-dilation-and-output-size.md)
- **Code file**: [05-transposed-convolution-and-upsampling.py](../code/16-convolutional-networks/05-transposed-convolution-and-upsampling.py)

## The idea in plain words

Convolutions and pooling shrink a grid. Some tasks need to **grow** it again: segmentation must give an answer for every pixel, and image generators must make full-size pictures from small codes.

- **Upsampling** repeats or blends values: **nearest** copies each value into a block; **bilinear** blends smoothly between neighbours. No weights.
- **Transposed convolution**, sometimes wrongly called deconvolution, has learned weights. Each input value **stamps** a copy of the kernel, scaled by itself, onto a larger output grid. Where stamps overlap, they add.

## The example we will use

A 2 by 2 input, rows **1, 2** and **3, 4**.

A 3 by 3 kernel with ones in the corners and the centre: rows **1, 0, 1**; **0, 1, 0**; **1, 0, 1**.

Stride 2.

## The equation, piece by piece

```
output size = (n - 1) * s - 2p + k
for each input cell (i, j):
    add input(i, j) * kernel to the output, starting at (i * s, j * s)
```

## The derivation

Why it is called transposed: a normal convolution can be written as one big matrix multiplying the flattened input. The transposed convolution multiplies by that matrix turned around. That is also exactly what the backward pass of a convolution does, so the same code serves both.

## Walkthrough with numbers

### Size

(2 - 1) times 2 + 3 = **5**. A 2 by 2 grid becomes 5 by 5.

### The stamps

- Input 1 stamps the kernel, times 1, at the top left, rows 1 to 3 and columns 1 to 3.
- Input 2 stamps it, times 2, at rows 1 to 3 and columns 3 to 5.
- Input 3, times 3, at rows 3 to 5 and columns 1 to 3.
- Input 4, times 4, at rows 3 to 5 and columns 3 to 5.

### The result, row by row

- **1, 0, 3, 0, 2**
- **0, 1, 0, 2, 0**
- **4, 0, 10, 0, 6**
- **0, 3, 0, 4, 0**
- **3, 0, 7, 0, 4**

The centre cell, (3, 3), is **10**: all four stamps put a corner there, 1 + 2 + 3 + 4.

### Upsampling

Nearest, by 2: rows **1, 1, 2, 2**; **1, 1, 2, 2**; **3, 3, 4, 4**; **3, 3, 4, 4**.

Linear upsampling on a line, from (1, 3) to four points with the ends kept: **1, 1.667, 2.333 and 3**.

### Padding

With padding 1, the size formula gives (2 - 1) times 2 - 2 + 3 = **3**.

## The code

```python
def transposed(x, k, s):
    n = (x.shape[0] - 1) * s + k.shape[0]
    out = np.zeros((n, n))
    for i in range(x.shape[0]):
        for j in range(x.shape[1]):
            out[i * s:i * s + k.shape[0], j * s:j * s + k.shape[1]] += x[i, j] * k
    return out
```

In Keras: `layers.Conv2DTranspose(16, 3, strides=2)` and `layers.UpSampling2D(2, interpolation="bilinear")`. In PyTorch: `nn.ConvTranspose2d(8, 16, 3, stride=2)` and `nn.Upsample(scale_factor=2, mode="bilinear")`.

## What the sighted picture shows

A small grid on the left, and a larger grid on the right with overlapping stamped squares, darker where they overlap. Generated images from transposed convolutions sometimes show a faint checkerboard pattern where overlaps are uneven.

## When it goes wrong

- **Checkerboard patterns.** When the kernel size is not divisible by the stride, some output cells get more overlaps than others. Upsampling followed by a normal convolution avoids this.
- **Output size off by one.** Use `output_padding` in PyTorch or check the formula.
- **Thinking it undoes a convolution.** It restores the size, not the original values.

## The most important line

```python
out[i * s:i * s + k.shape[0], j * s:j * s + k.shape[1]] += x[i, j] * k
```

Each input stamps a scaled kernel, and overlapping stamps add.

## Mental model to keep

### As a picture

Rubber stamps on a large sheet. Each small input cell is a stamp pressed with a strength equal to its value, at positions spaced two apart. Where the stamps overlap, the ink adds up.

### As a rule, without a picture

Output size = (n - 1) s - 2p + k. Each input times the kernel is added at its spot. Upsampling: copy (nearest) or blend (bilinear), no weights.

## If you get confused, explore it by touch

Make a 3 by 3 stamp from cardboard. Press it with one, two, three and four coins' weight at four positions two squares apart on a grid, and count the coins on the centre square where all four overlap.

## Check yourself

1. Input size 4, kernel 2, stride 2, no padding. Output size?
2. Nearest upsampling of a 1 by 1 grid holding 5, by 3. What is the sum of the result?
3. Why is it called transposed?

### Answers

1. 8.
2. 45: nine cells of 5.
3. It multiplies by the turned-around matrix of a normal convolution.

## Try next

- [Types of convolution](06-types-of-convolution.md)
