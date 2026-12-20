# Convolution

- **Category**: Convolutional networks
- **Graphs used**: small grids, given row by row. A small window moves over the grid.
- **Prerequisites**: [Images as grids of numbers](01-images-as-grids-of-numbers.md), [Through convolution and pooling](../14-backpropagation/06-through-convolution-and-pooling.md)
- **Code file**: [02-convolution.py](../code/16-convolutional-networks/02-convolution.py)

## The idea in plain words

A **convolution** slides a small grid of weights, the **kernel** or **filter**, over the image. At each position, it multiplies the kernel with the patch of image under it and adds everything up. The results form a new grid, a **feature map**.

A kernel is a pattern detector. A kernel with positive numbers on the left and negative on the right responds strongly where brightness changes from left to right: a vertical edge.

Three key ideas:

- **Local:** each output only looks at a small patch.
- **Shared:** the same kernel is used at every position, so a pattern is found wherever it appears.
- **Many channels, many filters:** with several input channels, a filter has one kernel slice per channel, and their sums are added. A layer has many filters, each producing its own output channel.

Deep learning libraries actually compute **cross-correlation**: the kernel is not flipped. They call it convolution anyway, and so do we.

## The example we will use

A 4 by 5 image with a vertical edge, row by row, every row the same: **10, 10, 10, 0, 0**. Bright on the left, dark on the right.

A vertical edge kernel, every row the same: **1, 0, -1**.

## The equation, piece by piece

```
output(i, j) = sum over kernel rows u and columns v of kernel(u, v) * image(i + u, j + v)  +  bias
```

With C input channels:

```
output(i, j) = sum over channels c of [ sum over u, v of kernel(c, u, v) * image(c, i + u, j + v) ]  +  bias
```

Parameters of a layer:

```
(kernel height * kernel width * input channels + 1) * number of filters
```

## The derivation

Why convolution needs so few parameters: a dense layer connects every input to every output. A convolution connects each output only to a small patch, and uses the same weights at every position. The number of weights depends on the kernel size and channels, not on the image size.

## Walkthrough with numbers

### One dimension

The signal 1, 2, 3, 4, 5 with the kernel 1, 0, -1 gives **-2, -2, -2**: the signal rises by a steady 1 per step, so each "left minus right" is -2.

### The edge image

A 3 by 3 kernel on a 4 by 5 image fits in 2 by 3 positions. The output, row by row:

- Row 1: **0, 30, 30**
- Row 2: **0, 30, 30**

At output position (1, 2), the window covers image rows 1 to 3 and columns 2 to 4: 10, 10, 0 in each row. Multiplied by 1, 0, -1 and added: 10 - 0 = 10 per row, **30** in all. That window straddles the edge.

At (1, 1), the window covers columns 1 to 3, all 10: 10 - 10 = 0 per row. No edge.

SciPy's `correlate2d` gives the same.

### A horizontal edge kernel

The same kernel turned on its side, rows 1, 1, 1; 0, 0, 0; -1, -1, -1. On this image, every output is **0**: there is no change from top to bottom.

### Two channels

Channel A, rows 1, 2 and 3, 4, with kernel 1, 0 and 0, 1: 1 + 4 = **5**.

Channel B, rows 0, 1 and 1, 0, with kernel all 1s: **2**.

With a bias of 0.5, the filter's output is **7.5**.

### Counting parameters

- 3 by 3 kernels, 3 input channels, 16 filters: (27 + 1) times 16 = **448**
- 3 by 3, 64 channels in, 128 out: **73856**
- A dense layer from a 32 by 32 colour image to just 16 outputs: **49168**

## The code

```python
def conv2d(img, k):
    kh, kw = k.shape
    out = np.zeros((img.shape[0] - kh + 1, img.shape[1] - kw + 1))
    for i in range(out.shape[0]):
        for j in range(out.shape[1]):
            out[i, j] = (img[i:i + kh, j:j + kw] * k).sum()
    return out
```

In Keras: `layers.Conv2D(filters=16, kernel_size=3)`. In PyTorch: `nn.Conv2d(in_channels=3, out_channels=16, kernel_size=3)`.

## What the sighted picture shows

A large grid with a small square window outlined on it, and an arrow from the window to one cell of a smaller output grid. In animations, the window slides along each row, then drops to the next row. The output of an edge kernel shows bright lines where the original image has edges.

## When it goes wrong

- **Shapes.** The output is smaller than the input unless padding is added. See [Padding, stride, dilation and output size](03-padding-stride-dilation-and-output-size.md).
- **Kernel flipping.** Textbook convolution flips the kernel; libraries do not.
- **Channel counts.** A filter's depth must equal the number of input channels.

## The most important line

```python
out[i, j] = (img[i:i + kh, j:j + kw] * k).sum()
```

Multiply the window by the kernel, add it all up, move on.

## Mental model to keep

### As a picture

A magnifying glass with a pattern printed on it, slid across a page. Wherever the page underneath matches the pattern, the glass lights up brightly. Many glasses with different patterns each make their own map of where their pattern was found.

### As a rule, without a picture

Slide the kernel; at each position, multiply and add. Same kernel everywhere. Several channels: add the per-channel sums. Several filters: several output channels. Parameters: (k times k times channels in + 1) times filters.

## If you get confused, explore it by touch

Cut a 3 by 3 window in a card and lay it on a grid of coin stacks. At each position, add the stacks on the left column and subtract those on the right column. Slide the card one step and repeat.

## Check yourself

1. The 2 by 2 image 1, 2; 3, 4 with a 2 by 2 kernel of all 1s. What is the output?
2. How many parameters do 6 filters of 5 by 5 on a greyscale image have?
3. Why does a vertical edge kernel give 0 on a flat area?

### Answers

1. 10.
2. (25 + 1) times 6 = 156.
3. Left and right are equal, so the positive and negative parts cancel.

## Try next

- [Padding, stride, dilation and output size](03-padding-stride-dilation-and-output-size.md)
