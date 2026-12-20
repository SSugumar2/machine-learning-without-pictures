# Images as grids of numbers

- **Category**: Convolutional networks
- **Graphs used**: small grids, given row by row. A position is (row, column), counted from 1.
- **Prerequisites**: [Tensors and shapes](../00-foundations/13-tensors-and-shapes.md), [Scaling](../01-data-preparation/04-scaling.md)
- **Code file**: [01-images-as-grids-of-numbers.py](../code/16-convolutional-networks/01-images-as-grids-of-numbers.py)

## The idea in plain words

To a computer, an image is a grid of numbers. Each cell is a **pixel**.

- A **greyscale** image has one number per pixel, usually from 0 for black to 255 for white.
- A **colour** image has three numbers per pixel, called **channels**: red, green and blue. It is a stack of three grids.

Before a network sees an image, the numbers are usually scaled: divided by 255 to lie between 0 and 1, or standardised to mean 0 and spread 1.

A position in a grid is written **(row, column)**, counting rows from the top and columns from the left.

## The example we will use

A 4 by 4 greyscale image, row by row:

- Row 1: **0, 50, 100, 150**
- Row 2: **0, 50, 100, 150**
- Row 3: **255, 255, 0, 0**
- Row 4: **255, 255, 0, 0**

The top half fades from black on the left to mid grey on the right. The bottom half is white on the left and black on the right.

And a 2 by 2 colour image: a red pixel, a green pixel, a blue pixel and a white pixel.

## The equation, piece by piece

```
scaled = value / 255
standardised = (value - mean) / spread
grey = 0.299 * red + 0.587 * green + 0.114 * blue
```

The grey formula weighs green most, because human eyes are most sensitive to green.

## The derivation

Why scale: networks learn best when inputs are small and centred, as in [Scaling](../01-data-preparation/04-scaling.md). With raw values up to 255, the first layer's sums are huge, activations saturate, and the right learning rate is hard to find.

## Walkthrough with numbers

### Reading the grid

- Row 1 is 0, 50, 100, 150; row 3 is 255, 255, 0, 0.
- The pixel at (row 3, column 2) is **255**: white.

### Scaling

Row 1 divided by 255: **0, 0.196, 0.392 and 0.588**.

### Standardising

The whole image has a mean of **101.25** and a spread of **101.881**. Row 1 becomes **-0.994, -0.503, -0.012 and 0.479**.

### Colour

The colour image has the shape **2 by 2 by 3**: rows, columns, channels. Some libraries, such as PyTorch, put channels first: **3 by 2 by 2**.

Turned into grey: red **76.24**, green **149.69**, blue **29.07**, white **255**. Green looks brightest to us, and the formula agrees.

### Size

A 224 by 224 colour image holds **150528** numbers. A batch of 32 such images holds **4816896**.

## The code

The code file works directly with NumPy arrays: `G / 255`, `(G - G.mean()) / G.std()`, and `C @ [0.299, 0.587, 0.114]` for grey. To load real images: `PIL.Image.open(path)` and `numpy.asarray(image)`; in Keras, `keras.utils.load_img`; in PyTorch, `torchvision.io.read_image`.

## What the sighted picture shows

The image itself: a dark-to-grey band across the top and a white and black block below. Zoomed in, each pixel is a small square of one shade, and a colour image's three channels can be shown as three separate greyish pictures.

## When it goes wrong

- **Channel order.** Some libraries store blue, green, red.
- **Channels first or last.** A shape mismatch is the most common error.
- **Different scaling** between training and use.
- **Integer overflow.** Doing arithmetic on 8-bit pixel values wraps around above 255; convert to floats first.

## The most important line

```python
grey = C @ np.array([0.299, 0.587, 0.114])
```

A colour pixel is three numbers; mixing them with weights gives one.

## Mental model to keep

### As a picture

A mosaic made of tiny square tiles, each tile painted one shade. A colour mosaic is three transparent mosaics stacked, one in red, one in green and one in blue.

### As a rule, without a picture

Grey image: rows by columns. Colour: rows by columns by 3, or 3 by rows by columns. Positions are (row, column). Scale to 0 to 1 or standardise before training.

## If you get confused, explore it by touch

Make a 4 by 4 grid of coins on a table, with stacks of different heights for the brightness. Run your fingers along a row, then down a column, to find (row 3, column 2).

## Check yourself

1. What is 128 scaled to between 0 and 1?
2. How many numbers are in a 28 by 28 greyscale image?
3. What is the shape of a 32 by 32 colour image with channels last?

### Answers

1. 0.502.
2. 784.
3. 32 by 32 by 3.

## Try next

- [Convolution](02-convolution.md)
