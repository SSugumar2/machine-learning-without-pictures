# Pooling

- **Category**: Convolutional networks
- **Graphs used**: a small grid, given row by row.
- **Prerequisites**: [Convolution](02-convolution.md)
- **Code file**: [04-pooling.py](../code/16-convolutional-networks/04-pooling.py)

## The idea in plain words

**Pooling** shrinks a feature map by summarising small windows. It has no weights to learn.

- **Max pooling:** keep the largest value in each window. "Was the pattern found anywhere here?"
- **Average pooling:** keep the average. "How much of the pattern is here?"
- **Global pooling:** one window covering the whole map, giving one number per channel. Used at the end of modern networks instead of a large dense layer.

Pooling also makes the network a little less sensitive to small shifts in where a pattern appears.

## The example we will use

A 4 by 4 feature map, row by row:

- **1, 3, 2, 0**
- **4, 6, 1, 1**
- **0, 2, 5, 7**
- **1, 1, 8, 2**

Pooled with 2 by 2 windows and stride 2.

## The equation, piece by piece

```
max pool:     out(i, j) = largest value in the window at (i, j)
average pool: out(i, j) = average of the window
global average: one value per channel = average of the whole map
```

## The derivation

Why global average pooling saves so many parameters: the last convolutional layer of a classifier is often 7 by 7 with 512 channels. Flattening gives 7 times 7 times 512 numbers, each connected to every class. Global average pooling first reduces each channel to one number, so only 512 numbers are connected.

## Walkthrough with numbers

### The four windows

- Top left: 1, 3, 4, 6
- Top right: 2, 0, 1, 1
- Bottom left: 0, 2, 1, 1
- Bottom right: 5, 7, 8, 2

### Max pooling

**6, 2** in the first row and **2, 8** in the second.

### Average pooling

**3.5, 1** and **1, 5.5**.

### Global

The global average is **2.75**, the global maximum **8**.

### Parameters saved

A 7 by 7 by 512 map:

- Global average pooling gives **512** numbers; a dense layer to 1000 classes needs **513000** parameters.
- Flattening gives **25088** numbers; the dense layer needs **25089000** parameters, about 49 times as many.

## The code

```python
def pool(x, f):
    return np.array([[f(x[i:i + 2, j:j + 2]) for j in (0, 2)] for i in (0, 2)])
```

In Keras: `layers.MaxPooling2D(2)`, `layers.AveragePooling2D(2)` and `layers.GlobalAveragePooling2D()`. In PyTorch: `nn.MaxPool2d(2)`, `nn.AvgPool2d(2)` and `nn.AdaptiveAvgPool2d(1)`.

## What the sighted picture shows

A 4 by 4 grid divided into four coloured 2 by 2 blocks, with an arrow from each block to one cell of a 2 by 2 output, holding that block's largest number.

## When it goes wrong

- **Too much pooling** loses position information needed for tasks like segmentation.
- **Max pooling ignores everything but the winner**, which can throw away useful detail.
- **Many modern networks** use strided convolutions instead, which can learn how to shrink.

## The most important line

```python
return np.array([[f(x[i:i + 2, j:j + 2]) for j in (0, 2)] for i in (0, 2)])
```

Summarise each window by one number.

## Mental model to keep

### As a picture

Reporting the weather for a country divided into regions. Max pooling reports the hottest town in each region. Average pooling reports the average temperature. Global pooling gives one number for the whole country.

### As a rule, without a picture

Max: largest in each window. Average: mean. Global: one value per channel. No weights. Halves the size with 2 by 2 windows and stride 2.

## If you get confused, explore it by touch

Lay 16 coin stacks in a 4 by 4 grid. Divide it into four 2 by 2 corners with string. In each corner, find the tallest stack by touch.

## Check yourself

1. What is the max pool of the window 2, 9, 4, 1?
2. And its average pool?
3. Why does global average pooling need fewer parameters after it?

### Answers

1. 9.
2. 4.
3. It reduces each channel's whole map to one number, so far fewer numbers reach the dense layer.

## Try next

- [Transposed convolution and upsampling](05-transposed-convolution-and-upsampling.md)
