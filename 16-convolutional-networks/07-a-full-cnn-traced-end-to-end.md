# A full CNN, traced end to end

- **Category**: Convolutional networks
- **Graphs used**: none. Shapes are given layer by layer.
- **Prerequisites**: [Convolution](02-convolution.md), [Pooling](04-pooling.md), [Padding, stride, dilation and output size](03-padding-stride-dilation-and-output-size.md)
- **Code file**: [07-a-full-cnn-traced-end-to-end.py](../code/16-convolutional-networks/07-a-full-cnn-traced-end-to-end.py)

## The idea in plain words

A convolutional neural network, CNN, for classifying images usually has two parts:

1. **Feature extraction:** convolution and pooling layers, repeated. The grids get smaller and the channels get more numerous: from pixels to edges to shapes to parts.
2. **Classification:** flatten the last grid into a list, and use dense layers to give a score for each class.

This walkthrough traces a small CNN for 28 by 28 greyscale digits, the size of the MNIST data set, showing the shape and the parameter count at every layer.

## The example we will use

1. Input: 28 by 28 by 1
2. Convolution: 8 filters of 3 by 3, no padding, ReLU
3. Max pooling 2 by 2
4. Convolution: 16 filters of 3 by 3, ReLU
5. Max pooling 2 by 2
6. Flatten
7. Dense: 10 outputs

## The equation, piece by piece

```
convolution output size = n - k + 1         (no padding, stride 1)
pooling output size     = floor(n / 2)
convolution parameters  = (k * k * C_in + 1) * C_out
dense parameters        = inputs * outputs + outputs
```

## The derivation

Why the channels grow as the grid shrinks: each pooling halves the size, so the network can afford more filters later, at the same cost. And deeper layers see larger patches of the image, so they can detect more kinds of larger patterns.

## Walkthrough with numbers

### Shapes, layer by layer

1. Input: **28 by 28 by 1**
2. After convolution 1: **26 by 26 by 8**
3. After pooling 1: **13 by 13 by 8**
4. After convolution 2: **11 by 11 by 16**
5. After pooling 2: **5 by 5 by 16**. 11 / 2 rounded down.
6. Flattened: **400** numbers
7. Output: **10** scores

A forward pass with random weights in the code file produces exactly these shapes.

### Parameters

- Convolution 1: (3 times 3 times 1 + 1) times 8 = **80**
- Convolution 2: (3 times 3 times 8 + 1) times 16 = **1168**
- Dense: (400 + 1) times 10 = **4010**
- Pooling and flattening: 0
- Total: **5258**

A dense network with one hidden room, 784-128-10, needs **101770**: about 19 times as many.

### Work

- Convolution 1 does 26 times 26 times 8 times 9 = **48672** multiply-adds.
- Convolution 2 does 11 times 11 times 16 times 9 times 8 = **139392**.

The second layer has 15 times the parameters of the first, but only about 3 times the work, because its grid is smaller.

## The code

```python
def conv(x, w, b):
    k = w.shape[0]
    h, wd, cin = x.shape
    out = np.zeros((h - k + 1, wd - k + 1, w.shape[3]))
    for i in range(out.shape[0]):
        for j in range(out.shape[1]):
            patch = x[i:i + k, j:j + k, :]
            out[i, j] = np.tensordot(patch, w, axes=([0, 1, 2], [0, 1, 2])) + b
    return np.maximum(out, 0)


def maxpool(x):
    h, w, c = x.shape
    return x[:h // 2 * 2, :w // 2 * 2].reshape(h // 2, 2, w // 2, 2, c).max(axis=(1, 3))
```

In Keras:

```python
model = keras.Sequential([
    keras.Input(shape=(28, 28, 1)),
    layers.Conv2D(8, 3, activation="relu"), layers.MaxPooling2D(2),
    layers.Conv2D(16, 3, activation="relu"), layers.MaxPooling2D(2),
    layers.Flatten(), layers.Dense(10),
])
```

`model.summary()` would list the same shapes and parameter counts. As with the other Keras and PyTorch code in this repository, it is not run here.

## What the sighted picture shows

A row of boxes growing thinner and deeper from left to right: a flat square for the image, then thicker but smaller blocks for each feature map, then a long thin bar for the flattened list, and a short bar of 10 at the end.

## When it goes wrong

- **Shape mismatch at the dense layer.** The flattened size must be computed correctly; global average pooling avoids this.
- **Too much pooling** for a small image: 28 can only be halved a few times.
- **Forgetting the activation** after convolutions.
- **Most parameters in the dense layer**, which may overfit.

## The most important line

```python
out[i, j] = np.tensordot(patch, w, axes=([0, 1, 2], [0, 1, 2])) + b
```

At each position, the whole patch, through every channel, is matched with every filter at once.

## Mental model to keep

### As a picture

An assembly line in a factory that turns a photo into a decision. The first station marks edges, the next station groups edges into shapes, each station's output smaller but richer than its input. The last station reads the summary and names the digit.

### As a rule, without a picture

Convolution then pooling, repeated: grids shrink, channels grow. Flatten, then dense layers to class scores. Track sizes with n - k + 1 and halving; count parameters per layer.

## If you get confused, explore it by touch

Lay out boxes of different shapes in a row: a big flat tray, then smaller and deeper boxes, then a long thin tube. Each must fit into the next.

## Check yourself

1. A convolution of 32 filters of 5 by 5 on a colour image. How many parameters?
2. A 32 by 32 grid after one 2 by 2 pooling?
3. Why does the second convolution have more parameters but not much more work?

### Answers

1. (75 + 1) times 32 = 2432.
2. 16 by 16.
3. Its grid is much smaller, so it is applied at fewer positions.

## Try next

- [Well-known CNN designs](08-well-known-cnn-designs.md)
