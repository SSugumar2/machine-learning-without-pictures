# Autoencoder

- **Category**: Models that create data
- **Graphs used**: points in a plane, given by coordinates.
- **Prerequisites**: [Principal component analysis](../09-clustering-reduction-and-patterns/07-principal-component-analysis.md), [Building networks in code](../13-neural-network-basics/07-building-networks-in-code.md)
- **Code file**: [01-autoencoder.py](../code/19-models-that-create-data/01-autoencoder.py)

## The idea in plain words

An **autoencoder** is a network trained to output its own input. That sounds pointless, but in the middle there is a narrow layer, the **code**, smaller than the input. To rebuild the input from so few numbers, the network must learn what matters in the data.

- **Encoder:** squeezes the input into the code.
- **Decoder:** rebuilds the input from the code.
- **Loss:** how different the rebuild is from the input.

Types:

- **Undercomplete:** the code is smaller than the input. The basic kind.
- **Deep:** several layers on each side.
- **Convolutional:** convolution layers for images, shrinking with strides and growing back with transposed convolutions.

## The example we will use

200 points in a plane, lying close to the line y = 0.5 x, with a little noise. The autoencoder squeezes each point's 2 numbers into a code of **1** number, then rebuilds 2 numbers. Both encoder and decoder are linear, with no activation.

## The equation, piece by piece

```
code = x . w_e
rebuilt = code * w_d
loss = average of |rebuilt - x|^2
```

## The derivation

Why a linear autoencoder learns PCA: the best one-number summary of points, for squared error, is their position along the direction of largest spread, and the best rebuild puts them back on that line. That is exactly the first principal component, see [Principal component analysis](../09-clustering-reduction-and-patterns/07-principal-component-analysis.md). With non-linear activations and more layers, autoencoders can learn curved summaries that PCA cannot.

## Walkthrough with numbers

### Training

The average squared error: **1.7696** at the start, **0.7408** after 10 steps, **0.0106** after 100 and 2000 steps.

### What it learned

The decoder's direction, made length 1: **0.89, 0.457**. The first principal direction: **0.89, 0.457**. The same.

The error of keeping only the first principal component: **0.0106**, exactly the autoencoder's error.

### One point

The input **0.329, 0.156** becomes the code **0.364**, and is rebuilt as **0.324, 0.166**: close, but pulled onto the line.

### Sizes

- A deep autoencoder 784-128-32-128-784 for 28 by 28 images: **209968** parameters, squeezing 784 numbers into 32, about **24.5** times smaller.
- A convolutional encoder with two stride-2 layers shrinks 28 by 28 to **14** then **7**.

## The code

```python
z = X @ we
R = np.outer(z, wd) - X
```

In Keras: an encoder and decoder built from `layers.Dense` or `layers.Conv2D` and `layers.Conv2DTranspose`, compiled with `loss="mse"` and trained with the input as both input and target: `model.fit(X, X)`. Not run here.

## What the sighted picture shows

A diagram shaped like an hourglass on its side: a wide layer on the left, narrowing to a small code in the middle, widening back to the right. For images, the input and the rebuilt picture side by side, the rebuilt one slightly blurrier.

## When it goes wrong

- **Code too large**, or a network too powerful: it can learn to copy without learning anything useful.
- **Blurry rebuilds** from squared error on images.
- **Codes are not organised** for generating new data. See [Variational autoencoder](04-variational-autoencoder.md).

## The most important line

```python
R = np.outer(z, wd) - X
```

Squeeze, rebuild, and measure what was lost.

## Mental model to keep

### As a picture

Describing a photo to a friend over the phone in only a few words, and the friend drawing it from your description. To do well, you learn to mention only what matters most.

### As a rule, without a picture

Encoder squeezes to a small code, decoder rebuilds, loss compares rebuild with input. Linear and one layer: the same as PCA. Deep and non-linear: curved summaries.

## If you get confused, explore it by touch

Put several coins roughly along a ruler laid at an angle. Describe each coin only by how far along the ruler it is. Rebuild by placing each coin exactly on the ruler at that distance: it lands close to where it was.

## Check yourself

1. An input of 100 numbers, a code of 10. How many times smaller is the code?
2. What does a linear autoencoder with a code of 1 learn?
3. Why must the code be smaller than the input?

### Answers

1. 10.
2. The direction of the first principal component.
3. Otherwise the network could simply copy the input and learn nothing.

## Try next

- [Denoising, sparse and contractive autoencoders](02-denoising-sparse-and-contractive-autoencoders.md)
