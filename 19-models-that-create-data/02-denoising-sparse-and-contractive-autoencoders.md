# Denoising, sparse and contractive autoencoders

- **Category**: Models that create data
- **Graphs used**: none.
- **Prerequisites**: [Autoencoder](01-autoencoder.md), [L1, L2 and weight decay](../15-training-deep-networks-well/01-l1-l2-and-weight-decay.md)
- **Code file**: [02-denoising-sparse-and-contractive-autoencoders.py](../code/19-models-that-create-data/02-denoising-sparse-and-contractive-autoencoders.py)

## The idea in plain words

Three ways to stop an autoencoder from simply copying, each with its own loss:

- **Denoising:** add noise to the input, and train the network to rebuild the **clean** input. It must learn what real data looks like to remove the noise.
- **Sparse:** penalise the code for being active. Most code numbers must be near zero for any one input, so each learns a distinct feature.
- **Contractive:** penalise how much the code changes when the input changes slightly. Small wobbles in the input should not move the code.

## The example we will use

A clean input **1, 0, 1, 0** and a noisy version **0.8, 0.3, 1, 0**. An encoder from 4 inputs to 2 code numbers with sigmoid, with weights, row by row: 0.5, -0.2; 0.1, 0.4; 0.5, -0.2; -0.3, 0.1. The decoder uses the same weights turned around.

## The equation, piece by piece

```
denoising:   loss = |decode(encode(noisy)) - clean|^2
sparse (L1): loss = rebuild error + lambda * sum of |code|
sparse (KL): loss = rebuild error + sum over code units of KL(rho || average activation)
contractive: loss = rebuild error + lambda * sum of squares of the encoder's slope table
```

For a sigmoid encoder, the slope of code j with respect to input i is h_j (1 - h_j) times the weight from i to j.

## The derivation

The KL sparsity term: treat each code unit's average activation as the chance of a coin coming up 1. KL(rho || average) measures how far that chance is from the target rho, such as 0.05. It is 0 only when the average equals rho, and grows quickly as the unit becomes more active.

## Walkthrough with numbers

### Denoising

- Code from the noisy input: **0.7171, 0.4403**
- Rebuilt: **0.5672, 0.5616, 0.5672, 0.4573**
- Loss against the clean input: **0.8992**. A plain autoencoder would instead compare with the noisy input: **0.5191**.

Training with the first loss teaches the network to undo the noise.

### Sparse

The code from the clean input is **0.7311, 0.4013**.

- L1 penalty with lambda 0.1: **0.1132**
- KL penalty towards an average of 0.05: **1.3992**. Both units are far more active than 5 percent, so the penalty is large.

### Contractive

The encoder's slope table, row by row: **0.0983, 0.0197, 0.0983, -0.059** for code 1 and **-0.0481, 0.0961, -0.0481, 0.024** for code 2. The nudge test gives the same.

The penalty, the sum of squares: **0.03763**.

## The code

```python
def encode(v):
    return sigmoid(v @ W)


def decode(h):
    return sigmoid(h @ V)
```

In Keras: `layers.GaussianNoise(0.1)` before the encoder for denoising, and `activity_regularizer=keras.regularizers.l1(0.1)` on the code layer for sparsity. The contractive penalty is usually written by hand.

## What the sighted picture shows

Three rows of images: noisy inputs, their clean rebuilds, and the true clean images. For sparse autoencoders, a grid of small images showing what each code unit responds to, many of them like strokes or edges.

## When it goes wrong

- **Too much noise:** nothing left to recover.
- **Sparsity too strong:** codes become all zero.
- **Contractive penalty too strong:** the code ignores the input.

## The most important line

```python
J = (hc * (1 - hc))[:, None] * W.T
```

How much each code number moves when each input moves.

## Mental model to keep

### As a picture

A restorer cleaning old photos learns what faces really look like by removing scratches (denoising). A sparse code is a committee where only a few experts speak about any one photo. A contractive code is a steady hand that does not shake when the photo is slightly bumped.

### As a rule, without a picture

Denoising: noisy in, clean target. Sparse: L1 or KL on code activity. Contractive: penalise the encoder's slopes. All add to the rebuild loss.

## If you get confused, explore it by touch

Smudge a pencil drawing slightly, then redraw it clean from memory. The skill you use, knowing what the clean drawing should be, is what a denoising autoencoder learns.

## Check yourself

1. Code values 0.5, -0.2 and 0, lambda 0.1. What is the L1 penalty?
2. What does a denoising autoencoder compare its rebuild with?
3. Why penalise the encoder's slopes?

### Answers

1. 0.07.
2. The clean input.
3. So small changes in the input do not move the code much, giving a steadier code.

## Try next

- [Autoencoder for anomaly detection](03-autoencoder-for-anomaly-detection.md)
