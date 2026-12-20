# Normalisation layers

- **Category**: Training deep networks well
- **Graphs used**: none. Values are given as small tables.
- **Prerequisites**: [Describing data with numbers](../00-foundations/14-describing-data-with-numbers.md), [Through batch norm, dropout and skip connections](../14-backpropagation/08-through-batch-norm-dropout-and-skip-connections.md)
- **Code file**: [03-normalisation-layers.py](../code/15-training-deep-networks-well/03-normalisation-layers.py)

## The idea in plain words

As values pass through many layers, their scale drifts: they shrink towards zero or grow huge. **Normalisation layers** rescale values to mean 0 and spread 1 at every layer, then let the network choose a scale and shift, gamma and beta.

They differ only in **which values are averaged together**:

- **Batch norm:** each channel, over all examples in the batch and all positions.
- **Layer norm:** each example, over all its channels and positions.
- **Instance norm:** each example and each channel separately, over positions.
- **Group norm:** each example, over groups of channels.
- **RMS norm:** like layer norm, but only divides by the root mean square, without subtracting the mean.

## The example we will use

A batch of **2 examples**, each with **2 channels**, each with **3 positions**:

- Example 1, channel 1: 1, 2, 3. Channel 2: 10, 20, 30.
- Example 2, channel 1: 4, 5, 6. Channel 2: 40, 50, 60.

## The equation, piece by piece

```
x hat = (x - mean) / square root of (variance + eps)
y = gamma * x hat + beta
RMS norm: y = gamma * x / square root of (mean of x^2 + eps)
```

## The derivation

Why normalisation helps training:

1. A layer's gradient depends on the size of its inputs. If an earlier layer's outputs grow or shrink, the later layer's best learning rate changes all the time.
2. Normalisation fixes the scale, so each layer sees steady inputs, whatever the layers before do.
3. This allows larger learning rates and less careful starting weights.
4. gamma and beta give back the freedom to choose any scale, if that is better.

## Walkthrough with numbers

### Batch norm, per channel

- Channel 1 uses 1, 2, 3, 4, 5, 6: mean **3.5**, variance **2.917**.
- Channel 2 uses 10 to 60: mean **35**, variance **291.667**.
- Example 1, channel 1 becomes **-1.464, -0.878 and -0.293**.

### Layer norm, per example

- Example 1 uses all six of its values: mean **11**, variance **114.667**.
- Example 2: mean **27.5**, variance **539.917**.
- Example 1 becomes **-0.934, -0.84, -0.747** for channel 1 and **-0.093, 0.84, 1.774** for channel 2.

Channel 1's small values all became negative: within this example, they are below average.

### Instance norm, per example and channel

Means: **2, 20, 5 and 50**. Example 1, channel 2 becomes **-1.225, 0, 1.225**. Each channel of each example is standardised alone, which removes contrast differences between images, useful in style transfer.

### Group norm

With one group of both channels, it is exactly layer norm: the check gives **True**. With one group per channel, it would be instance norm.

### RMS norm

For the values 3 and 4: the root mean square is **3.5355**, and the outputs are **0.8485 and 1.1314**. Layer norm would give **-1 and 1**. RMS norm keeps the sign pattern and skips the mean, which is cheaper; many large language models use it.

### Twelve layers, with and without

Weights set at half of the He size, so each ReLU layer shrinks the values. The spread after layers 1, 6 and 12:

- Without normalisation: **0.42209, 0.01379, 0.00018**. The signal fades away.
- With layer norm before each ReLU: **0.581, 0.586, 0.633**. Steady.

### Which one when

- Batch norm: convolutional networks with reasonable batch sizes.
- Layer norm and RMS norm: transformers and recurrent networks, and any time the batch is small or examples differ in length.
- Group norm: convolutional networks with small batches, such as in detection.
- Instance norm: style transfer.

## The code

```python
def norm(x, axes):
    m = x.mean(axis=axes, keepdims=True)
    v = x.var(axis=axes, keepdims=True)
    return (x - m) / np.sqrt(v + EPS), m, v
```

In PyTorch: `nn.BatchNorm2d`, `nn.LayerNorm`, `nn.InstanceNorm2d`, `nn.GroupNorm` and `nn.RMSNorm`. In Keras: `layers.BatchNormalization`, `layers.LayerNormalization` and `layers.GroupNormalization`.

## What the sighted picture shows

A block of cubes, with one side for examples, one for channels and one for positions. Each method is shown by shading the cubes that are averaged together: a slab through all examples for batch norm, a slab for one example for layer norm, a single row for instance norm.

## When it goes wrong

- **Batch norm with tiny batches.** The batch mean is noisy.
- **Batch norm in evaluation mode.** It must use the running averages saved during training, not the current batch.
- **Different behaviour between training and use** causes surprising drops in accuracy.
- **eps too small**, when a variance is near zero.

## The most important line

```python
m = x.mean(axis=axes, keepdims=True)
```

All normalisation layers are the same formula; only the axes change.

## Mental model to keep

### As a picture

Marking exams on a curve. Batch norm curves each question across the whole class. Layer norm curves each student across all their own answers. Instance norm curves each student's answers to each question separately.

### As a rule, without a picture

Subtract the mean, divide by the spread, then scale by gamma and shift by beta. Batch: per channel over the batch. Layer: per example. Instance: per example and channel. Group: per example and channel group. RMS: divide by the root mean square only.

## If you get confused, explore it by touch

Arrange 12 cards in a block: 2 rows for examples, each row split into 2 channels of 3 cards. Pick up the cards that batch norm averages, then those that layer norm averages, and compare the piles.

## Check yourself

1. Values 1, 2 and 3 after normalisation: what is the middle one?
2. What is the RMS of the values 1 and -1?
3. Why is layer norm preferred over batch norm in transformers?

### Answers

1. 0.
2. 1.
3. It works per example, so it does not depend on the batch size or on other sequences in the batch.

## Try next

- [Early stopping and checkpoints](04-early-stopping-and-checkpoints.md)
