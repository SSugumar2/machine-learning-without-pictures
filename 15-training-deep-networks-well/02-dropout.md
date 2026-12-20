# Dropout

- **Category**: Training deep networks well
- **Graphs used**: none.
- **Prerequisites**: [L1, L2 and weight decay](01-l1-l2-and-weight-decay.md)
- **Code file**: [02-dropout.py](../code/15-training-deep-networks-well/02-dropout.py)

## The idea in plain words

**Dropout** switches off a random share of neurons at every training step. Each step trains a different, thinner network. No neuron can rely on any particular other neuron being there, so the network learns more robust, spread-out patterns.

At prediction time, nothing is switched off. To keep the values the same size in both cases, **inverted dropout** divides the kept values by the keep chance during training. Then prediction needs no change.

## The example we will use

The shared network and data from [L1, L2 and weight decay](01-l1-l2-and-weight-decay.md), with dropout on both hidden rooms, keeping each neuron with chance **0.5**.

And four values by hand: **0.4, 1, 0 and 2**.

## The equation, piece by piece

```
training:   mask = 1 with chance keep, 0 otherwise
            out = value * mask / keep
prediction: out = value
```

On the way back, the same mask and division apply to the gradient. See [Through batch norm, dropout and skip connections](../14-backpropagation/08-through-batch-norm-dropout-and-skip-connections.md).

## The derivation

Why divide by keep:

1. A value v survives with chance keep and is then v / keep. Otherwise it is 0.
2. Its average is keep times v / keep + (1 - keep) times 0 = **v**.
3. So on average, training and prediction see values of the same size.

One way to view dropout: each step trains one of 2^128 thinned networks (one for each set of kept neurons), all sharing weights. Prediction with the full, scaled network is close to averaging all of them.

## Walkthrough with numbers

### By hand

With keep 0.5 and the mask 1, 0, 1, 1: **0.8, 0, 0 and 4**. The kept values are doubled.

Averaged over 100000 random masks: **0.4, 1, 0 and 2**, the original values.

The old style trained without dividing, and multiplied by keep at prediction instead: **0.2, 0.5, 0 and 1**. Same idea, more bookkeeping.

### Training

At steps 0, 2000, 4000 and 6000, the training loss, validation loss and validation accuracy.

Without dropout:

- 0.779, 0.803, 0.302
- 0.058, 0.501, 0.869
- 0.017, 0.689, 0.86
- **0.005, 0.827, 0.856**

With dropout, keep 0.5:

- 0.779, 0.803, 0.302
- 0.142, **0.338**, **0.888**
- 0.081, 0.555, 0.887
- **0.066, 0.693, 0.875**

Dropout keeps the training loss higher, and gives better validation accuracy at every check: 0.875 against 0.856 at the end. But its validation loss still rises after step 2000: dropout slows overfitting here, it does not stop it. On this data, L2 did better; dropout shines in larger networks with more data.

On average, **64** of the 128 hidden neurons are switched off at each step.

## The code

The dropout lines in `tinynet.py`:

```python
m = (rng.random(a.shape) < keep) / keep
a = a * m
```

In PyTorch: `nn.Dropout(p=0.5)`, where p is the chance to **drop**, not to keep. In Keras: `layers.Dropout(0.5)`, also the chance to drop. Both are switched off automatically in evaluation mode.

## What the sighted picture shows

A network diagram drawn several times, each copy with a different random half of the hidden circles crossed out and their wires removed.

## When it goes wrong

- **Forgetting evaluation mode.** Predictions stay random.
- **p and keep confused.** p = 0.2 in PyTorch keeps 80 percent.
- **Dropout with batch normalisation** in the same block can conflict.
- **Too much dropout** on a small network makes it underfit.

## The most important line

```python
m = (rng.random(a.shape) < keep) / keep
```

Random switches, and the survivors speak louder to make up for the silent ones.

## Mental model to keep

### As a picture

A football team that trains every day with a random half of its players missing. Nobody can rely on one star to do everything, so every player learns to cover several roles. On match day, the full team plays together.

### As a rule, without a picture

Training: drop each neuron with chance 1 - keep, divide the survivors by keep. Prediction: use everyone, unchanged. Gradients use the same mask.

## If you get confused, explore it by touch

Put four coins on a table for the four values. Toss each coin: on tails, remove it; on heads, put a second coin on top. Repeat many times and count: on average, each place holds one coin.

## Check yourself

1. A value of 3, kept, with keep 0.8. What does it become?
2. And a dropped value?
3. Why does inverted dropout need no change at prediction?

### Answers

1. 3.75.
2. 0.
3. The scaling during training already makes the average size match.

## Try next

- [Normalisation layers](03-normalisation-layers.md)
