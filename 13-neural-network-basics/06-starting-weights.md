# Starting weights

- **Category**: Neural network basics
- **Graphs used**: none.
- **Prerequisites**: [Multi-layer network: the forward pass](02-multi-layer-network-the-forward-pass.md), [Probability distributions](../00-foundations/17-probability-distributions.md)
- **Code file**: [06-starting-weights.py](../code/13-neural-network-basics/06-starting-weights.py)

## The idea in plain words

Before training, every weight needs a starting value. The choice matters more than it seems:

- **All zeros**, or all equal: every neuron in a room computes the same thing and gets the same update. They stay identical forever, and the room behaves like one neuron.
- **Random, but too large:** sums grow layer after layer. S-shaped activations saturate, and ReLU values explode.
- **Random, but too small:** values shrink layer after layer towards zero.
- **Just right:** scale the random weights by the number of wires coming in, so the spread of values stays about the same from layer to layer.

The common rules:

- **Xavier**, also called Glorot: for tanh and sigmoid.
- **He**, also called Kaiming: for ReLU.
- **Orthogonal:** a random rotation, which keeps lengths exactly.

## The example we will use

Stacks of 10 layers with 256 neurons each, fed with 1000 random examples. We watch the spread, the standard deviation, of the values after layers 1, 5 and 10.

## The equation, piece by piece

```
Xavier: standard deviation = square root of (2 / (n_in + n_out))
        or uniform between plus and minus square root of (6 / (n_in + n_out))
He:     standard deviation = square root of (2 / n_in)
```

## The derivation

Why scale by the number of inputs:

1. A neuron's sum is w1 x1 + w2 x2 + ... over n_in inputs.
2. If the weights and inputs are independent with mean 0, the variance of the sum is n_in times var(w) times var(x).
3. To keep the variance the same from layer to layer, set var(w) = 1 / n_in.
4. **ReLU** sets half of its inputs to zero, which halves the variance. To make up for it, double: var(w) = **2 / n_in**. That is He.
5. **Xavier** balances the forward pass and the backward pass by averaging n_in and n_out: var(w) = 2 / (n_in + n_out).

## Walkthrough with numbers

### All zeros

With all weights 0, the hidden values are **0, 0** and the output is 0. The gradients of every weight are **0**: nothing ever changes.

With all weights 0.5, the gradient rows for the two hidden neurons are **identical**: -0.0086 and -0.0171 for both. They move together forever.

### Ten tanh layers

The spread after layers 1, 5 and 10:

- **Standard deviation 1:** 0.97, 0.97, 0.97. It looks steady, but **0.86** of the values are beyond 0.99, at the flat ends, and the average slope is only **0.052**. Saturated.
- **Standard deviation 0.01:** **0.1563, 0.0001, 0**. The signal dies.
- **Xavier:** **0.63, 0.32, 0.23**. It shrinks slowly, which is acceptable.

### Ten ReLU layers

- **Xavier:** **0.581, 0.143, 0.029**. ReLU's halving makes it fade.
- **He:** **0.83, 0.75, 0.68**. Much steadier.

### The numbers

For 256 inputs and 256 outputs:

- Xavier standard deviation: **0.0625**; uniform limit **0.1083**.
- He standard deviation: **0.0884**.

### Orthogonal

A random orthogonal 4 by 4 table, made by the QR method: Q^T Q is the identity, and a vector's length, **2.1**, is unchanged after multiplying. Lengths are kept exactly, which helps very deep and recurrent networks.

## The code

```python
def depth_spread(std_fn, act, layers=10, n=256):
    a = rng.normal(size=(1000, n))
    out = []
    for _ in range(layers):
        Wl = rng.normal(0, std_fn(n), size=(n, n))
        a = act(a @ Wl)
        out.append(float(a.std()))
    return out
```

In Keras: `kernel_initializer="glorot_uniform"` (the default), `"he_normal"` and `"orthogonal"`. In PyTorch: `nn.init.xavier_uniform_`, `nn.init.kaiming_normal_` and `nn.init.orthogonal_`. PyTorch's default for `nn.Linear` is a uniform rule close to He's for Leaky ReLU.

## What the sighted picture shows

A row of histograms, one per layer, showing the spread of values. With a good start, every histogram has the same width. With a bad one, they shrink into a spike at zero or pile up at the edges of -1 and 1.

## When it goes wrong

- **Zeros or constants.** Neurons cannot become different. (Biases can start at 0; it is the weights that need randomness.)
- **Wrong rule for the activation.** Xavier with deep ReLU stacks shrinks the signal.
- **Very deep networks** still drift; normalisation layers and skip connections help.

## The most important line

```python
Wl = rng.normal(0, std_fn(n), size=(n, n))
```

The spread of the starting weights is chosen from the number of wires coming in.

## Mental model to keep

### As a picture

A chain of loudspeakers, each one feeding the next. If each speaker is set too loud, the sound distorts into a roar; too quiet, and it fades to silence. The right volume keeps the sound the same level at the end of the chain. And if all speakers were identical copies, playing the same notes, the chain would carry only one tune.

### As a rule, without a picture

Never all equal. Variance of weights about 1 / n_in. Xavier: 2 / (n_in + n_out) for tanh and sigmoid. He: 2 / n_in for ReLU. Orthogonal keeps lengths.

## If you get confused, explore it by touch

Pass a handful of beads through a row of cups, where each cup either doubles or halves what it receives. With every cup doubling, after ten cups you have a mountain; halving, you have nothing. Only a balance keeps the handful the same size.

## Check yourself

1. What is the He standard deviation for 100 inputs?
2. What is the Xavier standard deviation for 100 inputs and 50 outputs?
3. Why do equal starting weights fail?

### Answers

1. Square root of 0.02 = 0.141.
2. Square root of 2 / 150 = 0.115.
3. All neurons in a room get the same updates and stay identical.

## Try next

- [Building networks in code](07-building-networks-in-code.md)
