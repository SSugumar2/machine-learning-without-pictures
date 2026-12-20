# Variational autoencoder

- **Category**: Models that create data
- **Graphs used**: none.
- **Prerequisites**: [Autoencoder](01-autoencoder.md), [Losses between distributions](../03-loss-and-cost-functions/09-losses-between-distributions.md), [Probability distributions](../00-foundations/17-probability-distributions.md)
- **Code file**: [04-variational-autoencoder.py](../code/19-models-that-create-data/04-variational-autoencoder.py)

## The idea in plain words

A plain autoencoder's codes are scattered anywhere; a random code usually decodes to nonsense. A **variational autoencoder**, VAE, makes the codes **organised**, so that any code drawn from a standard bell curve decodes to something realistic. Then it can **create new data**.

Two changes:

1. The encoder outputs a **mean** and a **spread** for each code number, not a single value. The code is drawn from that bell curve.
2. The loss adds a **KL penalty** that pulls each of those bell curves towards the standard one, mean 0 and spread 1.

To train through the random draw, the **sampling trick** (also called the reparameterisation trick) writes the code as z = mean + spread times eps, with eps random. The randomness is outside, so gradients flow to the mean and spread.

## The example we will use

For one input, the encoder says: mean **0.8**, log variance **ln 0.25 = -1.3863**, so spread **0.5**.

## The equation, piece by piece

```
z = mean + spread * eps,      eps from a standard normal
loss = rebuild error + KL( N(mean, spread^2) || N(0, 1) )
KL = 0.5 * (mean^2 + spread^2 - 1 - ln(spread^2))
```

## The derivation

The KL between two bell curves:

1. KL(q || p) is the average, under q, of ln q(z) - ln p(z).
2. For q with mean m and spread s, and p the standard normal: ln q(z) = -0.5 ln(2 pi s^2) - (z - m)^2 / (2 s^2), and ln p(z) = -0.5 ln(2 pi) - z^2 / 2.
3. Under q, the average of (z - m)^2 is s^2, and the average of z^2 is s^2 + m^2.
4. So KL = -0.5 ln s^2 - 0.5 + 0.5 (s^2 + m^2) = **0.5 (m^2 + s^2 - 1 - ln s^2)**.

It is 0 only when m = 0 and s = 1.

Why the sampling trick works: z = m + s times eps has slope 1 with respect to m and slope eps with respect to s. The random eps is just a number fed in, like an input.

## Walkthrough with numbers

### Sampling

With eps = 0.5, -1.2 and 0: z = **1.05, 0.2 and 0.8**.

### The KL

0.5 times (0.64 + 0.25 - 1 + 1.3863) = **0.6381**. Integrating numerically gives **0.6381** too.

- Mean 0, spread 1: **0**
- Mean 2, spread 1: **2**

### The total loss

The input 1, 0, 1 rebuilt as 0.9, 0.2, 0.7 has a squared error of **0.14**. Total: **0.7781**.

### Making new data

After training, draw z from the standard normal, ignore the encoder, and decode. Because every code's bell curve was pulled towards the standard one, decoded random codes look like real data.

## The code

```python
import math


def kl(m, s):
    return 0.5 * (m * m + s * s - 1 - math.log(s * s))
```

In Keras or PyTorch, the encoder has two outputs, the mean and the log variance; a small layer computes z = mean + exp(0.5 logvar) times eps; and the KL is added to the loss. Not run here.

## What the sighted picture shows

A grid of generated faces or digits, where moving across the grid changes the code smoothly, so the images morph gradually from one to another: the organised code space.

## When it goes wrong

- **Blurry outputs**, from the averaging in the loss.
- **Posterior collapse:** with a powerful decoder, the KL wins, codes carry nothing, and the decoder ignores them.
- **Balancing** rebuild and KL: a weight beta on the KL, as in beta-VAE, trades sharpness against organisation.

## The most important line

```python
return 0.5 * (m * m + s * s - 1 - math.log(s * s))
```

How far a code's bell curve is from the standard one.

## Mental model to keep

### As a picture

A library where every book has a fuzzy shelf area rather than an exact spot, and every area is gently pushed towards the centre of the room. Soon the whole room is filled with books, with no gaps, so a randomly chosen spot always holds something sensible.

### As a rule, without a picture

Encoder gives mean and spread. z = mean + spread times eps. Loss = rebuild + 0.5 (m^2 + s^2 - 1 - ln s^2). Generate by decoding z from a standard normal.

## If you get confused, explore it by touch

Drop a handful of beads on a table, one handful per input, each centred on its own spot. Push every handful gently towards the middle. The beads fill the space between, so any spot in the middle has beads from some input.

## Check yourself

1. KL for mean 1 and spread 1?
2. Mean 2, spread 1.5, eps 2. What is z?
3. Why is the KL term needed?

### Answers

1. 0.5.
2. 2 + 3 = 5.
3. It organises the codes around the standard normal, so random codes decode to realistic data.

## Try next

- [GAN](05-gan.md)
