# Diffusion models

- **Category**: Models that create data
- **Graphs used**: none.
- **Prerequisites**: [Variational autoencoder](04-variational-autoencoder.md), [Probability distributions](../00-foundations/17-probability-distributions.md)
- **Code file**: [07-diffusion-models.py](../code/19-models-that-create-data/07-diffusion-models.py)

## The idea in plain words

A **diffusion model** learns to remove noise.

- **Forward process:** take real data and add a little noise, again and again over T steps, until it is pure noise. No learning here.
- **Reverse process:** a network learns to look at noisy data and guess the noise that was added. Starting from pure noise and removing the guessed noise step by step creates new data.

Image generators such as Stable Diffusion work this way.

## The example we will use

A single number x0 = 2 stands for the data. T = 1000 steps. The noise added at each step, **beta**, grows evenly from 0.0001 at step 1 to 0.02 at step 1000. The noise draw is eps = -0.5.

## The equation, piece by piece

```
alpha_t = 1 - beta_t
alpha bar_t = alpha_1 * alpha_2 * ... * alpha_t        how much of the original remains
x_t = sqrt(alpha bar_t) * x0 + sqrt(1 - alpha bar_t) * eps
training loss = (network's guess of eps - eps)^2
x0 estimate = (x_t - sqrt(1 - alpha bar_t) * guess) / sqrt(alpha bar_t)
```

## The derivation

Why x_t can be written in one jump:

1. One step: x_t = sqrt(alpha_t) x_(t-1) + sqrt(beta_t) times new noise.
2. Two steps: the two noise parts are independent bell curves, so their variances add: alpha_t beta_(t-1) + beta_t = 1 - alpha_t alpha_(t-1).
3. Continuing, after t steps the original is scaled by sqrt(alpha bar_t) and the total noise variance is 1 - alpha bar_t.

So the training can jump straight to any step t, without running the steps in between. The x0 estimate is the same equation solved for x0.

## Walkthrough with numbers

### The schedule

- Beta at steps 1, 500 and 1000: **0.0001, 0.01004, 0.02**
- Alpha bar at steps 1, 100, 500 and 1000: **0.9999, 0.897, 0.0786, 0.00004**

By step 1000, almost nothing of the original remains.

### Noising x0 = 2 with eps = -0.5

x at steps 1, 100, 500, 1000: **1.9949, 1.7338, 0.0807, -0.4873**. The value drifts from 2 to the noise value -0.5.

### Undoing it at step 500

- If the network guesses the noise exactly, -0.5, the estimate of x0 is **2**.
- If it guesses -0.4, the loss is **0.01** and the estimate is **1.6576**.

### Pure noise

Noising 100,000 copies of x0 = 2 to step 1000 gives mean **0.01** and spread **1**: a standard bell curve, with no trace of the 2. That is why generation can start from pure noise.

## The code

```python
xt = math.sqrt(abar[t - 1]) * x0 + math.sqrt(1 - abar[t - 1]) * eps
x0_est = (x500 - math.sqrt(1 - abar[t - 1]) * guess) / math.sqrt(abar[t - 1])
```

In practice, the noise-guessing network is a U-Net that also gets the step number, and for text-to-image models, the text. Not run here.

## What the sighted picture shows

A row of images, a clear photo on the left fading into grainy static on the right (forward). Below it, the reverse row: static slowly turning into a new, clear photo.

## When it goes wrong

- **Slow generation:** hundreds of network calls per sample. Faster samplers skip steps.
- **A poor noise schedule** destroys the data too fast or too slowly.
- **Small errors in early reverse steps** grow into strange details.

## The most important line

```python
xt = math.sqrt(abar[t - 1]) * x0 + math.sqrt(1 - abar[t - 1]) * eps
```

Any step's noisy version, in one jump: some original, some noise.

## Mental model to keep

### As a picture

A sculptor who learned by watching statues weather into rough stone. Given a rough block, he chips away what he believes is weathering, a little at a time, until a statue appears.

### As a rule, without a picture

Forward: x_t = sqrt(alpha bar) x0 + sqrt(1 - alpha bar) eps. Train: guess eps, squared error. Generate: start from noise, remove the guessed noise step by step.

## If you get confused, explore it by touch

Press a shape into clay, then smooth the surface a little at a time until it is flat. Now reverse: starting from flat clay, press a little at a time where you believe the shape was.

## Check yourself

1. Alpha bar 0.25, x0 4, eps 0. What is x_t?
2. What does the network learn to guess?
3. Why can generation start from pure noise?

### Answers

1. 0.5 times 4 = 2.
2. The noise that was added.
3. After enough steps, noised data is a standard bell curve whatever the original was.

## Try next

- [Boltzmann machines and normalizing flows](08-boltzmann-machines-and-normalizing-flows.md)
