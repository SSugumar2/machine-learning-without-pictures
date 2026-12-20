# GAN

- **Category**: Models that create data
- **Graphs used**: none.
- **Prerequisites**: [Cross-entropy](../03-loss-and-cost-functions/05-binary-cross-entropy.md), [Variational autoencoder](04-variational-autoencoder.md)
- **Code file**: [05-gan.py](../code/19-models-that-create-data/05-gan.py)

## The idea in plain words

A **generative adversarial network**, GAN, is two networks playing a game:

- The **generator** G takes random noise and makes fake data.
- The **discriminator** D looks at data and gives the chance that it is real.

D is trained to tell real from fake. G is trained to fool D. As each gets better, the fakes become more realistic. At the end of a perfect game, D can do no better than guess: 0.5 for everything.

## The example we will use

Real data are numbers close to 4. A discriminator D(x) = sigmoid(x - 2), so it says "real" for numbers above 2.

- Three real numbers: **3.5, 4 and 4.5**
- Three fakes from the generator: **0.5, 1 and 1.5**

## Act it out (optional)

Two people. One forges banknotes; the other is a bank clerk. The clerk learns to spot fakes; the forger studies what gave him away and improves. After many rounds the forgeries are so good that the clerk can only guess.

## The equation, piece by piece

```
discriminator loss = - average of ln D(real) - average of ln(1 - D(fake))
generator loss (original)        = average of ln(1 - D(fake))      to be made smaller
generator loss (non-saturating)  = - average of ln D(fake)          used in practice
the game:  min over G, max over D of  E[ln D(real)] + E[ln(1 - D(G(z)))]
```

The discriminator loss is binary cross-entropy with real labelled 1 and fake labelled 0.

## The derivation

### The best discriminator

Fix G. At a point x, real data has density p_r and fake has p_g. D(x) = d should make p_r ln d + p_g ln(1 - d) as large as possible.

1. The slope with respect to d: p_r / d - p_g / (1 - d).
2. Set it to 0: p_r (1 - d) = p_g d.
3. So **d = p_r / (p_r + p_g)**.

If p_g equals p_r everywhere, d = 0.5 everywhere, and the game's value is 2 ln 0.5.

### Why the non-saturating loss

Early on, D easily spots fakes, so D(fake) is near 0. The original generator loss ln(1 - D) has slope -1 / (1 - D) with respect to D: about -1.1 at D = 0.1, so a weak push. The non-saturating loss -ln D has slope -1 / D: -10 at D = 0.1, a strong push exactly when the generator is worst.

## Walkthrough with numbers

### The discriminator's view

- D on the real numbers: **0.8176, 0.8808, 0.9241**
- D on the fakes: **0.1824, 0.2689, 0.3775**

### Losses

- Discriminator loss: **0.4653**
- Generator loss, original: **-0.3296**
- Generator loss, non-saturating: **1.3296**

### Slopes at D = 0.1

Original: **-1.111**. Non-saturating: **-10**.

### The best discriminator

Real density 0.3 and fake density 0.1 at some point: best D = **0.75**. At the end of a perfect game, D = 0.5 everywhere and the game value is **-1.3863**.

### A tiny GAN, and what went wrong

A generator x = a z + b, with z random, tries to copy real data with mean 4 and spread 0.5. The discriminator uses x and x squared. After 4000 rounds the generator's samples have mean **4.1** but spread **0**.

The generator found one value that fools the discriminator and sends every sample there. That is **mode collapse**, in its simplest form: the fakes are realistic one at a time, but they are all the same. The real data's variety is lost.

## The code

```python
d_loss = float(-(np.log(d_real).mean() + np.log(1 - d_fake).mean()))
g_loss_ns = float(-np.log(d_fake).mean())
```

In PyTorch, each training step updates D with BCE loss on a real batch labelled 1 and a fake batch labelled 0, then updates G with BCE loss on a fake batch labelled 1, which is the non-saturating loss. Not run here.

## What the sighted picture shows

A grid of generated faces getting sharper over training. A plot of the two losses wobbling against each other rather than falling steadily.

## When it goes wrong

- **Mode collapse:** all fakes look alike, as in the tiny GAN above.
- **Unstable training:** the losses swing and do not settle; one player overpowers the other.
- **Vanishing push** for the generator when D is too good, eased by the non-saturating loss.
- **No good measure of progress**: the loss values do not say how realistic the fakes are.

## The most important line

```python
g_loss_ns = float(-np.log(d_fake).mean())
```

The generator wants the discriminator to call its fakes real.

## Mental model to keep

### As a picture

The forger and the bank clerk, each forcing the other to improve, until the clerk can only flip a coin.

### As a rule, without a picture

D: cross-entropy, real 1, fake 0. G: minus ln D(fake). Best D = p_r / (p_r + p_g). The end of the game: D = 0.5 everywhere. Watch for mode collapse.

## If you get confused, explore it by touch

One person draws a shape behind a screen, another guesses whether it was traced from a real coin or drawn freehand. Swap roles. The drawer improves by learning which freehand shapes got caught.

## Check yourself

1. Real density 0.6 and fake density 0.2. What is the best D?
2. D(fake) = 0.5. What is the non-saturating generator loss for that one fake?
3. What is mode collapse?

### Answers

1. 0.75.
2. -ln 0.5 = 0.693.
3. The generator makes only one kind of output that fools the discriminator, losing the variety of the real data.

## Try next

- [Types of GAN](06-types-of-gan.md)
