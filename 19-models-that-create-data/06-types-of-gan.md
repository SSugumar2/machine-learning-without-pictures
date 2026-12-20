# Types of GAN

- **Category**: Models that create data
- **Graphs used**: none.
- **Prerequisites**: [GAN](05-gan.md), [Convolution](../16-convolutional-networks/02-convolution.md)
- **Code file**: [06-types-of-gan.py](../code/19-models-that-create-data/06-types-of-gan.py)

## The idea in plain words

The original GAN is hard to train. Many variants change its loss, its inputs or its layers:

- **DCGAN:** convolution layers. The generator grows a small picture into a large one with transposed convolutions.
- **WGAN:** the discriminator becomes a **critic** that gives a score, not a chance. Its loss is the gap between the average scores of real and fake. Training is steadier.
- **WGAN-GP:** keeps the critic's slope size near 1 with a **gradient penalty**, instead of clipping weights.
- **Conditional GAN:** both networks also get a label, so you can ask for "a 7".
- **CycleGAN:** translates between two kinds of picture, such as horses to zebras, without paired examples. A **cycle loss** requires that going there and back returns the original.
- **SRGAN:** makes a sharp high-resolution image from a small one, with a **perceptual loss** comparing features from a trained network instead of pixels.
- **StyleGAN:** injects a style at every layer with **AdaIN**, giving control over coarse and fine features.

## The example we will use

Small made-up numbers for each loss, one at a time.

## The equation, piece by piece

```
WGAN critic loss     = mean critic(fake) - mean critic(real)
WGAN generator loss  = - mean critic(fake)
gradient penalty     = lambda * mean of (slope size - 1)^2
cycle loss           = sum of |F(G(x)) - x|
perceptual loss      = mean of (features(real) - features(fake))^2
AdaIN(x)             = style scale * (x - mean x) / spread of x + style shift
```

## The derivation

Why WGAN's critic needs slopes of at most 1: the gap in average scores measures the **earth mover's distance** between the real and fake distributions, how much "probability earth" must be moved how far to turn one into the other, only if the critic never changes faster than distance. Weight clipping crudely enforces this. The gradient penalty does it more gently by pushing slope sizes towards 1.

## Walkthrough with numbers

### WGAN

Critic scores on real: **2, 1.5, 2.5**. On fake: **-1, 0, -0.5**.

- Critic loss: -0.5 - 2 = **-2.5**. The critic wants this as small as possible.
- Generator loss: **0.5**.
- Clipping weights 0.3, -0.05, 0.02, -0.4 to 0.01: **0.01, -0.01, 0.01, -0.01**.

### Gradient penalty

Slope sizes 1.3, 0.8 and 1, lambda 10: 10 times the average of 0.09, 0.04, 0 = **0.4333**.

### Conditional GAN

Noise of 100 numbers plus a one-hot label for 10 classes: the generator's input has **110** numbers.

### CycleGAN

G doubles, F multiplies by 0.45. From x = 0.2, 0.8: there and back gives **0.18, 0.72**. Cycle loss: **0.1**. A perfect F would halve, giving 0.

### DCGAN

The generator's picture sizes: **4, 8, 16, 32, 64**.

### SRGAN

Features of the real image 0.5, 1, 0.2 and of the generated one 0.4, 1.2, 0.2. Perceptual loss: **0.0167**.

### StyleGAN AdaIN

Content values 1, 3, 5, normalised: **-1.2247, 0, 1.2247**. With style scale 2 and shift 1: **-1.4495, 1, 3.4495**.

## The code

```python
critic_fake.mean() - critic_real.mean()
10 * ((grad_norms - 1) ** 2).mean()
np.abs(F(G(x)) - x).sum()
ys * norm + yb
```

## What the sighted picture shows

Rows of example images for each type: bedrooms from DCGAN, horse photos turned to zebras by CycleGAN, a blurry small photo next to its sharp SRGAN version, and StyleGAN faces sharing the coarse shape of one face and the colouring of another.

## When it goes wrong

- **Weight clipping** too tight or loose: a weak or unstable critic.
- **CycleGAN** can hide information in tiny details to pass the cycle test.
- **SRGAN** invents plausible details that were not in the real scene.

## The most important line

```python
critic_fake.mean() - critic_real.mean()
```

WGAN measures how far apart real and fake are, not just whether they can be told apart.

## Mental model to keep

### As a picture

The same forger-and-clerk game, with different rules: a clerk who scores quality instead of saying real or fake (WGAN), a customer who orders a specific note (conditional), a translator checked by translating back (CycleGAN).

### As a rule, without a picture

WGAN: score gap, slope at most 1, by clipping or penalty. Conditional: add the label. CycleGAN: there and back must return. SRGAN: compare features. StyleGAN: AdaIN at every layer.

## If you get confused, explore it by touch

Translate a short sentence into another language and back with a friend. If the sentence you get back is the one you started with, the cycle loss is zero.

## Check yourself

1. Critic scores real 1, 3 and fake 0, 2. What is the gap of the averages, real minus fake?
2. Slope size 1.5, lambda 10. What is the penalty for that one point?
3. What does the cycle loss check?

### Answers

1. 1.
2. 2.5.
3. That translating there and back gives the original.

## Try next

- [Diffusion models](07-diffusion-models.md)
