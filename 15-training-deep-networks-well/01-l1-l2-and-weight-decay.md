# L1, L2 and weight decay

- **Category**: Training deep networks well
- **Graphs used**: none. Training progress is given as lists.
- **Prerequisites**: [Ridge regression (L2)](../06-regression-models/05-ridge-regression-l2.md), [Lasso regression (L1)](../06-regression-models/06-lasso-regression-l1.md), [Adam](../05-gradient-descent-and-optimisers/08-adam.md)
- **Code file**: [01-l1-l2-and-weight-decay.py](../code/15-training-deep-networks-well/01-l1-l2-and-weight-decay.py)

## The idea in plain words

A large network with little data can learn the training examples by heart, noise included. **Penalties on the weights** make large weights expensive, so the network prefers simpler patterns.

- **L2:** add lambda times the sum of squared weights to the loss. Every weight is pulled towards zero in proportion to its size.
- **L1:** add lambda times the sum of absolute weights. Every weight is pulled towards zero by the same amount, so small ones become exactly zero.
- **Weight decay:** shrink every weight a little at every step, directly in the update. With plain gradient descent it is the same as L2. With Adam it is not, which is why **AdamW** exists.

## The example we will use

All files in this category use the **same small network and data**, shared in the code file `tinynet.py`:

- **Data:** points in a square, labelled by whether they lie above a wavy border. **60 training points**, with **15 percent** of their labels flipped on purpose to act as noise. **1000 validation points**, with correct labels.
- **Network:** 2 inputs, two hidden rooms of 64 ReLU neurons, and one sigmoid output: **4417** parameters, far more than 60 points need.
- **Training:** plain gradient descent on all 60 points, learning rate 0.2, 6000 steps.

## The equation, piece by piece

```
L2 loss:  loss + lambda * sum of w^2 / 2     update: w = w - rate * (gradient + lambda * w)
L1 loss:  loss + lambda * sum of |w|         update: w = w - rate * (gradient + lambda * sign(w))
decay:                                       update: w = w - rate * gradient - rate * lambda * w
```

## The derivation

Why L2 and weight decay are the same with plain descent: the L2 update, w - rate (gradient + lambda w), multiplied out, is w - rate times gradient - rate times lambda times w. That is exactly the decay update.

Why they differ with Adam: Adam divides the whole gradient by a running estimate of its size. With L2, the lambda w part is divided too, so weights with large gradients are barely decayed. AdamW keeps the decay outside the division, so every weight decays by the same share.

Why L1 makes exact zeros: its pull, lambda times the sign, does not weaken as the weight shrinks. A weight with little use is pushed all the way to zero. L2's pull, lambda times w, fades as w gets small, so weights shrink but rarely reach zero.

## Walkthrough with numbers

### One weight by hand

A weight of 0.8, gradient 0.1, rate 0.1, lambda 0.5:

- Plain: **0.79**
- L2: 0.8 - 0.1 times (0.1 + 0.4) = **0.75**
- L1: 0.8 - 0.1 times (0.1 + 0.5) = **0.74**

A small weight of 0.02 with no gradient, after 5 steps:

- L2: **0.01548**. Shrinking, but never zero.
- L1: **0**. Gone. (Libraries stop L1 at zero rather than letting it cross over.)

### Training, no penalty

At steps 0, 2000, 4000 and 6000, the training loss, validation loss and validation accuracy:

- Step 0: 0.779, 0.803, 0.302
- Step 2000: 0.058, **0.501**, 0.869
- Step 4000: 0.017, 0.689, 0.86
- Step 6000: **0.005**, **0.827**, 0.856

The training loss keeps falling towards zero, and the training accuracy reaches **1.0**: even the flipped, wrong labels are learned. The validation loss rises after step 2000. Overfitting.

### With L2, lambda 0.01

- Step 2000: 0.257, **0.29**, 0.87
- Step 4000: 0.255, 0.284, 0.871
- Step 6000: 0.253, **0.278**, **0.877**

The training loss stays higher, at 0.253, because the network no longer memorises the noise. The validation loss falls to **0.278**, a third of the unpenalised 0.827, and the accuracy is the best, 0.877. The training accuracy stays at **0.92**: it refuses to fit the flipped labels.

### With L1, lambda 0.0005

- Step 6000: 0.033, **0.543**, 0.858

Better than none, not as good as L2 here.

### Weight decay 0.01

The final validation loss is **0.278422**, against **0.27845** for L2: the same, apart from tiny rounding differences in the order of the arithmetic.

### What the weights look like

Average size of a weight, and the share below 0.01:

- No penalty: **0.211** and **0.03**
- L2: **0.024** and **0.685**
- L1: **0.042** and **0.908**

L1 left 91 percent of the weights almost at zero: a sparse network.

### Adam against AdamW, one step

A weight of 2, a tiny gradient of 0.001, lambda 0.1, rate 0.01:

- Adam with L2 in the gradient: **1.99**. Adam's division turns the whole gradient, penalty included, into a step of about the rate.
- AdamW: **1.988**: the normal Adam step plus a separate decay of 0.01 times 0.1 times 2 = 0.002.

## The code

```python
def l2_step(w, g, rate, lam):
    return w - rate * (g + lam * w)


def l1_step(w, g, rate, lam):
    return w - rate * (g + lam * np.sign(w))
```

The training runs use `train` from `tinynet.py`, with `l2=0.01`, `l1=0.0005` or `decay=0.01`. In PyTorch: `torch.optim.SGD(params, weight_decay=0.01)` or `torch.optim.AdamW(params, weight_decay=0.01)`. In Keras: `kernel_regularizer=keras.regularizers.l2(0.01)` on a layer, or `keras.optimizers.AdamW`.

## What the sighted picture shows

Two loss curves against training steps. Without a penalty, the training curve dives towards zero while the validation curve first dips, then climbs. With L2, both curves level off close together.

## When it goes wrong

- **Lambda too large.** The network underfits: both losses stay high.
- **L2 with Adam** does less than expected. Use AdamW.
- **Penalising biases and normalisation scales.** Usually only weights are decayed.
- **Comparing lambdas across libraries.** Some put a half in the L2 term, some do not.

## The most important line

```python
return w - rate * (g + lam * w)
```

Every step, a weight gives back a fixed share of itself.

## Mental model to keep

### As a picture

A tax on wealth. L2 is a percentage tax: the rich pay a lot, the poor pay little and are never quite wiped out. L1 is a flat fee: everyone pays the same amount, so those with little are soon left with nothing.

### As a rule, without a picture

L2: pull proportional to the weight. L1: constant pull, makes zeros. Decay: shrink in the update; equal to L2 with plain descent, better than L2 with Adam (AdamW). Choose lambda on validation data.

## If you get confused, explore it by touch

Put a pile of 20 coins and a pile of 2 coins on a table. L2: take away a tenth of each pile each round. L1: take away one coin from each pile each round. Feel which piles disappear first.

## Check yourself

1. A weight of 1, gradient 0.2, rate 0.1, L2 lambda 0.1. What is the new weight?
2. The same with L1 lambda 0.1?
3. Why does AdamW exist?

### Answers

1. 1 - 0.1 times 0.3 = 0.97.
2. Also 0.97, because the weight is 1, so lambda w and lambda sign(w) are equal.
3. Adam divides an L2 term by the gradient size, weakening it; AdamW applies the decay separately.

## Try next

- [Dropout](02-dropout.md)
