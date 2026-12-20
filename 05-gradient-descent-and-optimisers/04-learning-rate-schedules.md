# Learning rate schedules

- **Category**: Gradient descent and optimisers
- **Graphs used**: one for each schedule. x is the epoch, and y is the learning rate.
- **Prerequisites**: [The learning rate](03-the-learning-rate.md), [Gradient descent by amount of data](02-gradient-descent-by-amount-of-data.md)
- **Code file**: [04-learning-rate-schedules.py](../code/05-gradient-descent-and-optimisers/04-learning-rate-schedules.py)

## The idea in plain words

At the beginning you are far from the goal, and large steps are good. Near the goal, large steps only make you jump around it. So why keep one rate for the whole training?

A schedule **changes the learning rate while the model trains**, according to a plan. Most large models use one.

## The example we will use

Training for 100 epochs, with a starting rate of 0.1. At the end we use the four examples of the previous walkthrough to see whether it helps.

## The equation, piece by piece

### Step decay

```
rate = start * 0.1^(number of finished blocks of 30 epochs)
```

Keep the rate for a while, and then cut it sharply.

### Exponential decay

```
rate = start * 0.95^epoch
```

Lose 5 percent in every epoch.

### Inverse decay

```
rate = start / (1 + 0.1 * epoch)
```

Quick at first, then more and more slowly.

### Cosine decay

```
rate = 0.5 * start * (1 + cos(pi * epoch / total))
```

**Read aloud:** "half of the starting rate, times one plus the cosine of pi times the epoch over the total number of epochs."

### Warm-up

```
rate = start * (epoch + 1) / 5, during the first 5 epochs
```

This one goes **up**. At the very beginning the weights are random and the gradients are wild. So begin gently.

### Triangle, also called cyclical

The rate rises from a low value to a high one and falls back, again and again.

### Reduce on plateau

There is no fixed plan. Watch the cost on new data. If it has not improved for some epochs, cut the rate.

## The graph, step by step

How to read this table: each row is one schedule, and the columns give the rate at five moments of the training. The first row says: exponential decay begins at 0.1, and after 25 epochs the rate is 0.0277.

| schedule | epoch 0 | 25 | 50 | 75 | 100 |
|---|---|---|---|---|---|
| exponential | 0.1 | 0.0277 | 0.0077 | 0.0021 | 0.0006 |
| inverse | 0.1 | 0.0286 | 0.0167 | 0.0118 | 0.0091 |
| cosine | 0.1 | 0.0854 | 0.05 | 0.0146 | 0 |

The shapes:

- **Exponential**: a curve that falls quickly and then levels off near 0.
- **Inverse**: similar, but it stays higher at the end.
- **Cosine**: almost level at first, steepest in the middle, and almost level again at the end. An S shape that goes down.
- **Step**: a staircase going down. 0.1 until epoch 29, then 0.01 until epoch 59, then 0.001.
- **Warm-up**: 0.02, 0.04, 0.06, 0.08, 0.1, and from there another schedule takes over.
- **Triangle**, from 0.01 to 0.1, with 10 epochs for each side: 0.01 at epoch 0, 0.055 at 5, 0.1 at 10, 0.055 at 15, 0.01 at 20. Then it begins again.

**One-cycle** is a single triangle over the whole training, with a last part that goes far below the starting value.

## The derivation

Where does the cosine formula come from?

1. We want a smooth way from `start` down to 0, with level ends.
2. The cosine does this between 0 and pi. It begins at 1 and ends at -1, and it is level at both ends.
3. Add 1: now it goes from 2 to 0.
4. Multiply by one half: from 1 to 0.
5. Multiply by `start`: from `start` to 0.
6. Let the angle grow from 0 to pi during the training: `pi * epoch / total`.
7. Together: **`0.5 * start * (1 + cos(pi * epoch / total))`**.

In the middle the angle is pi / 2, with cosine 0, so the rate is exactly half of the start: 0.05.

## Walkthrough with numbers

### Does it really help?

In the previous walkthrough, stochastic gradient descent with the constant rate 0.02 never came to rest. The best weight was 1.933, and w kept moving between 1.827 and 2.009.

Now use inverse decay, starting from the same 0.02:

- after 100 epochs: between **1.925 and 1.938**
- after 1000 epochs: between **1.932 and 1.934**

The noise is still there, but the steps that carry it become smaller, so w settles.

### Reduce on plateau, step by step

Patience is 2 epochs, and the factor is 0.5. The costs on new data are 0.9, 0.7, 0.6, 0.61, 0.6, 0.5, 0.52.

1. 0.9, 0.7 and 0.6: each is the best so far. The rate stays at 0.1.
2. 0.61: no improvement. We have waited 1.
3. 0.6: equal to the best, but not better. We have waited 2. **Cut the rate to 0.05**, and begin counting again.
4. 0.5: a new best. The smaller rate helped.
5. 0.52: waited 1.

### Which one to choose

- No idea: **warm-up and then cosine**. It has only a few settings and works in many cases.
- You do not know how long the training will be: reduce on plateau.
- You repeat a well-known experiment: use the schedule of that paper.

## The code

```python
import math


def step_decay(epoch):
    return START * 0.1 ** (epoch // 30)


def exponential_decay(epoch):
    return START * 0.95 ** epoch


def inverse_decay(epoch):
    return START / (1 + 0.1 * epoch)


def cosine_decay(epoch):
    return 0.5 * START * (1 + math.cos(math.pi * epoch / EPOCHS))


def warm_up(epoch, warm=5):
    if epoch < warm:
        return START * (epoch + 1) / warm
    return START


def triangle(epoch, low=0.01, high=0.1, half=10):
    place = epoch % (2 * half)
    share = place / half if place <= half else 2 - place / half
    return low + (high - low) * share
```

In the code file, `START` is 0.1 and `EPOCHS` is 100. PyTorch has these schedules in `torch.optim.lr_scheduler`, and Keras in `keras.optimizers.schedules`.

## What the sighted picture shows

Simple lines with the epochs on the x axis: a staircase, a slide, a gentle S going down, or the teeth of a saw. Often the cost is drawn below on the same x axis. At the moment when the staircase goes down, the cost often drops suddenly too.

## When it goes wrong

- **The rate falls too early.** The model freezes before it has reached a good place. The cost looks calm, but it is a calm in the wrong place.
- **Step and epoch are mixed up.** Some schedules must be moved on after every batch, and others after every epoch. With 1000 batches in an epoch, a mistake here makes the rate fall 1000 times too quickly.
- **The total is wrong.** Cosine needs to know the length of the training. If you train longer, some libraries let the rate rise again.

## The most important line

```python
return 0.5 * START * (1 + math.cos(math.pi * epoch / EPOCHS))
```

It starts gently, it ends gently, and there is nothing to choose except the start and the length.

## Mental model to keep

### As a picture

Think of a bus arriving at its stop. It drives fast on the open road, slows down near the stop, and creeps over the last metre. A warm-up is the same at the other end: the driver does not press the pedal to the floor while the passengers are still finding their seats.

### As a rule, without a picture

Begin gently, then move boldly, then make the steps smaller. Noise never disappears, but small steps carry little of it.

## If you get confused, explore it by touch

Thread a needle. First your hand moves quickly towards it, then slowly, and at the end only by a hair. You use a schedule without thinking.

## Check yourself

1. Step decay, start 0.1, times 0.1 after every 30 epochs. What is the rate at epoch 65?
2. What is the cosine rate exactly in the middle?
3. Why is a warm-up useful?

### Answers

1. Two blocks are finished: 0.1 times 0.01 = 0.001.
2. Half of the start.
3. The weights are still random, and the first gradients are wild. Small steps prevent damage.

## Try next

- [Momentum](05-momentum.md)
