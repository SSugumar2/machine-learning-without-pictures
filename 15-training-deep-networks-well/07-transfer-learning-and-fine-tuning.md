# Transfer learning and fine-tuning

- **Category**: Training deep networks well
- **Graphs used**: none.
- **Prerequisites**: [Building networks in code](../13-neural-network-basics/07-building-networks-in-code.md), [Output activations](../13-neural-network-basics/05-output-activations.md)
- **Code file**: [07-transfer-learning-and-fine-tuning.py](../code/15-training-deep-networks-well/07-transfer-learning-and-fine-tuning.py)

## The idea in plain words

Training a network from nothing needs a lot of data. **Transfer learning** starts instead from a network already trained on a large, related task, and adapts it to a new task with little data.

- **Feature extraction:** keep, or **freeze**, the early layers, which learned general patterns, and train only the last layer.
- **Fine-tuning:** train all layers, with a **small learning rate**, so the useful knowledge is adjusted rather than destroyed.

A related idea, **knowledge distillation**, trains a small **student** network to copy a large **teacher** network's softened outputs, not just the true labels.

## The example we will use

- **Task A:** the wavy border, with **2000** training points.
- **Task B:** the same kind of border, moved up by 0.2, with only **6** training points.

The shared network: 2, 64, 64, 1.

For distillation, a teacher's scores for three classes: **3, 1 and 0.2**, and a student's: **2, 1.5 and 0.1**.

## The equation, piece by piece

### Freezing

```
for the frozen layers: do not update the weights
```

### Distillation

```
soft targets   = softmax(teacher scores / T)
student loss   = alpha * T^2 * KL(soft targets || softmax(student scores / T))
               + (1 - alpha) * cross-entropy with the true label
```

- **T**, the temperature, above 1, softens the chances so that the student also learns which wrong answers the teacher found plausible.
- **T squared** keeps the size of the gradients comparable as T changes.

## The derivation

Why freezing can help with very little data: with 6 points and 4417 parameters, training everything can easily overfit. Freezing the first two layers leaves only **65** parameters to learn, the last layer, and keeps the general patterns learned from 2000 points.

Why soft targets help: the hard label says only "class 1". The teacher's soft chances also say "class 2 is a closer second than class 3". This extra information per example lets the student learn more from the same data.

## Walkthrough with numbers

### Task A

After training on 2000 points, task A's validation accuracy is **0.994**.

### Task B, with 6 points

Validation accuracy on task B:

- **From scratch:** **0.879**
- **Task A's network, unchanged:** **0.907**. Already better than training from scratch, because the tasks are similar.
- **Fine-tuned, all layers, rate 0.02:** **0.93**
- **First two layers frozen, last layer trained:** **0.935**

The two transfer methods beat training from scratch by about 5 points, using the same 6 examples.

### Distillation

- Teacher at temperature 1: **0.836, 0.113 and 0.051**. Almost a hard label.
- Teacher at temperature 2: **0.619, 0.228 and 0.153**. Softer: the ranking of the wrong classes shows.

The student's loss parts, with the true label being class 1:

- Distillation part, KL at temperature 2, times 4: **0.2161**
- True-label part: **0.5631**
- Mixed, with alpha 0.5: **0.3896**

## The code

```python
import math


def softmax(z, t=1.0):
    e = [math.exp(v / t) for v in z]
    return [v / sum(e) for v in e]
```

Freezing in `tinynet.py` simply skips the update for the first `freeze` layers. In Keras: `base = keras.applications.ResNet50(include_top=False, weights="imagenet")`, then `base.trainable = False`. In PyTorch: load a model from `torchvision.models` with its weights, then set `requires_grad = False` on the parameters to freeze.

## What the sighted picture shows

A network diagram with the early layers shaded grey and padlocked, and only the last layer in colour, labelled "trained". For fine-tuning, all layers are coloured, with a small arrow showing a small learning rate.

## When it goes wrong

- **Tasks too different.** Features learned on photos may not help with X-rays or sound.
- **A large learning rate when fine-tuning** wipes out what was learned. This is called catastrophic forgetting.
- **Unfreezing too early.** A common recipe: train the new last layer first, then unfreeze and fine-tune with a small rate.
- **Different input preparation.** Use the same scaling the original network was trained with.

## The most important line

```python
if k < freeze:
    new.append((W, b))
    continue
```

The frozen layers keep their knowledge; only the new layers learn.

## Mental model to keep

### As a picture

A chef who already cooks Italian food learning Spanish dishes. She does not relearn how to hold a knife or boil water; those skills are frozen. She only learns the new recipes, and later fine-tunes her old habits a little. Distillation is an apprentice who learns not only which dish the master picked, but also which others the master nearly picked.

### As a rule, without a picture

Start from a network trained on a big related task. Freeze early layers and train the last, or fine-tune everything with a small rate. Distillation: student copies teacher's softmax at temperature T, plus the true labels.

## If you get confused, explore it by touch

Build a tower of blocks for task A. For task B, keep the bottom blocks glued in place and change only the top block. Compare with knocking the whole tower down and starting again with a handful of blocks.

## Check yourself

1. Scores 2 and 0 at temperature 2. What is the first softmax chance?
2. A network has 4417 parameters and 65 in its last layer. How many are trained when everything else is frozen?
3. Why use a small learning rate for fine-tuning?

### Answers

1. e^1 / (e^1 + 1) = 0.731.
2. 65.
3. To adjust the learned weights gently rather than overwrite them.

## Try next

- [Images as grids of numbers](../16-convolutional-networks/01-images-as-grids-of-numbers.md)
