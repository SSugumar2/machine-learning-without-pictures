# Data augmentation

- **Category**: Training deep networks well
- **Graphs used**: small image grids, given row by row.
- **Prerequisites**: [L1, L2 and weight decay](01-l1-l2-and-weight-decay.md)
- **Code file**: [05-data-augmentation.py](../code/15-training-deep-networks-well/05-data-augmentation.py)

## The idea in plain words

More data is the best cure for overfitting. **Data augmentation** makes new training examples from old ones by changes that keep the answer the same: a cat photo flipped left to right is still a cat.

Common changes for images:

- **Flip**, **shift** and **rotate**
- **Noise:** small random changes to every value
- **Cutout:** blank out a patch, so the network cannot rely on one region
- **Mixup:** blend two examples and their labels

The changes are drawn at random at every step, so the network rarely sees exactly the same input twice.

## The example we will use

A 3 by 3 image, row by row: **1, 2, 3**; **4, 5, 6**; **7, 8, 9**.

And the shared network and data, trained with noise added to the training points at every step.

## The equation, piece by piece

```
noise:  x' = x + random normal noise with spread sigma
mixup:  x' = lambda x_a + (1 - lambda) x_b,   y' = lambda y_a + (1 - lambda) y_b
```

## The derivation

Why noise helps: adding small noise to the inputs asks the network to give the same answer for every point near each training point. It smooths the border between classes, so the network cannot bend sharply around single, possibly mislabelled points. For small noise, this is close to adding a penalty on the network's slopes.

## Walkthrough with numbers

### Changes to the image

- **Flip left to right:** 3, 2, 1; 6, 5, 4; 9, 8, 7
- **Rotate a quarter turn to the left:** 3, 6, 9; 2, 5, 8; 1, 4, 7
- **Shift one to the right, filling with 0:** 0, 1, 2; 0, 4, 5; 0, 7, 8
- **Cutout of the top-left 2 by 2:** 0, 0, 3; 0, 0, 6; 7, 8, 9
- **Noise with spread 0.5, first row:** 1.06, 1.93, 3.32

### Mixup

Example a is (1, 0) with label class 1, example b is (0, 1) with label class 2. With lambda 0.7: the input is **(0.7, 0.3)** and the label is **70 percent class 1, 30 percent class 2**.

### Training with noise

At steps 0, 2000, 4000 and 6000, the training loss, validation loss and validation accuracy.

No augmentation:

- 0.779, 0.803, 0.302
- 0.058, 0.501, 0.869
- 0.017, 0.689, 0.86
- 0.005, **0.827**, 0.856

Noise with spread 0.05:

- 0.07, 0.382, 0.87 at step 2000
- 0.032, **0.499**, 0.867 at step 6000

Noise with spread 0.15:

- 0.176, **0.196**, **0.939** at step 2000
- 0.152, **0.218**, **0.926** at step 6000

The larger noise gave the best result of any method in this category so far: a validation accuracy of **0.939**. The noise makes it impossible to memorise the 60 exact points, flipped labels included.

## The code

The noise lines in `tinynet.py`:

```python
X = Xt + rng.normal(0, jitter, Xt.shape) if jitter else Xt
```

In Keras: `layers.RandomFlip`, `layers.RandomRotation`, `layers.RandomTranslation` and `layers.GaussianNoise`, placed at the start of a model. In PyTorch: `torchvision.transforms.RandomHorizontalFlip`, `RandomRotation`, `RandomErasing` for cutout, and `v2.MixUp`.

## What the sighted picture shows

A grid of the same photo repeated many times, each slightly different: flipped, turned, shifted, darker, with a grey square blanked out, or faintly overlaid with another photo.

## When it goes wrong

- **Changes that alter the answer.** Flipping a 6 upside down gives a 9. Rotating a photo of text makes it unreadable.
- **Too much.** If the changed examples look nothing like real data, the network learns the wrong things.
- **Augmenting the validation or test data.** Measure on real examples.
- **Medical, satellite and other special images** need changes chosen with knowledge of the field.

## The most important line

```python
X = Xt + rng.normal(0, jitter, Xt.shape) if jitter else Xt
```

Every step sees a slightly different version of the same examples.

## Mental model to keep

### As a picture

Teaching a child what a dog is with only a few photos, but showing each photo upside down, mirrored, zoomed, darker, and partly covered by a hand. The child learns what really makes a dog, not where it stood in one picture.

### As a rule, without a picture

Make new examples by changes that keep the answer. Draw changes at random each step. Images: flip, shift, rotate, noise, cutout, mixup. Never augment the data you measure on.

## If you get confused, explore it by touch

Write the numbers 1 to 9 on cards and lay them in a 3 by 3 grid. Swap the left and right columns for a flip; turn the whole grid for a rotation; slide every card one place right for a shift.

## Check yourself

1. What is the flip left to right of the rows (1, 2) and (3, 4)?
2. With lambda 0.5, what is the mixup of the labels 1 and 0?
3. Why must augmentation keep the answer the same?

### Answers

1. (2, 1) and (4, 3).
2. 0.5.
3. Otherwise the network learns wrong answers for the changed examples.

## Try next

- [Skip connections](06-skip-connections.md)
