# Losses for unequal classes

- **Category**: Loss and cost functions
- **Graphs used**: none. Everything is compared as short lists.
- **Prerequisites**: [Binary cross-entropy](05-binary-cross-entropy.md)
- **Code file**: [07-losses-for-unequal-classes.py](../code/03-loss-and-cost-functions/07-losses-for-unequal-classes.py)

## The idea in plain words

Out of 100 payments, 5 are fraud. A lazy model that always says "normal" is right 95 times out of 100, and it is useless. The many easy cases hide the few important ones.

Three losses fix this in different ways:

- **Weighted cross-entropy:** mistakes on the rare class cost more.
- **Focal loss:** easy examples count for almost nothing, so the hard ones decide.
- **Dice loss:** ignore the correct "nothing here" answers, and look only at the overlap.

## The example we will use

**100 payments**: 95 are normal and 5 are fraud. The lazy model gives every payment a fraud probability of 0.05.

For the Dice loss we use a **picture of 100 pixels**. A small spot really covers 4 pixels. The model marks 5 pixels, and 3 of them are right.

## The equation, piece by piece

### Weighted cross-entropy

```
loss = -weight_yes * log(p)      if the truth is yes
loss = -weight_no  * log(1 - p)  if the truth is no
```

A common choice for the weights is: all examples, divided by 2 times the examples of this class.

- fraud: 100 divided by 10 = **10**
- normal: 100 divided by 190 = **0.526**

### Focal loss

```
loss = -(1 - p_t)^gamma * log(p_t)
```

**Read aloud:** "minus, one minus p t to the power gamma, times log of p t."

- **p_t** is the probability given to the truth.
- **(1 - p_t)** is how unsure the model still is. Near 0 for easy examples, near 1 for hard ones.
- **gamma** sets how strongly easy examples are ignored. 2 is usual. With gamma = 0 it is the ordinary cross-entropy.

### Dice loss

```
dice      = 2 * overlap / (size of truth + size of prediction)
dice loss = 1 - dice
```

Dice is 1 when the two match perfectly, and 0 when they do not touch at all.

## The derivation

### Where the weights come from

We want both classes to have the same total weight.

1. Let there be n examples, with n_c of them in class c, and 2 classes.
2. Each class should get half of the total: `n / 2`.
3. This half is shared by n_c examples, so each gets `(n / 2) / n_c`.
4. That is **`n / (2 * n_c)`**. With K classes, put K in place of 2.

Check: 95 times 0.526 = 50, and 5 times 10 = 50.

### Why the focal factor works

1. An easy example has p_t near 1, so `1 - p_t` is small.
2. Raised to the power 2, it becomes very small. For p_t = 0.9 it is 0.01.
3. A hard example has p_t near 0, so the factor is near 1. For p_t = 0.1 it is 0.81.
4. So easy losses are divided by 100, and hard ones are hardly touched.

## Walkthrough with numbers

### The lazy model under ordinary cross-entropy

- Each normal payment: -log(0.95) = **0.051**
- Each fraud: -log(0.05) = **2.996**
- The average over 100: **0.199**

That looks like a good cost, and the accuracy is 95 percent. Both numbers hide the failure.

### With weights

- The average becomes **1.524**.
- Compare with a model that always says 0.5. Its weighted cost is **0.693**.

Now the lazy model is worse than plain guessing, as it should be. The model must learn something about fraud to get a low cost.

### With focal loss

How to read this table: each row is one example, from easy to hard. The columns give the probability of the truth, the ordinary loss, the factor and the focal loss. The first row says: with 0.9 for the truth, the loss was 0.105, the factor is 0.01, and the focal loss is 0.0011.

| p_t | cross-entropy | factor, gamma 2 | focal loss |
|---|---|---|---|
| 0.9 | 0.105 | 0.01 | 0.0011 |
| 0.6 | 0.511 | 0.16 | 0.0817 |
| 0.5 | 0.693 | 0.25 | 0.1733 |
| 0.1 | 2.303 | 0.81 | 1.8651 |

With cross-entropy the hard example costs 22 times as much as the easy one. With focal loss it is 1770 times.

Now take 95 easy examples and 5 hard ones.

- Cross-entropy: the easy ones give 10.01 together, the hard ones 11.51. The easy crowd speaks almost as loudly.
- Focal: 0.10 and 9.33. Only the hard ones are heard.

### Dice

- Overlap 3, truth 4, prediction 5.
- Dice: 6 divided by 9 = **0.667**. Dice loss: **0.333**.
- Pixel accuracy: 97 percent.

And if the model marks nothing at all? The accuracy is still 96 percent, but the Dice loss is **1**, the worst possible. Dice cannot be fooled by the empty background.

## The code

```python
import math


def weighted(y, p, weight_yes, weight_no):
    if y == 1:
        return -weight_yes * math.log(p)
    return -weight_no * math.log(1 - p)


def focal(chance_of_truth, gamma):
    return -(1 - chance_of_truth) ** gamma * math.log(chance_of_truth)


def dice_loss(truth, pred):
    both = sum(t * p for t, p in zip(truth, pred))
    return 1 - 2 * both / (sum(truth) + sum(pred))
```

In scikit-learn, many models have `class_weight="balanced"`, which uses the weights derived above. In PyTorch, `BCEWithLogitsLoss` has `pos_weight`, and `CrossEntropyLoss` has `weight`.

For training, the Dice loss uses probabilities in place of 0 and 1, so that it has a slope.

## What the sighted picture shows

For focal loss: several curves that start high on the left and fall to 0 at p = 1. The larger gamma is, the earlier the curve comes down to the x axis, so a wide range on the right costs almost nothing. For Dice: two circles that partly cover each other, with the shared part shaded.

## When it goes wrong

- **Probabilities are no longer honest.** With weights, the model says "fraud" too often on purpose. The order of the cases is still useful, but 0.6 does not mean 60 percent. Calibrate afterwards if you need real probabilities.
- **Very large weights.** A few rare examples with weight 1000 make the training jump. Limit the weights.
- **Wrong labels.** Focal loss looks for hard examples, and a wrongly labelled one is the hardest of all. Clean the labels first.
- **Looking at accuracy.** Use precision, recall or the area under the precision-recall curve.

## The most important line

```python
return -(1 - chance_of_truth) ** gamma * math.log(chance_of_truth)
```

The factor in front asks "do I still need to learn this one?" and turns the loss down if not.

## Mental model to keep

### As a picture

A teacher has 95 students who already understand and 5 who do not. With ordinary loss she listens to every voice equally, and the 95 drown the 5. With weights, the 5 each get a microphone. With focal loss, students who have understood are asked to whisper, whoever they are. With Dice, she does not count the students at all. She only compares the list of those who need help with her own list.

### As a rule, without a picture

Weights: by class. Focal: by difficulty. Dice: by overlap, ignoring correct negatives.

## If you get confused, explore it by touch

Put 95 grains of rice on one side of a scale and 5 on the other. Replace each of the 5 grains with something 19 times as heavy. Now the sides balance: 10 divided by 0.526 is 19.

## Check yourself

1. 1000 examples, 20 of them in the rare class. What is the balanced weight of a rare example?
2. With gamma = 0, what is the focal loss?
3. Truth 10 pixels, prediction 5 pixels, overlap 5. What is the Dice loss?

### Answers

1. 1000 divided by 40 = 25.
2. Ordinary cross-entropy.
3. Dice is 10 divided by 15 = 0.667, so the loss is 0.333.

## Try next

- [Margin losses](08-margin-losses.md)
