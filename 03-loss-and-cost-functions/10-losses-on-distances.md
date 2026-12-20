# Losses on distances

- **Category**: Loss and cost functions
- **Graphs used**: none. Points are given by coordinates.
- **Prerequisites**: [Vectors](../00-foundations/10-vectors.md), [Categorical cross-entropy](06-categorical-cross-entropy.md)
- **Code file**: [10-losses-on-distances.py](../code/03-loss-and-cost-functions/10-losses-on-distances.py)

## The idea in plain words

Face recognition cannot have one class for every person on earth. Instead, the model turns each photo into a vector, and we train it so that **photos of the same person land close together, and photos of different people land far apart.** To recognise someone later, we look for the nearest vector.

There is no "right number" to predict here. The losses in this file speak only about distances between examples. They are used for faces, voices, image search and sentence meaning.

## The example we will use

Three photos have been turned into points:

- **Anchor**, a photo of Asha: (1, 1)
- **Positive**, another photo of Asha: (2, 1)
- **Negative**, a photo of Bala: (1, 2.5)

The distance from anchor to positive is **1**. From anchor to negative it is **1.5**.

## The equation, piece by piece

### Contrastive loss: one pair at a time

```
same person:      loss = d^2
different people: loss = max(0, margin - d)^2
```

d is the distance, and the margin is the distance we demand between different people. Pairs that are already far enough apart cost nothing.

### Triplet loss: three at a time

```
loss = max(0, d(anchor, positive) - d(anchor, negative) + margin)
```

**Read aloud:** "the distance from anchor to positive, minus the distance from anchor to negative, plus the margin, and never below zero."

In words: the negative must be further away than the positive, by at least the margin.

### Cosine loss: only the direction counts

```
loss = 1 - cosine(a, b)
```

It is 0 for the same direction, 1 for a right angle and 2 for opposite directions.

### InfoNCE: one against many

```
loss = -log( e^(s_pos / t) / sum of e^(s_j / t) )
```

Here s is a **similarity**, where larger means closer. **t** is the temperature. The sum runs over the positive and all the negatives.

## The derivation

### InfoNCE is a cross-entropy that we know

1. Take the similarities as scores: one for the positive and one for each negative.
2. Divide each by the temperature.
3. Apply softmax. The result is "which of these is the true partner?", as probabilities.
4. The right class is the positive.
5. Minus the log of its probability is the loss. This is **categorical cross-entropy**, with the other examples in the role of the classes.

So its gradients follow the same rule, predicted minus true. The negative that looks most like the anchor is pushed hardest.

### Which way do the points move in triplet loss?

While the loss is above 0:

1. The slope of a distance, for the far point, is 1 in the direction straight away from the anchor.
2. The positive distance enters with a plus. So gradient descent makes it smaller: the positive moves **towards** the anchor.
3. The negative distance enters with a minus. So the negative moves **away** from the anchor.
4. The two pushes have the same strength.

## Walkthrough with numbers

### Contrastive, margin 1

- Same person, distance 0.5: 0.25. Still a pull to come closer.
- Different people, distance 0.4: (1 - 0.4) squared = **0.36**. Too close.
- Different people, distance 1.5: **0**. Far enough.

### Triplet, margin 1

1. Positive distance 1, negative distance 1.5.
2. 1 - 1.5 + 1 = **0.5**.

Asha's photos are closer together than Asha's and Bala's, so the order is right. But the gap is only 0.5, and we asked for 1.

Move the positive to (1.75, 1) and the negative to (1, 2.75). The distances are 0.75 and 1.75, the gap is exactly 1, and the loss is **0**.

Two other negatives, with the positive at its old place:

- at (1, 4), distance 3: loss **0**. This triplet teaches nothing. It is an easy one.
- at (1, 1.5), distance 0.5: loss **1.5**. Bala's photo is closer than Asha's own. This is a hard one, and it teaches a lot.

After some training, most random triplets are easy. So one has to search for hard ones. This is called **hard negative mining**.

### Cosine

- (1, 0) and (1, 1): **0.293**
- (1, 2) and (2, 4): **0**. The same direction with another length.
- (1, 0) and (-1, 0): **2**

### InfoNCE

The similarity with the positive is 0.8. With two negatives it is 0.3 and 0.1.

- **Temperature 0.5:** the scores are 1.6, 0.6 and 0.2. The shares are 0.619, 0.228 and 0.153. Loss: **0.479**.
- **Temperature 0.1:** the shares are 0.992, 0.007 and 0.001. Loss: **0.008**.

A low temperature makes every difference count more. It is strict, and looks almost only at the nearest negatives. A high temperature listens to all of them.

CLIP, which connects pictures with sentences, is trained with a loss of this kind.

## The code

```python
import math


def distance(a, b):
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))


def contrastive(d, same, margin=1.0):
    if same:
        return d ** 2
    return max(0, margin - d) ** 2


def triplet(anchor, positive, negative, margin=1.0):
    return max(0, distance(anchor, positive) - distance(anchor, negative) + margin)


def cosine_loss(a, b):
    zero = [0] * len(a)
    return 1 - sum(x * y for x, y in zip(a, b)) / (distance(a, zero) * distance(b, zero))


def info_nce(similarity_positive, similarity_others, temperature):
    top = math.exp(similarity_positive / temperature)
    rest = sum(math.exp(s / temperature) for s in similarity_others)
    return -math.log(top / (top + rest))
```

PyTorch has `TripletMarginLoss` and `CosineEmbeddingLoss`.

## What the sighted picture shows

Points on a page before and after training. Before, photos of all people are mixed together. After, each person has a small tight group with empty space around it. For the triplet loss there are three dots with two arrows: one pulls the positive in, and the other pushes the negative out.

## When it goes wrong

- **Everything lands on one point.** If all vectors are the same, all same-person distances are 0, which looks perfect. Without negatives or a margin, the model finds this cheat. It is called collapse.
- **The loss is 0 but the model is poor.** The triplets are too easy. Look for harder ones.
- **Only the hardest negatives.** These are often wrong labels, and the training becomes unstable. Many people choose "semi-hard" ones: further away than the positive, but still within the margin.
- **Vectors of different lengths.** Normalise them to length 1 first, so that only the direction counts.

## The most important line

```python
return max(0, distance(anchor, positive) - distance(anchor, negative) + margin)
```

It never says where a point should be. It only says what must be closer than what.

## Mental model to keep

### As a picture

Guests at a wedding. Members of one family have short ropes between them and are drawn together. Between different families stand springs that push them apart, until there is enough room. Nobody tells a family where in the hall to stand. The groups form by themselves.

### As a rule, without a picture

Same: make the distance small. Different: make it larger than the margin, then stop. With many negatives at once, it is softmax over similarities.

## If you get confused, explore it by touch

Put three coins on a table: one large coin as the anchor, and two small ones as the positive and the negative. Keep the anchor still. Pull one small coin nearer and push the other one away, until the second is clearly further than the first.

## Check yourself

1. Different people, distance 0.2, margin 1. What is the contrastive loss?
2. Positive distance 2, negative distance 2.5, margin 1. What is the triplet loss?
3. Why does a triplet with a loss of 0 not help?

### Answers

1. 0.8 squared = 0.64.
2. 2 - 2.5 + 1 = 0.5.
3. Its gradient is 0 as well, so no weight changes.

## Try next

- [Count losses](11-count-losses.md)
