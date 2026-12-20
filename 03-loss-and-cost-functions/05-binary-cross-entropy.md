# Binary cross-entropy

- **Category**: Loss and cost functions
- **Graphs used**: one. x is the predicted probability, and y is the loss.
- **Prerequisites**: [Powers, the number e, and logarithms](../00-foundations/06-powers-e-and-logarithms.md), [Maximum likelihood](../00-foundations/18-maximum-likelihood.md)
- **Code file**: [05-binary-cross-entropy.py](../code/03-loss-and-cost-functions/05-binary-cross-entropy.py)

## The idea in plain words

The model answers a yes or no question with a probability: "0.9 that this email is spam". How wrong is that?

Binary cross-entropy looks only at **the probability that the model gave to the truth**. High: small loss. Low: large loss. Nearly 0: an enormous loss. So being unsure costs a little, and being sure and wrong costs a lot.

It is also called **log loss**.

## The example we will use

Three emails. The truth is 1 for spam and 0 for normal. p is the model's probability of spam.

- Email 1: truth 1, p = 0.9
- Email 2: truth 0, p = 0.2
- Email 3: truth 1, p = 0.3

## The equation, piece by piece

```
loss = -( y * log(p) + (1 - y) * log(1 - p) )
```

**Read aloud:** "minus: y times log of p, plus one minus y, times log of one minus p."

It looks long, but y works as a switch.

- **If y is 1**, then 1 - y is 0, and the second part disappears. What remains is `-log(p)`.
- **If y is 0**, the first part disappears. What remains is `-log(1 - p)`.

So it is always minus the log of the probability given to the truth. The minus sign is there because the log of a probability is negative.

LaTeX: `-\left( y \log p + (1 - y) \log(1 - p) \right)`

## The graph, step by step

When the truth is **1**, with p on x:

- (0.01, 4.61), (0.1, 2.30), (0.3, 1.20)
- (0.5, 0.69)
- (0.7, 0.36), (0.9, 0.11), (0.99, 0.01)

It falls from very high on the left to 0 at p = 1. Towards p = 0 it rises without end.

When the truth is **0**, the same heights come in the opposite order: from 0.01 at p = 0.01 up to 4.61 at p = 0.99. The two curves cross at (0.5, 0.69). That is the loss of a model that always says "I don't know".

## How it learns

The model first calculates a score z, any number. The sigmoid turns it into p. The gradient for the score is wonderfully simple:

```
gradient for z = p - y
```

Predicted minus true. Take the score 2, which gives p = 0.881.

- Truth 1: 0.881 - 1 = **-0.119**. Nearly right, so a soft push to raise the score.
- Truth 0: 0.881 - 0 = **0.881**. Very wrong, so a strong push to lower it.

## The derivation

1. The loss: `L = -( y*log(p) + (1 - y)*log(1 - p) )`.
2. Its slope for p: `-y/p + (1 - y)/(1 - p)`.
3. Put both over the same bottom: `(p - y) / (p * (1 - p))`.
4. The slope of the sigmoid: `p * (1 - p)`. (See [The chain rule](../00-foundations/08-the-chain-rule.md).)
5. Multiply, by the chain rule. The part `p * (1 - p)` cancels.
6. What remains: **`p - y`**.

### Why not squared error?

With squared error, the part p(1 - p) does not cancel. Take a score of -6 for an email that **is** spam. The model is sure, and completely wrong.

- Squared error gives a gradient of **-0.0049**. Almost nothing. The model hardly learns from its worst mistake.
- Cross-entropy gives **-0.9975**. A strong push.

This is the main reason for using cross-entropy in classification.

## Walkthrough with numbers

1. Email 1: truth 1, p = 0.9. Loss: -log(0.9) = **0.105**.
2. Email 2: truth 0, so the truth got 1 - 0.2 = 0.8. Loss: -log(0.8) = **0.223**.
3. Email 3: truth 1, p = 0.3. Loss: -log(0.3) = **1.204**.
4. The cost: the average = **0.511**.

Email 3 is the only one on the wrong side of 0.5, and it gives most of the cost.

### Straight from the score

In code we do not calculate p first and then its log. For a very large score, p is rounded to exactly 1, and log(1 - p) becomes the log of 0. The two steps are joined into one safe formula:

```
loss = max(z, 0) - z * y + log(1 + e^(-|z|))
```

- Score 2, truth 1: 0.127. Truth 0: 2.127. The same as with two steps.
- Score 1000, truth 0: **1000**. Large, but a normal number.

Libraries call this version "with logits". **Logit** is another word for the score before the sigmoid.

## The code

```python
import math


def bce(y, p):
    return -(y * math.log(p) + (1 - y) * math.log(1 - p))


def sigmoid(z):
    return 1 / (1 + math.exp(-z))


def bce_with_logits(y, z):
    return max(z, 0) - z * y + math.log(1 + math.exp(-abs(z)))
```

In PyTorch, `BCELoss` expects probabilities and `BCEWithLogitsLoss` expects scores. In Keras, `BinaryCrossentropy` has the option `from_logits`. In scikit-learn the metric is `log_loss`.

## What the sighted picture shows

Two curves in quadrant 1. The one for truth 1 falls from the top left to (1, 0). The one for truth 0 rises from (0, 0) to the top right. They are mirror images of each other, with the mirror standing at p = 0.5.

## When it goes wrong

- **Sigmoid twice.** If the model already ends with a sigmoid and the loss is the "with logits" version, the sigmoid is applied twice. Training is slow and poor, with no error message. This is a very common bug.
- **The loss becomes infinite or "nan".** A probability was exactly 0 or 1. Use the "with logits" version.
- **The cost stays near 0.69.** The model is only guessing. Check the learning rate and the data.
- **One class is rare.** See [Losses for unequal classes](07-losses-for-unequal-classes.md).

## The most important line

```python
return -(y * math.log(p) + (1 - y) * math.log(1 - p))
```

y chooses which half is used. Only the probability of what really happened counts.

## Mental model to keep

### As a picture

A weather reporter is paid by trust. If she says "90 percent rain" and it rains, she loses almost nothing. If she says "50 percent", she always loses a little. If she says "99 percent dry" and it pours, her name is ruined. The best she can do is to say exactly what she honestly believes.

### As a rule, without a picture

Take the probability given to the truth. Minus its log is the loss. The gradient for the score is predicted minus true.

## If you get confused, explore it by touch

Fold a strip of paper in half, and in half again. Each fold halves the length, as if the probability of the truth were halved. Each fold adds the same amount of loss, about 0.69. Two folds, a probability of 0.25, cost twice as much as one.

## Check yourself

1. Truth 1, p = 0.8. What is the loss?
2. Truth 0, p = 0.8. What is the loss?
3. The truth is 0 and p is 0.3. What is the gradient for the score, and which way will the score move?

### Answers

1. -log(0.8) = 0.223.
2. -log(0.2) = 1.609.
3. 0.3 - 0 = 0.3. It is positive, so the score goes down.

## Try next

- [Categorical cross-entropy](06-categorical-cross-entropy.md)
