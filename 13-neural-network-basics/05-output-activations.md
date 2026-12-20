# Output activations

- **Category**: Neural network basics
- **Graphs used**: none.
- **Prerequisites**: [Activations with an S shape](03-activations-with-an-s-shape.md), [Categorical cross-entropy](../03-loss-and-cost-functions/06-categorical-cross-entropy.md)
- **Code file**: [05-output-activations.py](../code/13-neural-network-basics/05-output-activations.py)

## The idea in plain words

The last layer's activation decides what kind of answer the network gives, and it must match the loss:

- **Linear** (no activation): any number. For regression, with squared or absolute loss.
- **Sigmoid:** a chance between 0 and 1. For yes-or-no answers, and for several independent yes-or-no labels, with binary cross-entropy.
- **Softmax:** chances for several classes that add up to 1. For choosing one class, with categorical cross-entropy.
- **Log-softmax:** the logarithm of softmax, computed safely. Paired with the negative log-likelihood loss.

## The example we will use

Three scores from the last layer, called **logits**: **2, 1 and 0.1**.

## The equation, piece by piece

```
softmax_i     = e^(z_i) / sum over j of e^(z_j)
log-softmax_i = z_i - ln( sum over j of e^(z_j) )
```

For safe computing, subtract the largest score first:

```
softmax_i = e^(z_i - max) / sum over j of e^(z_j - max)
```

### Temperature

```
softmax(z / T)
```

T below 1 makes the chances sharper; above 1, flatter.

## The derivation

Why subtracting the largest score changes nothing:

1. e^(z_i - m) = e^(z_i) times e^-m.
2. The same e^-m multiplies every top and every bottom term.
3. It cancels.

But it keeps the exponentials small: the largest becomes e^0 = 1, so nothing overflows.

Why sigmoid is softmax with two classes: softmax of (z, 0) gives e^z / (e^z + 1) = 1 / (1 + e^-z).

## Walkthrough with numbers

### Softmax

- Exponentials: **7.389, 2.718 and 1.105**. Total 11.212.
- Softmax: **0.659, 0.242 and 0.099**. They add to **1**.
- Adding 100 to every score: still **0.659, 0.242 and 0.099**. Only the differences between scores matter.

### Log-softmax

**-0.417, -1.417 and -2.317**. If class 1 is right, the cross-entropy is **0.417**, the same from either route.

### Overflow

Scores of 1000 and 999: the plain formula needs e^1000, which overflows, and the result is "not a number". With the largest subtracted: **0.7311 and 0.2689**.

### Sigmoid and softmax

The sigmoid of 2 is **0.8808**. The softmax of (2, 0), first part, is also **0.8808**.

### Temperature

- T = 0.5: **0.864, 0.117 and 0.019**. Sharper.
- T = 2: **0.502, 0.304 and 0.194**. Flatter.

Temperature is used in language models to make text more or less adventurous.

### Which goes with which

- Regression: **linear** output, squared or absolute loss.
- One yes-or-no: **sigmoid**, binary cross-entropy.
- Several independent labels, such as tags on a photo: **sigmoid on each**, binary cross-entropy on each.
- One class from many: **softmax**, categorical cross-entropy.

Libraries often want the **logits**, not the softmax, and apply softmax inside the loss for safety: in PyTorch, `nn.CrossEntropyLoss` takes logits; in Keras, `from_logits=True`.

## The code

```python
import math


def softmax(z):
    m = max(z)
    e = [math.exp(v - m) for v in z]
    return [v / sum(e) for v in e]


def log_softmax(z):
    m = max(z)
    lse = m + math.log(sum(math.exp(v - m) for v in z))
    return [v - lse for v in z]
```

In PyTorch: `torch.softmax(z, dim=-1)` and `torch.log_softmax`. In Keras: `activation="softmax"` or `keras.ops.log_softmax`.

## What the sighted picture shows

A bar chart of the three scores, and next to it a bar chart of their softmax chances, the tallest bar much taller in proportion. A second panel shows the effect of temperature: low temperature makes one bar dominate, high temperature evens the bars out.

## When it goes wrong

- **Softmax twice.** Applying softmax, then a loss that applies it again, gives wrong, flat gradients.
- **Sigmoid with categorical cross-entropy**, or softmax for independent labels.
- **Overflow** with the plain formula.
- **Reading softmax as true confidence.** Networks are often over-confident. Calibrate them if chances matter.

## The most important line

```python
e = [math.exp(v - m) for v in z]
```

Subtract the largest score first, so nothing overflows.

## Mental model to keep

### As a picture

Softmax is a vote where louder voices get exponentially more say. Shift every voice up by the same amount and the result is the same; only who is louder than whom matters.

### As a rule, without a picture

Linear for numbers, sigmoid for yes or no, softmax for one of many. Pair with the matching loss. Subtract the maximum before exponentials. Give logits to losses that expect them.

## If you get confused, explore it by touch

Put 7 beads in one cup, about 3 in another and 1 in the third, for e^2, e^1 and e^0.1. Count the share of beads in each cup: about two thirds, a quarter and a tenth.

## Check yourself

1. What is the softmax of (0, 0, 0)?
2. What is the softmax of (ln 3, 0), first part?
3. Why do losses often take logits rather than chances?

### Answers

1. One third each, 0.333.
2. 3 / (3 + 1) = 0.75.
3. Combining softmax and the log inside the loss is more accurate and avoids overflow.

## Try next

- [Starting weights](06-starting-weights.md)
