# Through softmax and cross-entropy

- **Category**: Backpropagation
- **Graphs used**: none.
- **Prerequisites**: [Output activations](../13-neural-network-basics/05-output-activations.md), [Categorical cross-entropy](../03-loss-and-cost-functions/06-categorical-cross-entropy.md)
- **Code file**: [05-through-softmax-and-cross-entropy.py](../code/14-backpropagation/05-through-softmax-and-cross-entropy.py)

## The idea in plain words

The last layer of most classifiers is softmax followed by cross-entropy. Each alone has a messy gradient. Together, the gradient of the loss with respect to the scores is wonderfully simple:

```
gradient = predicted chances - target
```

The same happens for a sigmoid followed by binary cross-entropy. This is one reason those pairs are always used together, and why libraries combine them into one function.

## The example we will use

Scores **2, 1 and 0.1**. The right class is the second one: the target is **(0, 1, 0)**.

## The equation, piece by piece

```
p = softmax(z)
L = - sum over classes of y_i ln(p_i) = - ln(p of the right class)
dL/dz = p - y
```

## The derivation

1. The slope of p_i with respect to z_j is p_i (1 - p_i) when i = j, and -p_i p_j when not. Together: p_i (delta_ij - p_j), where delta is 1 when i = j.
2. The slope of L with respect to p_i is -y_i / p_i.
3. By the chain rule, dL/dz_j = sum over i of (-y_i / p_i) times p_i (delta_ij - p_j).
4. The p_i cancel: sum over i of -y_i (delta_ij - p_j) = -y_j + p_j times (sum of y_i).
5. The targets add up to 1, so **dL/dz_j = p_j - y_j**.

## Walkthrough with numbers

### Forward

- Softmax: **0.659, 0.2424 and 0.0986**
- Loss: -ln(0.2424) = **1.417**

### The short way

p - y = **0.659, -0.7576 and 0.0986**.

- The wrong classes get a positive gradient: lowering their scores would lower the loss.
- The right class gets a negative one: raising its score would.
- They add to **0**.

The nudge test on each score: **0.659, -0.7576 and 0.0986**.

### The long way

The softmax slope table, the Jacobian, row by row:

- 0.2247, -0.1598, -0.065
- -0.1598, 0.1837, -0.0239
- -0.065, -0.0239, 0.0889

The loss's slope with respect to the chances: **0, -4.1249 and 0**. Only the right class matters, and -1 / 0.2424 = -4.1249.

Multiplying gives **0.659, -0.7576 and 0.0986**: the same as p - y.

### Binary

A sigmoid on a score of 0.5, target 1: p - y = 0.6225 - 1 = **-0.3775**. The nudge test: **-0.3775**.

## The code

```python
import math


def softmax(z):
    m = max(z)
    e = [math.exp(v - m) for v in z]
    return [v / sum(e) for v in e]


def loss(z):
    return -sum(t * math.log(p) for t, p in zip(Y, softmax(z)))
```

In PyTorch, `nn.CrossEntropyLoss` takes the scores and applies log-softmax inside. In Keras, use `SparseCategoricalCrossentropy(from_logits=True)`. Both use this short gradient.

## What the sighted picture shows

Two bar charts side by side: the predicted chances, and the target with one bar at 1. A third chart shows their difference: small positive bars for the wrong classes and one negative bar for the right class.

## When it goes wrong

- **Softmax applied twice**, once in the model and once in the loss. The gradient becomes wrong and tiny.
- **Computing log(softmax) in two separate steps.** For very confident wrong answers, the softmax rounds to 0 and the log becomes minus infinity. Use log-softmax.
- **Labels that do not add up to 1.** The short form assumes they do.

## The most important line

```python
gradient = [a - b for a, b in zip(p, Y)]
```

Predicted minus target: the entire backward pass of the last layer.

## Mental model to keep

### As a picture

A dartboard with three sections. The network threw its darts as chances: 66 percent in section one, 24 in section two, 10 in section three. The target says everything should be in section two. The correction is simply the difference: take 66 away from one, add 76 to two, take 10 away from three.

### As a rule, without a picture

Softmax with cross-entropy: dL/dz = p - y. Sigmoid with binary cross-entropy: dL/dz = p - y. Always pair them, and give logits to the loss.

## If you get confused, explore it by touch

Put 66 beads, 24 beads and 10 beads in three cups. The target is 100 beads in the middle cup. Count how many beads each cup must gain or lose: that is the gradient.

## Check yourself

1. Chances 0.7, 0.2 and 0.1, and the first class is right. What is the gradient?
2. What do the gradients for all classes add up to?
3. Why is the combined gradient so simple?

### Answers

1. -0.3, 0.2 and 0.1.
2. 0.
3. The exponential in softmax and the logarithm in cross-entropy cancel each other's slopes.

## Try next

- [Through convolution and pooling](06-through-convolution-and-pooling.md)
