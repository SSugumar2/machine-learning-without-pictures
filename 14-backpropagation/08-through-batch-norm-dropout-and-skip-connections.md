# Through batch norm, dropout and skip connections

- **Category**: Backpropagation
- **Graphs used**: none.
- **Prerequisites**: [Backpropagation in matrix form](03-backpropagation-in-matrix-form.md)
- **Code file**: [08-through-batch-norm-dropout-and-skip-connections.py](../code/14-backpropagation/08-through-batch-norm-dropout-and-skip-connections.py)

## The idea in plain words

Modern networks contain parts besides layers and activations. Each has its own simple backward rule:

- **Dropout** randomly switches off some neurons during training. On the way back, **the mask blocks** the gradient for the switched-off ones, and the kept ones get the same scaling as on the way forward.
- **Skip connections** add a layer's input to its output: y = x + f(x). On the way back, **branches add**: the gradient goes both through f and straight back along the skip, unchanged.
- **Batch normalisation** rescales each neuron's values over the batch to mean 0 and spread 1, then applies a learned scale gamma and shift beta. Its backward pass is more involved, because every example's output depends on the whole batch.

## The example we will use

- Dropout on four values: **0.5, 1.2, -0.3 and 2**, keeping each with chance 0.75; the mask is **1, 0, 1, 1**.
- A skip around f(x) = 0.5 x^2, at x = 2.
- Batch norm on a batch of three values: **1, 2 and 4**, with gamma **1.5** and beta **0.1**. Gradients arriving from above: **0.5, -1 and 2**.

## The equation, piece by piece

### Dropout

```
forward:  out = a * mask / keep
backward: gradient in = gradient out * mask / keep
```

### Skip

```
y = x + f(x)
dy/dx = 1 + f'(x)
```

### Batch norm

```
x hat = (x - mean) / square root of (variance + eps)
y = gamma * x hat + beta
dL/dx = gamma / (N * std) * ( N * g - sum of g - x hat * sum of (g * x hat) )
dL/dgamma = sum of g * x hat,   dL/dbeta = sum of g
```

- **g** are the incoming gradients, **N** the batch size, and std the square root of (variance + eps).

## The derivation

### Branches add

If a value x is used in two places, the loss changes through both. The chain rule adds the two paths. For the skip, one path has slope 1, the other f'(x): together 1 + f'(x).

This is why skip connections help deep networks: even if f'(x) is tiny, the gradient keeps the 1 and passes through.

### Batch norm

Each x affects the output in three ways: directly through its own x hat, through the mean, and through the variance, which every output uses. Adding the three paths gives the formula. Its gradients always add up to 0: shifting every input by the same amount changes no output.

## Walkthrough with numbers

### Dropout

- Forward: **0.6667, 0, -0.4 and 2.6667**. Kept values are divided by 0.75, so the average size stays the same.
- Backward, with incoming gradients 0.1, 0.2, 0.3 and 0.4: **0.1333, 0, 0.4 and 0.5333**. The dropped neuron gets nothing.

### Skip

At x = 2: 1 + f'(2) = 1 + 2 = **3**. The nudge test: **3**.

Ten layers in a row, each with a slope of 0.1: without skips, 0.1^10 = **0.0000000001**. With skips, each slope becomes 1.1, and the product is **2.5937**.

### Branches add

z = 3x is used twice, in L = z + z^2. At x = 1, dL/dx = 3 times (1 + 2 times 3) = **21**. The nudge test: **21**.

### Batch norm

- Mean **2.3333**, variance **1.5556**
- x hat: **-1.069, -0.2673 and 1.3363**
- Outputs: **-1.5036, -0.3009 and 2.1045**

Gradients for the three inputs, by the formula: **1.0309, -1.5463 and 0.5154**. The nudge test, moving one input at a time and recomputing the whole batch: the same. They add up to **0**.

Gamma's gradient: **2.4053**. Beta's: **1.5**.

## The code

```python
def bn(x):
    m = x.mean()
    v = x.var()
    return GAMMA * (x - m) / np.sqrt(v + EPS) + BETA
```

The dropout, skip and batch norm steps are written out in the code file. Libraries handle all three automatically; remember that dropout and batch norm behave differently in training and in use: `model.train()` and `model.eval()` in PyTorch, `training=True` or `False` in Keras.

## What the sighted picture shows

For a skip connection, a block diagram with the main path through a layer box, and a curved arrow going around it, both meeting at a plus sign. For dropout, a network with some circles crossed out and their wires greyed.

## When it goes wrong

- **Forgetting eval mode.** Dropout keeps dropping, and batch norm uses the batch instead of its stored averages.
- **Tiny batches with batch norm.** The mean and variance of 2 examples are poor estimates. Layer norm or group norm work per example instead.
- **Skips with different shapes.** The two branches must match before adding.

## The most important line

```python
gx = GAMMA / np.sqrt(v + EPS) / 3 * (3 * G - G.sum() - xhat * (G * xhat).sum())
```

Each input's gradient accounts for its own value and for its share in the batch mean and spread.

## Mental model to keep

### As a picture

Dropout: some workers are sent home today, so they receive no feedback. A skip connection: a bypass road around a slow town; traffic and feedback can always take the bypass. Batch norm: grading on a curve, where every student's grade depends on the whole class.

### As a rule, without a picture

Dropout: gradient times the same mask, divided by keep. Skip: gradient of x + f(x) is 1 + f'(x). Branches add. Batch norm: three paths, own value, mean and variance; gradients sum to 0.

## If you get confused, explore it by touch

Hold a string that splits into two strands and joins again. Pull at the far end and feel both strands tighten: the pull back is the sum of both. Cut one strand: the other still carries the pull.

## Check yourself

1. A skip around a layer whose slope is 0.5. What is the total slope?
2. A dropped neuron's incoming gradient is 0.4. What gradient passes back?
3. Why do batch norm's input gradients add up to 0?

### Answers

1. 1.5.
2. 0.
3. Shifting all inputs equally changes no output, so the loss cannot change in that direction.

## Try next

- [Types of backpropagation and other ways to train](09-types-of-backpropagation-and-other-ways-to-train.md)
