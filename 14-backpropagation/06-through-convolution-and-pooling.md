# Through convolution and pooling

- **Category**: Backpropagation
- **Graphs used**: none. Signals are given as lists of numbers.
- **Prerequisites**: [Backpropagation in matrix form](03-backpropagation-in-matrix-form.md)
- **Code file**: [06-through-convolution-and-pooling.py](../code/14-backpropagation/06-through-convolution-and-pooling.py)

## The idea in plain words

A **convolution** slides a small set of weights, the **kernel**, along the input, computing a weighted sum at each position. The same kernel weights are used at every position: they are **shared**.

On the way back:

- A shared weight was used many times, so its gradient is the **sum** over every position where it was used.
- Each input value took part in several sums, so its gradient also adds up contributions from each.

**Pooling** shrinks a signal:

- **Max pooling** keeps the largest value in each window. Only that winner gets the gradient back; the others get 0.
- **Average pooling** keeps the average. The gradient is shared equally.

Convolutional networks are covered in their own category; this file only looks at the backward pass.

## The example we will use

A one-dimensional input of five values: **1, 2, -1, 3 and 0.5**. A kernel of two weights: **0.5 and -1**.

The gradients arriving from above at the four outputs: **1, 0.5, -1 and 2**.

## The equation, piece by piece

```
output i = k1 * x(i) + k2 * x(i + 1)
dL/dk_j = sum over positions i of (gradient at output i) * x(i + j - 1)
dL/dx_p = sum over outputs i that used x_p of (gradient at output i) * (the kernel weight that touched x_p)
```

## The derivation

1. Each output is a sum, so each weight's local slope is the input it multiplied at that position.
2. k1 is used at all four positions. By the chain rule, the paths add: one term per position.
3. The same for inputs: x2 is touched by k2 at position 1 and by k1 at position 2, so its gradient has two terms.

## Walkthrough with numbers

### Forward

Outputs:

- 0.5 times 1 - 1 times 2 = **-1.5**
- 0.5 times 2 - 1 times -1 = **2**
- 0.5 times -1 - 1 times 3 = **-3.5**
- 0.5 times 3 - 1 times 0.5 = **1**

### Kernel gradients

- k1: 1 times 1 + 0.5 times 2 + (-1) times (-1) + 2 times 3 = **9**
- k2: 1 times 2 + 0.5 times (-1) + (-1) times 3 + 2 times 0.5 = **-0.5**

Each kernel weight was used at **4** positions, so each gradient has 4 terms. The nudge test gives **9** and **-0.5**.

### Input gradients

**0.5, -0.75, -1, 2 and -2**. For example, the second input, 2, was touched by k2 at position 1, giving 1 times -1, and by k1 at position 2, giving 0.5 times 0.5: together -0.75.

### Pooling

Values **1, 5, 3 and 2**, pooled in pairs:

- Max pooling: **5** and **3**. Gradients of 0.7 and -0.4 arrive. They go only to the winners: **0, 0.7, -0.4 and 0**.
- Average pooling: **3** and **2.5**. The gradients are split in half: **0.35, 0.35, -0.2 and -0.2**.

## The code

```python
def conv(x, k):
    return [sum(k[j] * x[i + j] for j in range(len(k))) for i in range(len(x) - len(k) + 1)]


def L(k):
    return sum(g * y for g, y in zip(G, conv(X, k)))
```

In deep learning libraries, the backward pass of a convolution is itself a convolution, with the kernel flipped, and is handled automatically.

## What the sighted picture shows

A strip of input cells with the kernel drawn as a small window sliding along it, one arrow from the window to each output cell. On the way back, arrows from every output cell return to the same two kernel weights, showing them collect gradients from all positions.

## When it goes wrong

- **Forgetting to add** the contributions of a shared weight.
- **Max pooling ties.** Libraries send the gradient to one of the tied values.
- **Strides and padding.** They change which inputs each output touches, and so which terms appear. Shapes must be tracked carefully.

## The most important line

```python
gk = [sum(G[i] * X[i + j] for i in range(len(G))) for j in range(len(K))]
```

A shared weight collects blame from everywhere it was used.

## Mental model to keep

### As a picture

One stamp pressed along a row of paper, leaving a print at each place. If the prints were judged, the stamp gets the combined judgement of all its prints. For max pooling, only the winner of each contest hears the result.

### As a rule, without a picture

Shared weight gradient: sum over positions of incoming gradient times the input it touched. Input gradient: sum over the outputs it fed. Max pooling: gradient to the winner only. Average pooling: shared equally.

## If you get confused, explore it by touch

Lay five cards for the input in a row and slide a two-card window along them. At each position, tap the two cards under the window. Count how many times each card was tapped: those are the terms in its gradient.

## Check yourself

1. A kernel weight is used at three positions, with incoming gradient 1 and inputs 2, 3 and 4. What is its gradient?
2. In max pooling of (4, 9), a gradient of 1 arrives. Where does it go?
3. Why do shared weights add their gradients?

### Answers

1. 9.
2. All to the 9.
3. The same weight affects the loss through every position, and the chain rule adds the paths.

## Try next

- [Through time](07-through-time.md)
