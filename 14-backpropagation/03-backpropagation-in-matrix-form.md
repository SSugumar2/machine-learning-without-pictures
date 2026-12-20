# Backpropagation in matrix form

- **Category**: Backpropagation
- **Graphs used**: none. Tables are given row by row.
- **Prerequisites**: [Backpropagation through a two-layer network](02-backpropagation-through-a-two-layer-network.md), [Matrices](../00-foundations/11-matrices.md)
- **Code file**: [03-backpropagation-in-matrix-form.py](../code/14-backpropagation/03-backpropagation-in-matrix-form.py)

## The idea in plain words

Writing every wire by name does not scale. Real networks do the same steps with **tables**: one table multiplication handles every wire of a layer, and every example of a batch, at once.

The trick is to track **shapes**. Every gradient has the same shape as the thing it is the gradient of, and that tells you which table to turn around and in which order to multiply.

## The example we will use

The same 2-2-2 network as before, now with a batch of **two** examples:

- Example 1: inputs 0.05 and 0.1, targets 0.01 and 0.99
- Example 2: inputs 0.2 and 0.4, targets 0.5 and 0.5

The loss is the average over the batch.

## The equation, piece by piece

Forward:

```
H = sigmoid(X W1 + b1)       X is 2 by 2, W1 is 2 by 2, H is 2 by 2
O = sigmoid(H W2 + b2)
L = average over examples of 0.5 * sum of (O - T)^2
```

Backward:

```
dO  = (O - T) * O * (1 - O) / N        same shape as O
gW2 = H^T dO                           same shape as W2
gb2 = dO added down the rows
dH  = (dO W2^T) * H * (1 - H)          same shape as H
gW1 = X^T dH                           same shape as W1
gb1 = dH added down the rows
```

- **N** is the number of examples.
- * here means cell by cell; the plain products are table products.

## The derivation

Why gW2 = H^T dO:

1. One cell of W2, row i and column j, is the wire from hidden neuron i to output j.
2. Its gradient, for one example, is h_i times the signal at output j.
3. Over the batch, add these up: the sum over examples of H[example, i] times dO[example, j].
4. That sum is exactly the (i, j) cell of H^T dO.

The same reasoning gives dH = dO W2^T and gW1 = X^T dH.

## Walkthrough with numbers

### Shapes

X, W1, H, W2 and O are all **2 by 2** here. dO, gW2, dH and gW1 are also 2 by 2.

### Forward

- H, row by row: **0.59327, 0.596884** and **0.613014, 0.627148**
- O: **0.751365, 0.772928** and **0.755363, 0.777549**
- Average loss: **0.184746**

The first rows match the two-layer walkthrough exactly: it is the same first example.

### Gradients

- gW1: **0.001236, 0.001363, 0.002473, 0.002726**
- gW2: **0.055547, 0.003413, 0.056131, 0.003684**
- gb1: **0.009472, 0.010547**; gb2: **0.092844, 0.004954**

The nudge test, one cell at a time, gives the same values.

### The batch is an average

The top-left cell of gW2, from each example alone: **0.082167** and **0.028927**. Their average is **0.055547**, the batch value. The 0.082167 is the h1-o1 gradient from [Backpropagation through a two-layer network](02-backpropagation-through-a-two-layer-network.md).

## The code

```python
def forward(W1, b1, W2, b2):
    H = sigmoid(X @ W1 + b1)
    O = sigmoid(H @ W2 + b2)
    return H, O, float(0.5 * ((O - T) ** 2).sum() / N)
```

The backward lines are written out in the code file. In PyTorch and TensorFlow, these same table operations are what `loss.backward()` and `tape.gradient` perform.

## What the sighted picture shows

Rectangles for each table, labelled with their shapes, placed side by side to show which multiply together. The backward pass shows the same rectangles, some turned on their side to mark the transposes.

## When it goes wrong

- **Shape errors.** If a product will not fit, a transpose is missing or in the wrong place.
- **Sum or average.** Decide whether the loss sums or averages over the batch, and be consistent, or the learning rate means something different.
- **Biases.** Their gradients add over the batch rows.

## The most important line

```python
dH = dO @ W2.T * H * (1 - H)
```

One line sends the blame back through a whole room, for a whole batch.

## Mental model to keep

### As a picture

Instead of passing notes person to person, each room hands the next room a single spreadsheet. On the way back, the spreadsheet of blame is multiplied by the same wiring table, turned around.

### As a rule, without a picture

dO = (O - T) O (1 - O) / N. gW = (input to the layer)^T times its signal. Signal one room back = signal times W^T times the local slope. Each gradient has the shape of what it belongs to.

## If you get confused, explore it by touch

Cut out paper rectangles with the shapes written on them: 32 by 10 and 32 by 5, say. Try to put them side by side so the inner numbers match. Turning one around, 10 by 32 against 32 by 5, makes it fit, giving 10 by 5.

## Check yourself

1. An input to a layer is 32 by 10 and the signal is 32 by 5. What is the shape of the weight gradient?
2. Why is it the input turned around, times the signal?
3. Two examples give gradients 0.08 and 0.02 for one weight. What is the averaged batch gradient?

### Answers

1. 10 by 5.
2. Each weight's gradient adds, over examples, its input value times its output signal.
3. 0.05.

## Try next

- [Computational graphs and automatic differentiation](04-computational-graphs-and-automatic-differentiation.md)
