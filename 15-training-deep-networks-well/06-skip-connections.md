# Skip connections

- **Category**: Training deep networks well
- **Graphs used**: none.
- **Prerequisites**: [Vanishing and exploding gradients](../14-backpropagation/10-vanishing-and-exploding-gradients.md)
- **Code file**: [06-skip-connections.py](../code/15-training-deep-networks-well/06-skip-connections.py)

## The idea in plain words

Deeper networks should be able to learn more. In practice, plain very deep networks often learn **less**, because their gradients vanish on the way back.

A **skip connection**, also called a residual connection, adds a layer's input to its output:

```
output = input + layer(input)
```

The layer only has to learn a **correction** to its input. And on the way back, the gradient can flow straight along the skip, without being multiplied down. This idea, from ResNet in 2015, made networks with hundreds of layers trainable.

## The example we will use

The shared data, and a deep, narrow network: 2 inputs, **20 hidden rooms of 16 neurons**, and one output. The starting weights are set to **0.3 times** the He size, a little too small, which makes the problem visible. Learning rate 0.05, 3000 steps.

Trained twice: plain, and with a skip around every hidden layer after the first.

## The equation, piece by piece

```
plain:    a(k) = relu( a(k - 1) W + b )
residual: a(k) = a(k - 1) + relu( a(k - 1) W + b )
```

The backward pass through a residual layer:

```
gradient at a(k - 1) = gradient at a(k)  +  gradient through the layer
```

## The derivation

1. In a plain network, the gradient reaching layer 1 is a product of one factor per layer.
2. With small starting weights, each factor is below 1, and 20 of them multiply to almost nothing.
3. With skips, each factor becomes 1 plus the layer's own factor. A product of numbers near 1 stays near 1.
4. So the first layers receive a usable gradient, and the whole network can learn.

A second view: if a layer is not useful, it can learn to output 0, and the skip passes its input unchanged. Adding layers can then never make the network worse in principle.

## Walkthrough with numbers

### The gradient at the start

The average size of the gradient reaching the first layer, as a power of 10:

- Plain: **-12.9**, that is about 0.0000000000001
- With skips: **-1.5**, about 0.03

The plain network's first layer receives essentially nothing.

### Training

At steps 0, 1000, 2000 and 3000, the training loss, training accuracy and validation accuracy.

Plain:

- 0.693, 0.58, 0.547
- **0.688, 0.55, 0.529**
- 0.688, 0.55, 0.529
- 0.688, 0.55, 0.529

It is stuck. A loss of 0.693 is ln(2): guessing 50 percent for every point. Its accuracy of 0.529 is just the share of the larger class.

With skip connections:

- 0.676, 0.55, 0.529
- **0.047, 0.98, 0.896**
- 0.037, 0.98, 0.885
- 0.03, 0.98, 0.886

The same depth and the same starting weights, and it learns quickly.

## The code

The skip lines in `tinynet.py`:

```python
if skip and new.shape == a.shape:
    new = a + new
```

In Keras, with the Functional style: `out = layers.Add()([x, layers.Dense(16, activation="relu")(x)])`. In PyTorch, inside `forward`: `return x + self.layer(x)`. When the shapes differ, a 1 by 1 convolution or a dense layer on the skip path makes them match.

## What the sighted picture shows

A tall column of layer boxes. Beside each box, a curved arrow leaves just before it and rejoins just after it at a plus sign, like a bypass road around every town.

## When it goes wrong

- **Shapes that differ** across the skip. Add a projection.
- **Exploding values** if every residual branch adds a lot. Scale the branch down, or start its last weights at zero, or use normalisation.
- **Too few layers** to need it: skips help most in deep networks.

## The most important line

```python
extra = da if skip and acts[i].shape == acts[i - 1].shape else 0.0
```

On the way back, the gradient keeps a copy that skips the layer entirely.

## Mental model to keep

### As a picture

A tall building with a staircase and a lift. The staircase is the layers, where each floor can slow you down. The lift is the skip connections: messages from the top floor reach the ground floor directly, even if the stairs are crowded.

### As a rule, without a picture

Output = input + layer(input). Backward: gradient = gradient + gradient through the layer. Gradients near 1 per layer instead of below 1. Deep networks become trainable.

## If you get confused, explore it by touch

Pass a ball down a line of 20 people, each of whom drops it half the time: it rarely reaches the end. Now give each person a second, direct chute to the next person. The ball nearly always arrives.

## Check yourself

1. A layer's own slope is 0. What is the slope through a residual block?
2. And if the layer's slope is 0.5?
3. Why was the plain network's loss stuck at 0.693?

### Answers

1. 1.
2. 1.5.
3. Its gradients vanished, so it never moved from guessing 50 percent.

## Try next

- [Transfer learning and fine-tuning](07-transfer-learning-and-fine-tuning.md)
