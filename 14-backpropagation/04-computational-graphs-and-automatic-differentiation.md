# Computational graphs and automatic differentiation

- **Category**: Backpropagation
- **Graphs used**: a computational graph, given as a list of steps.
- **Prerequisites**: [Backpropagation through one neuron](01-backpropagation-through-one-neuron.md), [The chain rule](../00-foundations/08-the-chain-rule.md)
- **Code file**: [04-computational-graphs-and-automatic-differentiation.py](../code/14-backpropagation/04-computational-graphs-and-automatic-differentiation.py)

## The idea in plain words

Nobody writes backpropagation by hand for real networks. Libraries do it automatically. They record every small operation as a node in a **computational graph**: what was computed, and from what. Each operation knows its own local slope. Then the chain rule runs through the graph.

There are two ways:

- **Forward mode:** carry each value together with its slope with respect to **one** chosen input, from the start to the end.
- **Reverse mode:** first compute all values, then send the gradient of **one** output back to **all** inputs. This is backpropagation.

A network has millions of inputs, its weights, and one output, the loss. Reverse mode gets every gradient in one backward pass, which is why every deep learning library uses it.

## The example we will use

f(x, y) = x times y + sin(x), at x = **2** and y = **3**.

As a list of steps:

1. a = x times y
2. b = sin(x)
3. f = a + b

## The equation, piece by piece

Local slopes:

- For a = x times y: da/dx = y and da/dy = x.
- For b = sin(x): db/dx = cos(x).
- For f = a + b: df/da = 1 and df/db = 1.

Reverse mode, starting with df/df = 1:

```
grad of a = 1,  grad of b = 1
grad of x = grad of a * y + grad of b * cos(x)
grad of y = grad of a * x
```

Forward mode, seeding x with slope 1 and y with slope 0, uses **dual numbers**: (value, slope), with

```
(u, u') + (v, v') = (u + v, u' + v')
(u, u') * (v, v') = (u v, u' v + u v')
sin(u, u')       = (sin u, cos u * u')
```

## The derivation

Why reverse mode needs only one pass for all inputs:

1. Every node's gradient is the sum, over the nodes that use it, of their gradient times the local slope.
2. Visiting nodes in reverse order guarantees that, when a node is reached, all nodes that use it are already done.
3. Each node is visited once. So one backward pass costs about as much as one forward pass, however many inputs there are.

Forward mode, by contrast, needs one pass for each input: 1000 inputs need 1000 passes.

## Walkthrough with numbers

### Forward values

- a = 2 times 3 = **6**
- b = sin(2) = **0.9093**
- f = **6.9093**

### Reverse mode

- df/dx = 3 + cos(2) = **2.5839**. x is used twice, in a and in b, so its two paths add.
- df/dy = 2 = **2**

By hand, y + cos(x) and x: the same. The nudge test: **2.5839** and **2**.

### Forward mode

- Seeding x: the slope that comes out is **2.5839**.
- Seeding y: **2**.

Two passes for two inputs.

## The code

```python
import math


class Value:
    """A number that remembers how it was made, so it can send gradients back."""

    def __init__(self, data, parents=(), op=""):
        self.data, self.grad, self.parents, self.op = data, 0.0, parents, op
        self.back = lambda: None

    def __add__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data + other.data, (self, other), "+")

        def back():
            self.grad += out.grad
            other.grad += out.grad
        out.back = back
        return out

    def __mul__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data * other.data, (self, other), "*")

        def back():
            self.grad += other.data * out.grad
            other.grad += self.data * out.grad
        out.back = back
        return out

    def sin(self):
        out = Value(math.sin(self.data), (self,), "sin")

        def back():
            self.grad += math.cos(self.data) * out.grad
        out.back = back
        return out

    def backward(self):
        order, seen = [], set()

        def visit(v):
            if id(v) not in seen:
                seen.add(id(v))
                for p in v.parents:
                    visit(p)
                order.append(v)
        visit(self)
        self.grad = 1.0
        for v in reversed(order):
            v.back()
```

The `Value` class is a tiny automatic differentiation engine: every operation creates a new `Value` that remembers its parents and a small `back` function with its local slope.

In PyTorch: tensors created with `requires_grad=True` record the graph, and `f.backward()` fills each `.grad`. In TensorFlow: operations inside `with tf.GradientTape() as tape:` are recorded, and `tape.gradient(f, [x, y])` returns the gradients. JAX offers `jax.grad` for reverse mode and `jax.jvp` for forward mode. None of these are run here.

## What the sighted picture shows

A diagram of small boxes, one per operation, with arrows from x and y into a multiply box and from x into a sine box, then both into an add box. Forward values are written on the arrows going right; gradients on the arrows going back left.

## When it goes wrong

- **Operations the library cannot see**, such as converting to a plain number in the middle. The graph is broken and gradients stop.
- **Gradients that add up across steps.** In PyTorch, `.grad` accumulates; reset it each step with `optimizer.zero_grad()`.
- **Memory.** Reverse mode must store every forward value until the backward pass.
- **Functions with no slope**, such as rounding: their gradient is 0 or undefined. See [Types of backpropagation and other ways to train](09-types-of-backpropagation-and-other-ways-to-train.md).

## The most important line

```python
self.grad += other.data * out.grad
```

Every operation passes back its local slope times the gradient that reached it, and uses add, because a value may be used more than once.

## Mental model to keep

### As a picture

A recipe card written while cooking: every step noted with what went into it. To find how much each ingredient affected the taste, start at the finished dish and read the card backwards, step by step.

### As a rule, without a picture

Record every operation and its inputs. Forward: compute values. Backward: start with 1 at the output, visit nodes in reverse, and add local slope times incoming gradient to each input. One backward pass gives all gradients.

## If you get confused, explore it by touch

Write each step on a card and lay them in order. Put a bead on the last card. Walk back, and at each card move beads to the cards it came from, multiplied by its slope. A card used twice receives beads twice.

## Check yourself

1. For f = x times y at x = 4 and y = 1, what are df/dx and df/dy?
2. For g = x times x at x = 4, using the two-path rule, what is dg/dx?
3. Why does deep learning use reverse mode?

### Answers

1. 1 and 4.
2. 4 + 4 = 8.
3. There is one loss and millions of weights; reverse mode finds all their gradients in one pass.

## Try next

- [Through softmax and cross-entropy](05-through-softmax-and-cross-entropy.md)
