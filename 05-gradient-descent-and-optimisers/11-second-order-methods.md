# Second-order methods

- **Category**: Gradient descent and optimisers
- **Graphs used**: none.
- **Prerequisites**: [The shape of a cost surface](../00-foundations/20-the-shape-of-a-cost-surface.md), [Matrices](../00-foundations/11-matrices.md)
- **Code file**: [11-second-order-methods.py](../code/05-gradient-descent-and-optimisers/11-second-order-methods.py)

## The idea in plain words

Gradient descent knows the slope, but not how quickly the slope changes. So somebody has to choose the learning rate.

Second-order methods also use the **bending**, the second derivative. If you know the slope and the bending, you can calculate where the bottom should be, and jump there directly. This often needs only a few steps. The price is a lot of calculation and memory.

You meet these names in scikit-learn, for example in logistic regression: `newton-cg`, `lbfgs`, `newton-cholesky`.

## The example we will use

**One knob:** `cost = e^w - 2w`. The slope is `e^w - 2` and the bending is `e^w`. The lowest point is at the natural log of 2, which is **0.69315**. We start at 0.

**The ravine:** `x^2 + 25y^2`, from (10, 1).

## The equation, piece by piece

### Newton's method

```
w_new = w - slope / bending
```

**Read aloud:** "new w equals w minus the slope divided by the bending."

Compare it with gradient descent: the learning rate has been replaced by **1 / bending**. Where the valley bends strongly, the step is short. Where it is nearly flat, the step is long.

With many weights the bending is the Hessian matrix, H, and dividing becomes multiplying by its inverse:

```
weights_new = weights - inverse of H * gradient
```

LaTeX: `\theta \leftarrow \theta - H^{-1} \nabla J`

### Quasi-Newton

The bending is **guessed** from two slopes:

```
bending is about (slope now - slope before) / (w now - w before)
```

- **BFGS** does this for a whole matrix and improves its guess at every step. The letters are the names of four people.
- **L-BFGS** stores only the last few moves and slopes in place of the matrix. L means "limited memory".

### Conjugate gradient

It walks in a few directions that do not spoil each other, and goes exactly the right distance along each one. It never needs the whole matrix, only the product of H with a vector. **Newton-CG** uses it to find the Newton step.

### Natural gradient

It asks not "how far did the weights move?" but "**how much did the predictions change?**", measured with the KL divergence. For this it divides by the Fisher information in place of the Hessian.

## The derivation

1. Near the present place, replace the cost by a parabola (Taylor): `cost(w + d) = cost + slope*d + 0.5*bending*d^2`.
2. Where is the lowest point of this parabola? Its slope for d is `slope + bending*d`.
3. Set it to 0: `bending * d = -slope`.
4. Divide: **`d = -slope / bending`**.

If the cost really is a parabola, the guess is perfect, and one step is enough. If it is not, we are nearer, and we do it again.

## Walkthrough with numbers

### Newton on e^w - 2w

- **Start** w = 0. Slope 1 - 2 = -1. Bending 1. New w: 0 + 1 = **1**.
- **Step 2.** Slope 0.7183. Bending 2.7183. New w: 1 - 0.2642 = **0.73576**.
- **Step 3.** Slope 0.0871. Bending 2.0871. New w: **0.69404**.
- **Step 4.** **0.69315**. Correct to five places.

Gradient descent with rate 0.1 is at 0.3378 after 4 steps and at 0.6807 after 20.

### Quasi-Newton on the same cost

It begins with two places, 0 and 1. Then it goes to 0.58198, 0.67669, 0.69408 and 0.69314. A little slower than Newton, but the bending was never calculated.

### The ravine

The Hessian has 2 and 50 on its diagonal. The gradient at (10, 1) is (20, 50).

- x: 10 - 20 divided by 2 = **0**
- y: 1 - 50 divided by 50 = **0**

**One step**, and we are at the bottom. Each direction was divided by its own bending, so the ravine was no problem at all.

Conjugate gradient needs two steps: (10, 1), then (9.539, -0.153), then (0, 0). For a parabola with n weights it needs at most n steps.

### A danger: going uphill

Remember the cost with two valleys, `x^4 - 4x^2 + x`. Start at 0.3, between the valleys. There the slope is -1.292 and the bending is **-6.92**, negative.

- Newton goes 0.3, 0.113, 0.126, 0.126.

It stopped at 0.126, the **top of the hill**. Newton looks for a place where the slope is 0, and it does not care whether that is a bottom or a top.

### The memory

With one million weights, the Hessian has a million times a million numbers: 1 followed by 12 zeros. L-BFGS with the last 10 moves and slopes stores 20 million. That is the difference between impossible and easy.

### Why natural gradient makes sense

A probability goes from 0.50 to 0.51: the KL divergence is 0.00020. Another goes from 0.98 to 0.99: it is 0.00391, about 20 times as much. Both moved by 0.01, but the second change matters much more. From "wrong once in 50" to "wrong once in 100" is a big difference. The Fisher information knows this: it is 4 at 0.5 and 51 at 0.98.

## The code

```python
def newton(slope, bending, w, steps):
    path = [w]
    for _ in range(steps):
        w = w - slope(w) / bending(w)
        path.append(w)
    return path


def secant(slope, w_old, w, steps):
    """Quasi-Newton with one knob: guess the bending from two slopes."""
    path = [w_old, w]
    for _ in range(steps):
        guess = (slope(w) - slope(w_old)) / (w - w_old)
        w_old, w = w, w - slope(w) / guess
        path.append(w)
    return path


def conjugate_gradient(start):
    """Lowest point of x^2 + 25y^2."""
    H = (2.0, 50.0)
    p = list(start)
    left = [-h * v for h, v in zip(H, p)]
    way = left[:]
    path = [tuple(p)]
    for _ in range(2):
        hw = [h * d for h, d in zip(H, way)]
        size = sum(a * a for a in left)
        far = size / sum(a * b for a, b in zip(way, hw))
        p = [a + far * b for a, b in zip(p, way)]
        left = [a - far * b for a, b in zip(left, hw)]
        mix = sum(a * a for a in left) / size
        way = [a + mix * b for a, b in zip(left, way)]
        path.append(tuple(p))
    return path
```

SciPy has all of these in `scipy.optimize.minimize`, with `method="BFGS"`, `"L-BFGS-B"` or `"Newton-CG"`.

## What the sighted picture shows

The real cost curve, and a dotted parabola that touches it at the present place. The bottom of the parabola is the next place. There a new parabola is drawn, and so on. After three or four of them, the parabola and the curve have the same bottom.

## When it goes wrong

- **The bending is negative or 0.** Newton goes to a hill, or jumps to the other end of the world. Real programs check for this, add something to the bending, or make the step shorter.
- **Mini-batches.** The noise disturbs the guess of the bending. This is why deep learning mostly stays with Adam and SGD.
- **"lbfgs failed to converge" in scikit-learn.** Scale the inputs first, then raise `max_iter`.

## The most important line

```python
w = w - slope(w) / bending(w)
```

The valley itself tells us how far to go. No learning rate is needed.

## Mental model to keep

### As a picture

You throw a ball into a basket that you cannot see, and a friend tells you the result. Gradient descent hears only "too short" and throws a little further each time. Newton hears "too short by 2 metres, and each bit of strength adds half a metre", and calculates the right throw.

### As a rule, without a picture

Newton: slope divided by bending. Quasi-Newton: guess the bending from the change of the slope. L-BFGS: remember only the last few changes. Small or medium problems with all the data at once: second order. Huge networks with mini-batches: first order.

## If you get confused, explore it by touch

Bend a thin ruler and a thick one with the same force. The thin one bends a lot. If you know how stiff a ruler is, you know how hard to push for a wanted result. The bending of the cost is such a stiffness.

## Check yourself

1. At w = 4 the slope is 12 and the bending is 6. Where does Newton go?
2. For which kind of cost does Newton need only one step?
3. Why is L-BFGS possible for a million weights, and Newton is not?

### Answers

1. 4 - 2 = 2.
2. For a perfect parabola.
3. Newton needs a table of a million times a million numbers. L-BFGS keeps only a few lists of a million.

## Try next

- [Gradient clipping](12-gradient-clipping.md)
