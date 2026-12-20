# Momentum

- **Category**: Gradient descent and optimisers
- **Graphs used**: none. The path is given as lists.
- **Prerequisites**: [The learning rate](03-the-learning-rate.md), [The shape of a cost surface](../00-foundations/20-the-shape-of-a-cost-surface.md)
- **Code file**: [05-momentum.py](../code/05-gradient-descent-and-optimisers/05-momentum.py)

## The idea in plain words

Plain gradient descent has no memory. At every step it asks "which way is down?" and forgets everything before. In a narrow ravine it jumps from wall to wall.

Momentum gives it a memory. It keeps a **speed**, which collects the slopes. If they keep pointing the same way, the speed grows. If they keep changing sides, they cancel each other.

There are two types:

- **Classical momentum:** slope here, then move.
- **Nesterov momentum:** first look where the speed will carry you, and take the slope there.

## The example we will use

**One knob:** `cost = (w - 3)^2`, start 0, rate 0.1, memory 0.9.

**The ravine:** `cost = x^2 + 25y^2`, start (10, 1). It is steep along y and gentle along x.

## The equation, piece by piece

```
speed = memory * speed + slope
w     = w - rate * speed
```

**Read aloud:** "the new speed is the memory times the old speed, plus the slope. Then w moves by minus the rate times the speed."

- **memory**, usually written beta, is the part of the old speed that is kept. 0.9 is common.
- With memory = 0 it is plain gradient descent.

**Nesterov** changes only the place where the slope is measured:

```
ahead = w - rate * memory * speed
speed = memory * speed + slope at "ahead"
w     = w - rate * speed
```

LaTeX: `v \leftarrow \beta v + \nabla J, \quad \theta \leftarrow \theta - \eta v`

## The derivation

How fast can it become on a steady slope?

1. Let the slope always be 1. The speeds are 1, then 1.9, 2.71, 3.439, 4.095, and so on.
2. Write out the third: `1 + 0.9 + 0.9^2`. The newest slope counts fully, the one before it 0.9, and the one before that 0.81.
3. When the speed stops growing, the old and new speeds are equal: `s = 0.9*s + 1`.
4. Take 0.9 s from both sides: `0.1*s = 1`, so `s = 10`.
5. In letters: **`1 / (1 - memory)`**.

So with a memory of 0.9 the steps can become 10 times as long, and with 0.99 even 100 times. That is why a smaller learning rate is often used together with momentum.

On a **zigzag** slope of 1, -1, 1, -1, the speeds are 1, -0.1, 0.91, -0.18, 0.84, -0.25. They stay small. The direction that keeps changing gets no support.

## Walkthrough with numbers

### One knob

- **Step 1.** Slope -6. Speed -6. w = 0.6. The same as without momentum.
- **Step 2.** Slope -4.8. Speed 0.9 times -6, minus 4.8 = **-10.2**. w = 0.6 + 1.02 = **1.62**. Plain descent was only at 1.08.
- **Step 3.** Slope -2.76. Speed -11.94. w = **2.814**.
- **Step 4.** Slope -0.372, almost nothing. But the speed is still -11.118. w = **3.926**. It has run **past the goal**.

Now the slope is positive and slows it down. The highest point is 5.127. Then it turns round, swings back, and comes to rest after several swings. After 60 steps it is at 3.109.

So in a simple valley, momentum is not better. It is even a nuisance.

### Nesterov on the same valley

The weights are 0.6, 1.512, 2.466, 3.26, 3.78, 3.998. It also passes the goal, but less far. And after 60 steps it is at **3.000**. Because it measures the slope ahead of itself, it begins to brake earlier.

### In the ravine

All with rate 0.02, and momentum with a memory of 0.7.

How to read this table: each row is a method, and the columns give the cost after 10, 50 and 100 steps. The first row says: without momentum the cost is 44.2 after 10 steps.

| method | 10 steps | 50 steps | 100 steps |
|---|---|---|---|
| plain | 44.2002 | 1.687 | 0.0285 |
| momentum | 6.6442 | 0.0000 | 0.0000 |
| Nesterov | 8.1086 | 0.0000 | 0.0000 |

Here momentum wins clearly. Along x the slope always points the same way, so the speed grows. That was exactly the slow direction.

## The code

```python
def momentum(gradient, weights, rate, memory, steps):
    speed = [0.0] * len(weights)
    path = [tuple(weights)]
    for _ in range(steps):
        slopes = gradient(*weights)
        speed = [memory * v + g for v, g in zip(speed, slopes)]
        weights = [w - rate * v for w, v in zip(weights, speed)]
        path.append(tuple(weights))
    return path


def nesterov(gradient, weights, rate, memory, steps):
    speed = [0.0] * len(weights)
    path = [tuple(weights)]
    for _ in range(steps):
        ahead = [w - rate * memory * v for w, v in zip(weights, speed)]
        slopes = gradient(*ahead)
        speed = [memory * v + g for v, g in zip(speed, slopes)]
        weights = [w - rate * v for w, v in zip(weights, speed)]
        path.append(tuple(weights))
    return path
```

In PyTorch: `SGD(momentum=0.9)`, and `nesterov=True` for the second type. Some books write the speed with an extra factor, `memory * speed + (1 - memory) * slope`. Then the limit is 1 and not 10, and the learning rate must be larger to give the same steps.

## What the sighted picture shows

A contour map with long thin rings. Plain descent makes a zigzag with many sharp teeth. With momentum the teeth become smaller, and the path turns into a long sweep along the ravine. On a simple U-shaped valley, a ball rolls through the bottom, up the other side, and back.

## When it goes wrong

- **It swings around the goal for a long time.** Lower the memory or the rate, or use Nesterov.
- **Momentum was added, and now the training explodes.** The steps are up to 10 times as long. Make the rate smaller.
- **The speed is not reset or saved.** If you load a model and go on with the training, load the state of the optimiser too.

## The most important line

```python
speed = [memory * v + g for v, g in zip(speed, slopes)]
```

Keep most of the old speed, and add the new slope. All of momentum is in this line.

## Mental model to keep

### As a picture

Push a loaded shopping trolley. At first it moves slowly, but if you keep pushing the same way, it becomes fast. Small pushes from the side, left, right, left, right, hardly change its way. And when you reach the shelf that you wanted, it does not stop at once. It rolls past. Nesterov is a person who begins to brake before reaching the shelf.

### As a rule, without a picture

Speed = memory times old speed, plus slope. Steady slopes add up to 1 / (1 - memory) times the slope. Changing slopes cancel.

## If you get confused, explore it by touch

Roll a marble and a small piece of cloth down the same slanted tray with a shallow groove. The cloth stops when you stop pushing. The marble keeps going, and runs up the other side.

## Check yourself

1. What is the largest speed for a steady slope of 1, with memory 0.8?
2. The old speed is 4, the memory is 0.5 and the slope is 2. What is the new speed?
3. In which kind of ground does momentum help most?

### Answers

1. 1 divided by 0.2 = 5.
2. 2 + 2 = 4.
3. In a ravine, and on long gentle slopes.

## Try next

- [AdaGrad and AdaDelta](06-adagrad-and-adadelta.md)
