# Gradient descent by amount of data

- **Category**: Gradient descent and optimisers
- **Graphs used**: one, described in words. x is the step, and y is the weight.
- **Prerequisites**: [Gradient descent with one knob, then two](01-gradient-descent-with-one-knob-then-two.md)
- **Code file**: [02-gradient-descent-by-amount-of-data.py](../code/05-gradient-descent-and-optimisers/02-gradient-descent-by-amount-of-data.py)

## The idea in plain words

To calculate the true slope of the cost, you need every example. With ten million examples, that is a lot of work for a single step.

There are three types of gradient descent. They differ in one thing only: **how many examples do you look at before you take a step?**

- **Batch:** all of them.
- **Stochastic:** only one. "Stochastic" means random.
- **Mini-batch:** a small group, such as 32. Nearly everyone uses this one.

## The example we will use

Four examples, and a model with one weight: `y_pred = w * x`.

- Example 1: x = 1, y = 3
- Example 2: x = 2, y = 3
- Example 3: x = 3, y = 7
- Example 4: x = 4, y = 7

The best weight for all four together is **1.933**. We start at w = 0, with a rate of 0.02.

Three words that you need:

- **Batch size:** how many examples are used for one step.
- **Iteration:** one step.
- **Epoch:** one pass through all the data.

## The equation, piece by piece

```
gradient = (1/b) * sum of 2 * (w*x_i - y_i) * x_i, over the b examples of this batch
w_new    = w - rate * gradient
```

**Read aloud:** "the gradient is the average, over the examples in this batch, of two times the error times x."

- **b** is the batch size. For batch gradient descent it is 4 here, for stochastic 1, and for mini-batch we take 2.

The update itself is the same in all three types.

## The derivation

Is it allowed to use only a part of the data? Look at the gradient of each example at w = 0.

1. The four separate gradients are -6, -12, -42 and -56.
2. Their average is -116 divided by 4 = **-29**.
3. The gradient of the full batch is also **-29**, because the cost is an average, and the slope of an average is the average of the slopes.
4. So if you pick an example **by chance**, its gradient is right **on average**. A single one may be far off, but the errors have no preferred direction.
5. The same holds for groups. The first pair gives -9 and the second -49. Their average is -29.

A wrong but cheap direction, many times, is better than a perfect but expensive direction, once.

## Walkthrough with numbers

One epoch of each type, starting from w = 0.

### Batch: one step

- Gradient -29. New w: **0.58**.

One epoch, one step.

### Stochastic: four steps

- Example 1: gradient -6. w = 0.12.
- Example 2: gradient -11.04. w = 0.341.
- Example 3: gradient -35.866. w = 1.058.
- Example 4: gradient -22.14. w = **1.501**.

One epoch, four steps. It is already much nearer to 1.933, with the same amount of data.

### Mini-batch of 2: two steps

- Examples 1 and 2: gradient -9. w = 0.18.
- Examples 3 and 4: w = **1.07**.

### The end of the training

After many epochs something else becomes visible. Where does w stay?

- Batch: exactly at **1.933**.
- Mini-batch: it moves between **1.931 and 1.945**.
- Stochastic: it moves between **1.827 and 2.009**.

Why does the stochastic type not come to rest? At the best w, the single gradients are -2.133, 3.467, -7.2 and 5.867. They add up to 0, but each alone is not 0. Every example pulls the weight a little towards its own wish. Larger groups cancel this noise better. A falling learning rate cures it.

### How many steps in an epoch?

With 1000 examples:

- batch: 1 step
- mini-batch of 50: 20 steps
- stochastic: 1000 steps

### Gradient accumulation

You want a batch of 4, but the memory holds only 2. Then calculate the gradient of the first pair, -9, and **do not move yet**. Calculate the second, -49. Average them: -29. Now take one step. It is the same as a batch of 4. Only the time is longer.

## The code

```python
def gradient(w, rows):
    total = 0
    for i in rows:
        total += 2 * (w * X[i] - Y[i]) * X[i]
    return total / len(rows)


def one_epoch(w, rate, batches):
    path = [w]
    for rows in batches:
        w = w - rate * gradient(w, rows)
        path.append(w)
    return path
```

In real training, shuffle the examples before every epoch, so that the groups change.

## What the sighted picture shows

Three paths to the centre of a contour map. Batch is a smooth curve. Mini-batch trembles a little. Stochastic keeps turning left and right, but it also reaches the middle, and then wanders around it. On a graph of cost against steps, batch falls smoothly, and the others fall with a jagged edge.

## When it goes wrong

- **The data are sorted.** First all cats, then all dogs: the model swings from one to the other. Shuffle.
- **A very small batch with a large rate.** The noise becomes stronger than the direction.
- **A very large batch.** Each step is exact, but there are few of them. People usually raise the learning rate together with the batch size.
- **The last group is smaller.** 1000 examples in groups of 64 leave 40 at the end. Normalisation layers may behave strangely if the last group is tiny. Some people drop it.

## The most important line

```python
return total / len(rows)
```

The average is taken over the group, whatever its size. That is why the same learning rate can be used for different groups.

## Mental model to keep

### As a picture

A cook makes soup for 1000 guests. The batch cook asks all 1000 before adding a pinch of salt. The stochastic cook asks one guest, adds salt, asks the next one, and changes it again. The mini-batch cook asks one table, adjusts, and goes on to the next table. Most cooks do that.

### As a rule, without a picture

Batch: exact, slow, one step per epoch. Stochastic: noisy, many steps. Mini-batch: between them, and it suits the hardware. All three are right on average.

## If you get confused, explore it by touch

Put 20 coins of mixed values in a bag. Take out one and guess the average value of all. Put it back, and do the same with five coins. The guess from five is usually closer. A larger batch is a better guess of the same thing.

## Check yourself

1. You have 6000 examples and a batch size of 60. How many steps are in one epoch?
2. You train for 10 epochs with 100 steps each. How many iterations is that?
3. Why is some noise sometimes useful?

### Answers

1. 100.
2. 1000.
3. It can shake the weights out of a shallow local valley or away from a saddle.

## Try next

- [The learning rate](03-the-learning-rate.md)
