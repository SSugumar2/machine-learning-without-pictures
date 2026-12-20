# In-between losses

- **Category**: Loss and cost functions
- **Graphs used**: one. x is the error, and y is the loss.
- **Prerequisites**: [Squared losses](02-squared-losses.md), [Absolute losses](03-absolute-losses.md)
- **Code file**: [04-in-between-losses.py](../code/03-loss-and-cost-functions/04-in-between-losses.py)

## The idea in plain words

Squared loss settles gently but is pulled around by outliers. Absolute loss resists outliers but does not settle. The losses in this file take the good part of each: **squared for small errors, straight for large ones.**

- **Huber loss:** squared up to a limit that you choose, then straight.
- **Smooth L1:** nearly the same, written in another way. It is common in object detection.
- **Log-cosh:** one smooth formula that does the same without a limit to choose.

## The example we will use

The errors of the four deliveries, in minutes: 2, -2, 3 and -10. The last one is the outlier. The limit for Huber is 3 minutes.

## The equation, piece by piece

### Huber

```
loss = 0.5 * error^2                   if |error| <= limit
loss = limit * (|error| - 0.5 * limit) if |error| >  limit
```

**Read aloud:** "Half the squared error, if the size of the error is at most the limit. Otherwise the limit times: the size of the error minus half the limit."

- **limit** is usually written with the Greek letter delta. It answers the question: from what size do I call an error an outlier?
- The second line is a straight line. The part with half the limit only makes the two pieces meet.

### Smooth L1

Huber loss divided by its limit. With a limit of 1 the two are equal.

### Log-cosh

```
loss = log(cosh(error))
```

cosh is read "cosh" or "hyperbolic cosine". It is the average of e^error and e^-error.

## The graph, step by step

Huber with limit 3:

- (-6, 13.5), (-4, 7.5), (-3, 4.5)
- (-1, 0.5), (0, 0), (1, 0.5)
- (3, 4.5), (4, 7.5), (6, 13.5)

From 0 to 3 it curves upward like the squared loss. From 3 onward it goes straight: each extra unit adds exactly 3. So the shape is a valley with a round bottom and straight sides.

## How it learns

The gradients for our four errors:

- 2: gradient **2**
- -2: gradient **-2**
- 3: gradient **3**
- -10: gradient **-3**, not -10

For small errors the gradient is the error itself, so the pull fades near the target. For large errors it stays at the limit. The outlier may pull, but only with a strength of 3.

## The derivation

Why is the straight part `limit * (|error| - 0.5*limit)`? We want the two pieces to fit together without a step and without a corner.

1. The round piece is `0.5 * error^2`. Its slope is `error`.
2. At the limit, its height is `0.5 * limit^2` and its slope is `limit`.
3. The straight piece must continue with the same slope: `limit * |error| + something`.
4. It must also have the same height at the limit: `limit * limit + something = 0.5 * limit^2`.
5. So `something = -0.5 * limit^2`.
6. Put it in and take out the common factor: **`limit * (|error| - 0.5 * limit)`**.

Check at 3: the round piece gives 0.5 times 9 = 4.5. The straight piece gives 3 times 1.5 = 4.5.

### Why log-cosh behaves in the same way

- For a large error, e^error is huge and e^-error is almost 0. So cosh is about e^|error| / 2, and the log of it is **|error| - log(2)**: a straight line. For 10 this is 9.307.
- For a small error it is about **half the square**. For 0.5 it gives 0.120, and half the square is 0.125.
- Its gradient is tanh(error), which always stays between -1 and 1.

## Walkthrough with numbers

Huber with limit 3:

1. Error 2 is within the limit: 0.5 times 4 = **2**.
2. Error -2: **2**.
3. Error 3 is exactly at the limit: 0.5 times 9 = **4.5**.
4. Error -10 is beyond it: 3 times (10 - 1.5) = **25.5**.
5. The total is 34. Divided by 4: **8.5**.

With half the square everywhere, the last one would be 50. Huber cut it to about half.

**How the limit changes it.** For the error -10:

- limit 1: 9.5, nearly the absolute loss
- limit 3: 25.5
- limit 100: 50, exactly half the squared loss

So Huber is a slider between the two old losses.

**The other two, for errors 0.5, 2 and 10:**

- smooth L1 with limit 1: 0.125, 1.5, 9.5
- log-cosh: 0.120, 1.325, 9.307

They are nearly the same.

## The code

```python
import math


def huber(error, limit):
    size = abs(error)
    if size <= limit:
        return 0.5 * error ** 2
    return limit * (size - 0.5 * limit)


def smooth_l1(error, limit=1.0):
    return huber(error, limit) / limit


def log_cosh(error):
    return math.log(math.cosh(error))
```

With scikit-learn, a whole regression with this loss is `HuberRegressor`. Its limit is called `epsilon`, and it is measured in units of the spread of the data.

## What the sighted picture shows

Three curves on one graph. Near the origin, Huber lies on the squared loss. Further out, the squared loss shoots upward and Huber leaves it as a straight line, running beside the V of the absolute loss.

## When it goes wrong

- **The limit does not fit the data.** A limit of 1 is sensible for metres and useless for millimetres. Look at the usual size of your errors first. Scaling the target also helps.
- **The limit is far too large.** Then nothing counts as an outlier, and you have squared loss again.
- **cosh of a large number is too big for the computer.** For errors of several hundred, use `|error| + log(1 + e^(-2*|error|)) - log(2)`, which gives the same result safely.

## The most important line

```python
if size <= limit:
```

This one question decides whether an error is ordinary or an outlier.

## Mental model to keep

### As a picture

A spring balance in a shop. The more you hang on it, the harder it pulls back, up to its stop. After the stop, more weight does not make it pull any harder. Small differences are felt exactly, and a huge load cannot break it.

### As a rule, without a picture

Small error: half the square, and the gradient is the error. Large error: a straight line, and the gradient stays at the limit.

## If you get confused, explore it by touch

Press your hand into a soft cushion that lies on a hard table. At first the resistance grows as you press deeper. When you reach the table, it changes character. Huber has two regions in the same way, with a clear place where one ends and the other begins.

## Check yourself

1. Huber with limit 2: what are the losses for errors 1 and 5?
2. What is the gradient for error 5, with limit 2?
3. Which loss do you get with an extremely large limit?

### Answers

1. 0.5 for error 1. For error 5: 2 times (5 - 1) = 8.
2. 2, the limit.
3. Half the squared loss.

## Try next

- [Binary cross-entropy](05-binary-cross-entropy.md)
