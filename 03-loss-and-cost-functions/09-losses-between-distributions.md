# Losses between distributions

- **Category**: Loss and cost functions
- **Graphs used**: none. Distributions are given as lists of shares.
- **Prerequisites**: [Information](../00-foundations/19-information.md), [Probability distributions](../00-foundations/17-probability-distributions.md)
- **Code file**: [09-losses-between-distributions.py](../code/03-loss-and-cost-functions/09-losses-between-distributions.py)

## The idea in plain words

Some models do not give one answer. They create a whole **distribution**: new pictures, new sentences, or a cloud of hidden values. To train them we must ask: how far is this distribution from the one we want?

Three answers are in use:

- **KL divergence:** the extra surprise caused by believing the wrong distribution. Used in variational autoencoders.
- **Jensen-Shannon divergence:** a fair version that treats both sides the same. It is part of the theory of GANs.
- **Wasserstein distance:** how much work it is to turn one heap into the other. Used in WGAN.

## The example we will use

Three baskets in a row, at places 0, 1 and 2. Each distribution says what share of the mangoes is in each basket.

- P = 0.1, 0.4, 0.5
- Q = 0.3, 0.4, 0.3

## The equation, piece by piece

### KL

```
KL(P || Q) = sum of P_i * log(P_i / Q_i)
```

**Read aloud:** "the sum over all places of P i times the log of P i over Q i." Here we use the natural log.

### Jensen-Shannon

```
M  = (P + Q) / 2
JS = ( KL(P || M) + KL(Q || M) ) / 2
```

Each one is compared with the average of the two.

### Wasserstein, on a line

```
W = sum over the places of |share of P so far - share of Q so far|
```

"Share so far" means: everything in this basket and in the baskets before it. The difference is what has to be **carried on to the next basket**. It is also called the earth mover's distance.

### KL between normal distributions

For a normal distribution with mean m and standard deviation s, compared with the standard normal one, mean 0 and standard deviation 1:

```
KL = 0.5 * ( s^2 + m^2 - 1 - log(s^2) )
```

This is the KL term in every variational autoencoder.

## The derivation

### KL between two normals with spread 1

1. The log of a normal density with spread 1 is `constant - (x - mean)^2 / 2`.
2. KL is the average, over x from P, of `log P(x) - log Q(x)`. P has mean m, and Q has mean 0.
3. The constants cancel: the average of `( x^2 - (x - m)^2 ) / 2`.
4. Multiply out: `( 2*m*x - m^2 ) / 2`.
5. The average of x under P is m: `( 2*m^2 - m^2 ) / 2`.
6. **`m^2 / 2`**.

So shifting the mean costs half of the square of the shift. The full formula adds the cost of a wrong spread, `0.5 * (s^2 - 1 - log(s^2))`, which is 0 only when s is 1.

### Why the Wasserstein formula works

1. Begin at basket 0. If P has more there than Q, the extra must be moved to the right. If it has less, the missing part must come from the right.
2. Either way, exactly that difference has to cross from basket 0 to basket 1.
3. At basket 1, the same holds for everything so far.
4. Each crossing has length 1. So the work is the sum of the sizes of these differences.

## Walkthrough with numbers

### KL

- Basket 0: 0.1 times log(0.1 / 0.3) = **-0.110**
- Basket 1: 0.4 times log(1) = **0**
- Basket 2: 0.5 times log(0.5 / 0.3) = **0.255**
- Sum: **0.146**

A single term may be negative, but the total never is. In the other direction, from Q to P, it is **0.176**.

### Jensen-Shannon

The average is 0.2, 0.4, 0.4. The result is **0.039**, in both directions.

### Wasserstein

- After basket 0: 0.1 against 0.3. Difference 0.2.
- After basket 1: 0.5 against 0.7. Difference 0.2.
- After basket 2: 1 against 1. Difference 0.
- Work: **0.4**

We can check it by hand. Q needs 0.2 more in basket 0, and P has 0.2 too much in basket 2. Carry 0.2 over a distance of 2: 0.4.

### Why Wasserstein was needed

Now P has everything at place 0, and Q has everything at some other single place. We bring Q nearer, step by step.

How to read this table: the first column is the place of Q. The next columns give the three results. The first row says: with Q at place 5, KL is infinite, JS is 0.693 and Wasserstein is 5.

| place of Q | KL | JS | Wasserstein |
|---|---|---|---|
| 5 | infinite | 0.693 | 5 |
| 3 | infinite | 0.693 | 3 |
| 1 | infinite | 0.693 | 1 |
| 0 | 0 | 0 | 0 |

KL and JS do not notice that Q is coming nearer. Their value stays the same until the two suddenly match. No change means a slope of 0, and nothing to learn from. Wasserstein falls steadily: 5, 3, 1, 0. At every moment it tells the model which way is better. This is the reason for WGAN.

### The KL term of a variational autoencoder

- mean 0, spread 1: **0**, exactly what we want
- mean 1, spread 1: **0.5**
- mean 2, spread 1: **2**
- mean 0, spread 0.5: **0.318**
- mean 0, spread 2: **0.807**

Any step away from the standard normal costs something. The gradient for the mean is the mean itself, so at 2 it is 2, and it pulls back towards 0.

## The code

```python
import math


def kl(p, q):
    total = 0
    for a, b in zip(p, q):
        if a > 0:
            total += a * math.log(a / b) if b > 0 else math.inf
    return total


def js(p, q):
    middle = [(a + b) / 2 for a, b in zip(p, q)]
    return (kl(p, middle) + kl(q, middle)) / 2


def wasserstein(p, q):
    carried, work = 0, 0
    for a, b in zip(p, q):
        carried += a - b
        work += abs(carried)
    return work


def kl_to_standard_normal(mean, spread):
    return 0.5 * (spread ** 2 + mean ** 2 - 1 - math.log(spread ** 2))
```

SciPy has `entropy(P, Q)` for KL and `wasserstein_distance`. SciPy's `jensenshannon` gives the **square root** of the JS divergence.

## What the sighted picture shows

Two hills on one graph, partly over each other. KL compares their heights place by place. Wasserstein is drawn with arrows that carry earth from one hill to the other.

## When it goes wrong

- **KL is infinite.** Q gives 0 to a place where P has something. Add a tiny amount everywhere, or use another distance.
- **The wrong order.** KL(P, Q) and KL(Q, P) train different models. If P is the data, the first one forces Q to **cover everything** in the data. The second one lets Q sit on **one part** and ignore the rest.
- **PyTorch's `KLDivLoss`** expects the log of Q as its first input and P as its second. This order surprises many people.

## The most important line

```python
carried += a - b
```

This is the heart of Wasserstein: what is left over must be carried on to the next place. Distance matters here, and KL knows nothing about distance.

## Mental model to keep

### As a picture

Two heaps of sand along a wall. KL goes along the wall and compares the heights place by place. If one heap has sand where the other has none at all, it cries "infinite". Wasserstein gives you a wheelbarrow and asks how much sand you must push, and how far.

### As a rule, without a picture

KL: ratios at the same place, not symmetric, can be infinite. JS: symmetric, never above log 2, which is 0.693. Wasserstein: amount times distance.

## If you get confused, explore it by touch

Put three cups in a row with 1, 4 and 5 beans. Change them to 3, 4 and 3 by moving one bean at a time to a neighbouring cup, and count the moves. You need 4. With 10 beans in all, that is 0.4 per bean: the Wasserstein distance.

## Check yourself

1. P is (1, 0, 0) and Q is (0, 0, 1). What is the Wasserstein distance?
2. What is the KL from a normal with mean 3 and spread 1 to the standard normal?
3. Your GAN loss stays at 0.693 and nothing improves. What might be the reason?

### Answers

1. 2. Everything is carried over two places.
2. 9 divided by 2 = 4.5.
3. The real and the created data do not overlap, so JS cannot see any progress.

## Try next

- [Losses on distances](10-losses-on-distances.md)
