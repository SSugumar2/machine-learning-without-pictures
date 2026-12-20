# Gaussian mixture and the EM algorithm

- **Category**: Clustering, reduction and patterns
- **Graphs used**: values on one line.
- **Prerequisites**: [K-means](02-k-means.md), [Maximum likelihood](../00-foundations/18-maximum-likelihood.md), [Probability distributions](../00-foundations/17-probability-distributions.md)
- **Code file**: [05-gaussian-mixture-and-the-em-algorithm.py](../code/09-clustering-reduction-and-patterns/05-gaussian-mixture-and-the-em-algorithm.py)

## The idea in plain words

K-means gives every person to exactly one group. A **Gaussian mixture** says instead: the data came from a few bell curves, each with its own centre, spread and size, and each person **probably** came from one of them. Membership is soft: "80 percent group 1, 20 percent group 2".

The unknowns are fitted with the **EM algorithm**, expectation-maximisation, which repeats two steps:

- **E step:** with the current bell curves, work out for each person the chance of belonging to each group. These chances are called **responsibilities**.
- **M step:** with those chances, refit each bell curve as a weighted average.

K-means is like EM with hard memberships and equal round spreads.

## The example we will use

Six values on a line: **1, 2, 3, 6, 8 and 9**.

Two groups. The starting guesses: means **2 and 9**, both with variance **4**, and weights 0.5 each.

## The equation, piece by piece

### E step

```
responsibility of group k for x = w_k * N(x; m_k, v_k) / sum over groups j of w_j * N(x; m_j, v_j)
```

- **N(x; m, v)** is the height of a bell curve with mean m and variance v at x.
- **w_k** is the weight of group k: the share of all data it explains.

### M step

```
n_k = sum over x of responsibility of k for x
w_k = n_k / n
m_k = sum of (responsibility * x) / n_k
v_k = sum of (responsibility * (x - m_k)^2) / n_k
```

Each group's mean and variance are averages in which each value counts by its responsibility.

## The derivation

Why EM never lowers the likelihood:

1. The goal is the [maximum likelihood](../00-foundations/18-maximum-likelihood.md): the parameters that make the data most probable. The log of a sum of bell curves is hard to maximise directly.
2. If we knew which group each value came from, it would be easy: fit each bell curve to its own values.
3. We don't know, so we use the current responsibilities as soft "which group" labels. This gives a lower bound on the log likelihood that touches it at the current parameters.
4. The M step maximises that bound. Since the bound touches the true log likelihood at the old parameters and is below it everywhere, the new parameters cannot have a lower log likelihood.
5. Setting the slope of the weighted log likelihood to zero for each mean gives the weighted average of the values, and for each variance the weighted average of squared distances. These are the M-step formulas.

Like k-means, it stops at a local best, which depends on the start.

## Walkthrough with numbers

### Round 1, E step

The chance that each value belongs to group 1, the one starting at 2:

- 1: **1.0**
- 2: **0.998**
- 3: **0.988**
- 6: **0.294**
- 8: **0.012**
- 9: **0.002**

The value 6 is in between: it is mostly group 2, but not certainly.

### Round 1, M step

- Weights: **0.549** and **0.451**.
- Means: **2.381** and **7.818**.
- Variances: **2.056** and **1.53**.

Group 1's mean moved up from 2, because 6 counts 29.4 percent towards it.

### Repeating

The log likelihood: **-14.953** at the start, then **-13.439**, **-12.976**, **-12.728**, and finally **-12.726**. It never falls.

The final fit:

- Group 1: weight **0.5**, mean **2**, variance **0.667**.
- Group 2: weight **0.5**, mean **7.665**, variance **1.565**.

Final responsibilities of group 1: 1, 1, 0.999, then **0** for 6, 8 and 9. As the first group became narrow, 6 moved fully to the second group. scikit-learn's `GaussianMixture`, from the same start, finds the same means.

## The code

```python
import math


def normal(x, m, v):
    return math.exp(-(x - m) ** 2 / (2 * v)) / math.sqrt(2 * math.pi * v)


def e_step(params):
    out = []
    for x in X:
        parts = [w * normal(x, m, v) for w, m, v in params]
        out.append([p / sum(parts) for p in parts])
    return out


def m_step(resp):
    params = []
    for k in range(2):
        nk = sum(rr[k] for rr in resp)
        m = sum(rr[k] * x for rr, x in zip(resp, X)) / nk
        v = sum(rr[k] * (x - m) ** 2 for rr, x in zip(resp, X)) / nk
        params.append((nk / len(X), m, v))
    return params
```

With scikit-learn: `GaussianMixture(n_components=2)`, with `predict_proba` for the responsibilities. In several columns, each group also has a covariance matrix; `covariance_type="full"`, `"diag"`, `"tied"` or `"spherical"` chooses how free it is.

## What the sighted picture shows

A row of points with two bell curves drawn over them, one narrow and tall over the left points, one wider over the right points. Points may be coloured by a blend of the two group colours, showing their soft membership.

## When it goes wrong

- **A group collapsing onto one point.** Its variance shrinks to zero and the likelihood shoots to infinity. Libraries add a small `reg_covar` to every variance.
- **Choosing the number of groups.** Use BIC or AIC: `bic()` in scikit-learn. See [Regression metrics](../04-measuring-a-model/01-regression-metrics.md).
- **Local bests.** Run from several starts, `n_init`.
- **Groups that are not bell-shaped.** A mixture will use several bell curves for one odd-shaped group.

## The most important line

```python
parts = [w * normal(x, m, v) for w, m, v in params]
```

Each group's claim on a value is its weight times the height of its curve there.

## Mental model to keep

### As a picture

Two radio stations broadcast across a valley, each with its own tower and range. At each house, you hear both, one louder than the other. The E step asks each house how loud each station is there. The M step moves each tower to the middle of the houses that hear it, weighting each house by how loud it heard. Repeat until the towers stop moving.

### As a rule, without a picture

Soft groups from bell curves. E: responsibility = weight times height, divided by the total. M: weighted means and variances, weights = average responsibility. The likelihood never falls. Choose the number of groups with BIC.

## If you get confused, explore it by touch

Put six coins on a ruler at the example positions. For the coin at 6, split a small pile of 10 beads between the two groups, about 3 to group 1 and 7 to group 2. Do the same for every coin, then find each group's balance point using the beads as weights.

## Check yourself

1. Group 1 has weight times height 0.3 at x, and group 2 has 0.1. What is group 1's responsibility?
2. Responsibilities 0.75 and 0.25 for the values 2 and 6. What is the weighted mean?
3. How is k-means a special case of EM?

### Answers

1. 0.75.
2. (1.5 + 1.5) / 1 = 3.
3. Each value goes fully to its nearest group, with equal, round spreads.

## Try next

- [Mean shift and spectral clustering](06-mean-shift-and-spectral-clustering.md)
