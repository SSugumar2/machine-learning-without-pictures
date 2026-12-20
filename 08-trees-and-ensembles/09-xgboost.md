# XGBoost

- **Category**: Trees and ensembles
- **Graphs used**: none.
- **Prerequisites**: [Gradient boosting](08-gradient-boosting.md), [Second-order methods](../05-gradient-descent-and-optimisers/11-second-order-methods.md)
- **Code file**: [09-xgboost.py](../code/08-trees-and-ensembles/09-xgboost.py)

## The idea in plain words

XGBoost, short for extreme gradient boosting, is gradient boosting with three main improvements:

- It uses both the **gradient**, the first slope of the loss, and the **Hessian**, the second slope, for every example. This is a Newton step instead of a plain gradient step.
- It adds **regularisation** directly into how trees are built: a penalty lambda on large leaf values, and a price gamma for every extra leaf.
- It is engineered to be fast: it handles missing values, runs in parallel, and works on large data.

Every tree is then built with one clean formula for the leaf values and one for the gain of a split.

## The example we will use

Four flats: sizes 1, 2, 3 and 4, prices 5, 6, 15 and 16. The starting prediction is their mean, **10.5**. lambda = 1, and the learning rate, called eta, is 0.3.

## The equation, piece by piece

For every example:

```
g = first slope of the loss at the current prediction
h = second slope of the loss at the current prediction
```

For squared error, 0.5 (y - F)^2: **g = F - y** and **h = 1**.

For log loss: **g = p - y** and **h = p (1 - p)**.

In a leaf, add up g and h of its examples to get G and H:

```
leaf value = - G / (H + lambda)
score      = G^2 / (H + lambda)
gain       = score(left) + score(right) - score(both together)
```

A split is kept only if its gain is more than **gamma**.

The prediction then moves by eta times the leaf value.

## The derivation

1. Near the current prediction, the loss of an example after a step w is about: loss now + g w + 0.5 h w^2. This is the second-order Taylor guess.
2. All examples in a leaf get the same step w. Adding them up, with the penalty 0.5 lambda w^2: G w + 0.5 (H + lambda) w^2.
3. The slope with respect to w: G + (H + lambda) w = 0.
4. So the best step is **w = -G / (H + lambda)**.
5. Put it back in: the lowest value is **-0.5 G^2 / (H + lambda)**. A leaf with a larger G^2 / (H + lambda) lowers the loss more.
6. A split replaces one leaf by two, so its improvement is half of (score left + score right - score together). Each extra leaf costs gamma.

The XGBoost paper writes the gain with that half. The XGBoost library compares the gain **without** the half against gamma, as written above; the code here follows the library, and checks this against it.

## Walkthrough with numbers

### The gradients

With the prediction 10.5 everywhere, g = 10.5 - price:

- **5.5, 4.5, -4.5 and -5.5**

Every h is **1**.

### The three possible cuts

The gains, for cuts after size 1, size 2 and size 3: **22.688**, **66.667** and **22.688**. The best cut is between 2 and 3.

For that cut:

- Left: G = 10, H = 2. Score = 100 / 3.
- Right: G = -10, H = 2. Score = 100 / 3.
- Together: G = 0. Score = 0.
- Gain: 33.333 + 33.333 - 0 = **66.667**.

### The leaf values

- Left: -10 / (2 + 1) = **-3.3333**
- Right: 10 / 3 = **3.3333**

With lambda = 0, they would be **-5 and 5**, the plain average of the residuals. lambda pulls them towards zero.

### After one round

With eta 0.3: 10.5 - 0.3 times 3.3333 = **9.5** for sizes 1 and 2, and **11.5** for sizes 3 and 4. The XGBoost library gives exactly these.

### gamma

- gamma 60: the gain minus gamma is **6.667**. The split is kept.
- gamma 70: **-3.333**. The split is dropped, and the tree is a single leaf. With G = 0, that leaf moves nothing, so every prediction stays at **10.5**. The library agrees.

### Log loss

For two classes, with labels 0, 0, 1 and 1 and a starting chance of 0.5:

- g = p - y: **0.5, 0.5, -0.5 and -0.5**
- h = p (1 - p): **0.25** each

With the same cut and lambda 1, the leaf values are **-0.6667** and **0.6667**, in log odds.

## The code

```python
def leaf_weight(g, h, lam=LAM):
    return -sum(g) / (sum(h) + lam)


def score(g, h, lam=LAM):
    return sum(g) ** 2 / (sum(h) + lam)


def split_gain(g, h, i, lam=LAM, gamma=GAMMA):
    return score(g[:i], h[:i], lam) + score(g[i:], h[i:], lam) - score(g, h, lam) - gamma
```

With the XGBoost library: `xgboost.XGBRegressor(max_depth=1, learning_rate=0.3, reg_lambda=1, gamma=0, base_score=10.5)`, or `xgboost.train` with the same settings as a dictionary. The code file checks the numbers against the library.

## What the sighted picture shows

The same staircase charts as gradient boosting. Explanations of XGBoost often show a single tree with G and H written inside each node, and the gain written on each split.

## When it goes wrong

- **Too many settings.** Depth, eta, lambda, gamma, the share of rows and columns per tree: search them with care.
- **No early stopping.** Use a validation set and stop when it stops improving.
- **Hessians near zero.** For log loss, h is tiny when p is near 0 or 1. `min_child_weight` sets the smallest H a leaf may have.
- **Assuming it always wins.** On small or simple data, a linear model may do as well.

## The most important line

```python
return -sum(g) / (sum(h) + lam)
```

One formula gives every leaf its value: the sum of the slopes over the sum of the curvatures, with a cushion.

## Mental model to keep

### As a picture

Gradient boosting walks downhill by looking at the slope. XGBoost also feels how quickly the slope is changing, the curvature, so it can judge how big a step to take. And it carries a brake, lambda, so that a leaf with few examples cannot jump too far.

### As a rule, without a picture

g and h for each example. Leaf = -G / (H + lambda). Score = G^2 / (H + lambda). Gain = left + right - together; keep the split if it beats gamma. Step by eta times the leaf value.

## If you get confused, explore it by touch

Put two coins at -5 and -5 on a ruler, and two at +5. Their pull towards the middle cancels when you take them all together, but splits cleanly when you take each pair alone. That is why the split between them has a large gain.

## Check yourself

1. A leaf has G = -6 and H = 2. With lambda 1, what is its value?
2. And with lambda 0?
3. Why does lambda shrink leaf values?

### Answers

1. 6 / 3 = 2.
2. 6 / 2 = 3.
3. It adds to the bottom of the fraction, as if the leaf had more examples pulling it towards zero.

## Try next

- [LightGBM and CatBoost](10-lightgbm-and-catboost.md)
