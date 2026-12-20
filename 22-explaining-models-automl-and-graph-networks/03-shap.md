# SHAP

- **Category**: Explaining models, AutoML and graph networks
- **Graphs used**: none.
- **Prerequisites**: [LIME](02-lime.md), [Probability by counting](../00-foundations/16-probability-by-counting.md), [Decision tree for classification](../08-trees-and-ensembles/02-decision-tree-for-classification.md)
- **Code file**: [03-shap.py](../code/22-explaining-models-automl-and-graph-networks/03-shap.py)

## The idea in plain words

A prediction is a **prize** won by a **team** of features. How should the prize be shared fairly? **Shapley values**, from game theory, answer: give each player its extra contribution, averaged over every order in which the team could have been put together.

**SHAP** uses this to explain a prediction. A team's value is the model's answer when only that team's features are set to the example's values and the rest to baseline values. Each feature's share is its Shapley value, and the shares add up exactly to the prediction minus the baseline prediction.

- **Exact:** check every team, 2 to the power of the number of features.
- **Kernel SHAP:** a weighted regression that estimates the values with fewer teams; works for any model.
- **Tree SHAP:** a fast exact method for tree models.

## The example we will use

A model f(x1, x2, x3) = 2 x1 + x2 x3. The example is **(1, 2, 3)**; the baseline **(0, 0, 0)**. f(example) = 8, f(baseline) = 0.

## The equation, piece by piece

```
v(S) = f with features in team S from the example, others from the baseline
share of i = sum over teams S without i of  weight(S) * ( v(S + i) - v(S) )
weight(S) = |S|! (n - |S| - 1)! / n!
```

- **n**: number of features. **|S|**: size of the team.

## The derivation

Where the weight comes from:

1. Imagine the n features joining one at a time, in a random order. There are n! orders.
2. Feature i's gain is v(those before it, plus i) minus v(those before it).
3. The players before i form some team S. The number of orders with exactly S before i, then i, then the rest: |S|! ways to order S, times (n - |S| - 1)! ways to order the rest.
4. Dividing by n! gives the weight.

Why the shares add up: in every order, the gains add up to v(all) - v(none). Averaging over orders keeps that.

## Walkthrough with numbers

### Every team's value

- No one: **0**
- {1}: **2**. {2}: **0**. {3}: **0**.
- {1, 2}: **2**. {1, 3}: **2**. {2, 3}: **6**.
- All three: **8**.

### Player 2's share

Its gains when joining: the empty team **0**, {1} **0**, {3} **6**, {1, 3} **6**. Weights, for 3 players: **0.3333, 0.1667, 0.1667, 0.3333**.

Share: 0 + 0 + 1 + 2 = **3**.

### All shares

**2, 3, 3**. They add up to **8** = f(example) - f(baseline).

x1 gets exactly its own term, 2. x2 and x3 split their joint product, 6, equally, because they play the same role. The shap library's exact explainer and Kernel SHAP both give **2, 3, 3**.

### A tree

A depth-3 tree trained on y = 3 x1 + 2 when x2 > 0.5. Explaining the example (0.9, 0.8, 0.1) against 20 background rows:

- Counting all 8 teams by hand: **1.066, 0.9352, 0**.
- TreeExplainer: the same.
- Base value plus shares: **4.6823**, which is the tree's prediction.

x3 gets 0: the tree never uses it.

### Why approximations exist

10 features: **1024** teams. 30 features: **1073741824**.

## The code

```python
import math


def shapley(i, n, val):
    tot = 0.0
    others = [j for j in range(n) if j != i]
    for k in range(n):
        for S in itertools.combinations(others, k):
            wgt = math.factorial(k) * math.factorial(n - k - 1) / math.factorial(n)
            tot += wgt * (val(S + (i,)) - val(S))
    return tot
```

With the shap library: `shap.TreeExplainer(model).shap_values(X)` for trees, and `shap.KernelExplainer(model.predict, background)` for any model.

## What the sighted picture shows

A waterfall chart: starting from the baseline prediction, each feature's bar pushes the total up or down until it reaches the final prediction. A summary plot: one row per feature, with a dot for each example, spread left and right by its share.

## When it goes wrong

- **The baseline** changes the answer; choose background data that makes sense.
- **Correlated features:** teams with one feature set and its partner not set can be impossible rows.
- **Slow** for many features without the tree or kernel methods.

## The most important line

```python
tot += wgt * (val(S + (i,)) - val(S))
```

A feature's extra contribution, averaged fairly over every team it could join.

## Mental model to keep

### As a picture

Three friends sharing a taxi fare. Each pays the extra cost they add, averaged over every order in which they could have been picked up.

### As a rule, without a picture

v(S) = model with team S's features from the example. Share = weighted average of v(S + i) - v(S). Shares add up to prediction minus baseline.

## If you get confused, explore it by touch

Three coins of different values on a table. Add them in each of the 6 orders and write down what each coin added. Average those for each coin.

## Check yourself

1. Two players. A player adds 4 when joining first and 2 when joining second. What is its share?
2. What do the shares add up to?
3. Why did x3 get 0 in the tree?

### Answers

1. (4 + 2) / 2 = 3.
2. The prediction minus the baseline prediction.
3. The tree never splits on it, so it never changes the prediction.

## Try next

- [Explaining neural networks](04-explaining-neural-networks.md)
