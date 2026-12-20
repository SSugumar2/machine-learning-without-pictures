# Pruning

- **Category**: Trees and ensembles
- **Graphs used**: none.
- **Prerequisites**: [Regression tree](03-regression-tree.md), [Underfitting, overfitting, bias and variance](../01-data-preparation/11-underfitting-overfitting-bias-and-variance.md)
- **Code file**: [04-pruning.py](../code/08-trees-and-ensembles/04-pruning.py)

## The idea in plain words

A tree grown until every leaf is pure fits the training data perfectly, including its noise. **Pruning** keeps the tree smaller.

- **Pre-pruning** stops growth early: a maximum depth, a minimum number of examples per leaf, or a minimum gain.
- **Post-pruning** grows the full tree, then cuts off branches that do not earn their place. The usual method is **cost-complexity pruning**, also called weakest link pruning.

## The example we will use

The eight flats from [Regression tree](03-regression-tree.md): sizes 1 to 8, prices 5, 6, 5, 7, 15, 16, 14 and 15.

To judge the trees, six new flats: sizes 1.5, 2.5 and 3.5 with a price of 5.5, and sizes 5.5, 6.5 and 7.5 with a price of 15.

## The equation, piece by piece

```
cost of a tree = error of its leaves + alpha * number of leaves
```

- The **error** here is the mean squared error over all training rows.
- **alpha** is the price of one leaf. 0 means leaves are free, so the full tree wins. A huge alpha means only the root survives.

The **weakest link** of a tree is the branch with the smallest:

```
alpha of a node = (error if the node were one leaf - error of its leaves) / (its leaves - 1)
```

It is the price per leaf at which keeping the branch stops paying.

## The derivation

Where the weakest link formula comes from:

1. Keep a node's branch, with L leaves and error R_branch. Its cost is R_branch + alpha times L.
2. Cut it, so the node becomes one leaf with error R_node. Its cost is R_node + alpha times 1.
3. The two are equal when R_branch + alpha L = R_node + alpha.
4. So **alpha = (R_node - R_branch) / (L - 1)**.
5. Above that alpha, cutting is cheaper.

Post-pruning cuts the weakest link, recalculates, and repeats, giving a sequence of smaller and smaller trees. Cross-validation then chooses alpha.

## Walkthrough with numbers

### Pre-pruning

The number of leaves, the training error and the test error of four trees:

- **Full tree:** **8** leaves, one flat each. Training error **0**. Test error **0.458**.
- **Depth at most 1:** **2** leaves. Training **0.594**. Test **0.031**.
- **Depth at most 2:** **4** leaves. Training **0.208**. Test **0.139**.
- **At least 3 flats per leaf:** **2** leaves, with the cut at 4.5. Training 0.594. Test **0.031**.

The full tree is perfect on the training flats and the worst on new ones.

### The weakest links

In the full tree, the left part, sizes 1 to 4, ends in a small branch for prices 5, 6 and 5 with three leaves, and a leaf for 7. The right part has two branches of two leaves: 15 and 16, and 14 and 15.

Divide all errors by 8, the number of rows:

1. **The branch for 5, 6 and 5:** as one leaf its SSE is 0.667; as 3 leaves it is 0. alpha = 0.667 / 8 / 2 = **0.042**. Cut first.
2. **The branch for 15 and 16, and the one for 14 and 15:** each has an SSE of 0.5 as one leaf. alpha = 0.5 / 8 / 1 = **0.062**. Cut next, both.
3. **The right part,** now with the two leaves 15.5 and 14.5: its SSE as one leaf is 2, and with its two leaves 1. alpha = 1 / 8 = **0.125**.
4. **The left part,** now with the leaves for 5, 6, 5 and for 7: its SSE as one leaf is 2.75, and with its two leaves 0.667. alpha = 2.083 / 8 = **0.26**.
5. **The root:** alpha = (175.875 - 2.75 - 2) / 8 = **21.391**.

scikit-learn's `cost_complexity_pruning_path` gives the same list: 0, 0.042, 0.062, 0.062, 0.125, 0.26 and 21.391.

### Choosing alpha

With alpha = 0.3:

- Full tree, 8 leaves: 0 + 0.3 times 8 = **2.4**
- Two leaves: 0.594 + 0.6 = **1.194**
- Root alone: 21.984 + 0.3 = **22.284**

Two leaves is the cheapest. Pruned with alpha 0.3, scikit-learn keeps **2** leaves, with a test error of **0.031**.

## The code

```python
def test_mse(model):
    return sum((p - y) ** 2 for p, y in zip(model.predict([[x] for x in TEST_X]), TEST_Y)) / len(TEST_Y)


def train_mse(model):
    return sum((p - y) ** 2 for p, y in zip(model.predict(X), PRICE)) / 8
```

With scikit-learn: `DecisionTreeRegressor(max_depth=2)`, `min_samples_leaf=3`, `min_impurity_decrease`, and `ccp_alpha=0.3`. `cost_complexity_pruning_path(X, y)` lists the alphas.

## What the sighted picture shows

A line chart with alpha on x and the number of leaves on y, falling in steps. Often a second chart shows training and validation error against alpha: training error rises with alpha, while validation error first falls, then rises, forming a valley at the best alpha.

## When it goes wrong

- **Pruning too hard.** A tree with one leaf predicts the mean for everyone.
- **Choosing alpha on the training data.** It always prefers alpha = 0. Use cross-validation.
- **Pre-pruning stops too early.** A split with little gain can lead to splits with large gain below it. Post-pruning sees the whole tree first.
- **In forests and boosting**, trees are often left unpruned or limited only by depth. The ensemble handles the variance.

## The most important line

```python
alpha = (error_as_one_leaf - error_of_its_leaves) / (leaves - 1)
```

The price per leaf at which a branch stops earning its keep.

## Mental model to keep

### As a picture

A gardener with a hedge that has grown many thin shoots. She cuts first the shoot that adds least to the shape of the hedge, then the next weakest, stepping back after each cut, and stops when the hedge looks right from a distance.

### As a rule, without a picture

Pre-pruning: stop early by depth, leaf size or gain. Post-pruning: cost = error + alpha times leaves; cut the branch with the smallest (node error - branch error) / (leaves - 1); repeat. Choose alpha by cross-validation.

## If you get confused, explore it by touch

Make a tree from string: a main cord with branches tied on, and smaller strings tied to those. Pull off the smallest piece first. Each time, ask whether the shape of the whole changed much.

## Check yourself

1. A node has an error of 10 as one leaf and 4 as a branch with 4 leaves. What is its alpha?
2. With alpha = 0, which tree is chosen?
3. Why can the full tree have zero training error and still be worse?

### Answers

1. (10 - 4) / 3 = 2.
2. The full tree.
3. It learned the noise of the training flats, which does not repeat on new ones.

## Try next

- [Bagging](05-bagging.md)
