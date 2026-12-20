# Random forest

- **Category**: Trees and ensembles
- **Graphs used**: none.
- **Prerequisites**: [Bagging](05-bagging.md), [Decision tree for classification](02-decision-tree-for-classification.md)
- **Code file**: [06-random-forest.py](../code/08-trees-and-ensembles/06-random-forest.py)

## The idea in plain words

A random forest is bagging with one more twist. At every split, each tree may only choose among a **random handful of columns**, not all of them.

Why? In [Bagging](05-bagging.md), the average only removes the part of the variance that the trees do not share. If one column is very strong, every tree asks about it first, and the trees look alike. Hiding columns at random forces the trees to differ, so the average helps more.

This file also covers **feature importance**, how much each column helps, and **extra trees**, which also choose the cut at random.

## The example we will use

The ten cricket days from [How a split is chosen](01-how-a-split-is-chosen.md): weather, wind, temperature, and whether the match was played.

## The equation, piece by piece

```
for each tree:
    draw a bootstrap sample
    grow the tree; at each split:
        choose m columns at random
        find the best question among those m only
prediction = majority vote (classification) or average (regression)
```

- **m** is often the square root of the number of columns for classification, and a third of them for regression.

### Impurity importance

```
importance of a column = sum over all nodes that ask about it of
                         (rows * impurity before - sum over children of rows * impurity)
```

Then divide by the total, so the importances add up to 1. Averaged over all trees in the forest.

### Permutation importance

```
importance = score with the data as it is - score with one column shuffled
```

## The derivation

Why the random columns help, using the formula from [Bagging](05-bagging.md):

1. The variance of the average is rho sigma^2 + (1 - rho) sigma^2 / B.
2. With many trees, the second part is small, and the first part, rho sigma^2, is what remains.
3. Hiding columns makes the trees less alike, so rho falls.
4. Each tree becomes a little worse, so sigma^2 may rise a little.
5. As long as rho falls by more, the forest wins. In practice it usually does.

## Walkthrough with numbers

### How many columns at each split

- 9 columns: **3**
- 16 columns: **4**
- 100 columns: **10**

For regression, a third: 9 columns gives 3, and 30 gives 10.

### Impurity importance by hand

Take the ID3 tree from [Decision tree for classification](02-decision-tree-for-classification.md), and measure with Gini. Multiply each Gini by the number of days in the node:

- All 10 days: 10 times 0.48 = **4.8**
- Strong wind, 4 days: **1.5**
- Weak wind, 6 days: **1.667**

The decreases:

- **Node 1**, asking about wind: 4.8 - 1.5 - 1.667 = **1.633**
- **Node 2**, asking about weather inside strong wind: 1.5 - 0 = **1.5**, because its children are pure.
- **Node 6**, asking about weather inside weak wind: **0.333**

Weather gets 1.5 + 0.333 = 1.833, wind 1.633. The total is 3.467.

- Importance of weather: **0.529**
- Importance of wind: **0.471**

### Permutation importance

Take the CART tree that uses temperature only. It gets all 10 days right. Now shuffle one column and score again, 20 times:

- Shuffling **temperature**: the accuracy falls by **0.51** on average.
- Shuffling **wind**: it falls by **0**. The tree never asks about wind.

Permutation importance asks a direct question: how much worse do we get without this column's information? It can be measured on test data, which impurity importance cannot.

### A forest of 200 trees

With weather turned into three yes-or-no columns, and wind and temperature, a forest of 200 trees gives these importances:

- weather, its three columns added: **0.19**
- wind: **0.25**
- temperature: **0.56**

Temperature matters most, but the forest also uses wind and weather, because some trees could not see temperature at some splits. The out-of-bag accuracy is **0.9**.

### Extra trees

**Extremely randomised trees** go one step further: for each chosen column, the cut is drawn at random between its smallest and largest value, instead of searching for the best one. Then the best of these random cuts is kept.

Three random cuts for temperature between 18 and 32: **26.7, 28.4 and 29.1**. Their gains are **0.091, 0.322 and 0.322**. The best random cuts happen to be as good as the best exact cut.

Extra trees are faster to grow and even less alike. Their importances here: weather **0.24**, wind **0.32**, temperature **0.44**.

## The code

```python
def gini_mass(rows):
    return len(rows) * gini(labels(rows))


def shuffled(col, seed):
    rng = random.Random(seed)
    values = [d[col] for d in DAYS]
    rng.shuffle(values)
    return [tuple(v if i == col else d[i] for i in range(4)) for d, v in zip(DAYS, values)]
```

With scikit-learn: `RandomForestClassifier(n_estimators=200, max_features="sqrt", oob_score=True)`, `RandomForestRegressor`, `ExtraTreesClassifier`, `feature_importances_`, and `sklearn.inspection.permutation_importance`.

## What the sighted picture shows

A horizontal bar chart of feature importances, sorted from the longest bar to the shortest. Sometimes the permutation importances are shown as box plots, one per column, to show how much they vary between shuffles.

## When it goes wrong

- **Trusting impurity importance too much.** It favours columns with many distinct values, such as IDs, and is measured on training data.
- **Correlated columns.** They share the importance between them, so each looks less important than it is. Permutation importance has the same problem: shuffling one leaves its twin.
- **Calling importance a cause.** It says what the model uses, not what causes the outcome.
- **Too few trees.** Results change between runs. Add trees until they settle.

## The most important line

```python
return len(rows) * gini(labels(rows))
```

Importance counts how much impurity each column removes, weighted by how many rows were there.

## Mental model to keep

### As a picture

A quiz panel where each member may only read a few random pages of the briefing. No one becomes the single expert everyone copies. Their answers differ more, and the panel's majority is wiser for it.

### As a rule, without a picture

Bagging plus a random handful of columns at each split. Square root of the columns for classification, a third for regression. Impurity importance: impurity removed. Permutation importance: score lost when shuffled. Extra trees: random cuts too.

## If you get confused, explore it by touch

Write each column's name on a card. Before each question in a tree, shuffle the cards and draw two. Only those two may be asked about. Build three trees this way and notice that they ask different first questions.

## Check yourself

1. With 64 columns, how many does a classification forest try at each split?
2. Impurity decreases are 0.6, 0.2 and 0.2 for three columns. What is the first column's importance?
3. Why does hiding columns make the forest better, though each tree gets worse?

### Answers

1. 8.
2. 0.6.
3. The trees become less correlated, so averaging removes more of their variance.

## Try next

- [AdaBoost](07-adaboost.md)
