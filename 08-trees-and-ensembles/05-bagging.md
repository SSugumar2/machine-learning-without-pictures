# Bagging

- **Category**: Trees and ensembles
- **Graphs used**: none.
- **Prerequisites**: [Regression tree](03-regression-tree.md), [Underfitting, overfitting, bias and variance](../01-data-preparation/11-underfitting-overfitting-bias-and-variance.md)
- **Code file**: [05-bagging.py](../code/08-trees-and-ensembles/05-bagging.py)

## The idea in plain words

A single deep tree has high variance: train it on slightly different data and it changes a lot. Averaging many such trees calms them down.

But we only have one data set. **Bagging**, short for bootstrap aggregating, makes many different training sets from it by **bootstrap sampling**: draw rows at random **with replacement**, as many as the data has. Some rows appear twice or more, and some not at all. Train one model on each sample, then average their predictions, or take a vote.

The rows left out of a sample are a free test set for that model. This gives the **out-of-bag** score.

## The example we will use

The eight flats from [Regression tree](03-regression-tree.md): sizes 1 to 8, prices 5, 6, 5, 7, 15, 16, 14 and 15. Rows are numbered 0 to 7.

To keep the numbers readable, each model is a **stump**: a tree with only one question.

## The equation, piece by piece

```
for b = 1 to B:
    sample n rows with replacement
    train model b on them
prediction = average of the B predictions   (or a majority vote)
```

### How much the average helps

```
variance of the average = rho * sigma^2 + (1 - rho) / B * sigma^2
```

- **sigma^2** is the variance of one model's prediction.
- **rho** is the correlation between the models' predictions.
- **B** is the number of models.

## The derivation

### The chance that a row is left out

1. One draw misses a given row with chance 1 - 1/n.
2. n independent draws all miss it with chance (1 - 1/n)^n.
3. As n grows, this approaches **1/e = 0.368**.

So each bootstrap sample leaves out about a third of the rows, and contains about two thirds of them, some more than once.

### The variance of an average

1. The variance of a sum of B predictions is the sum of all their variances and covariances.
2. There are B variances, each sigma^2, and B (B - 1) covariances, each rho sigma^2.
3. Divide by B^2 for the average: sigma^2 / B + (B - 1) / B times rho sigma^2.
4. Rearranged: **rho sigma^2 + (1 - rho) sigma^2 / B**.

More models shrink only the second part. The first part stays: if the models are correlated, averaging cannot remove all their variance. That is why [Random forest](06-random-forest.md) tries to make its trees less alike.

## Walkthrough with numbers

### Three bootstrap samples

Each list gives the rows drawn:

- **Bag 1:** 0, 1, 2, 3, 4, 5, 7, 7. Left out: row **6**.
- **Bag 2:** 2, 2, 3, 3, 3, 6, 7, 7. Left out: rows **0, 1, 4 and 5**.
- **Bag 3:** 0, 0, 0, 1, 2, 4, 4, 6. Left out: rows **3, 5 and 7**.

### Three stumps

Each stump gives its cut, then the value for sizes at most the cut, then the value above it:

- **Stump 1:** cut 4.5, values **5.75** and **15.25**.
- **Stump 2:** cut 5.5, values **6.2** and **14.67**. Bag 2 has no flat of size 5, so its cut moved.
- **Stump 3:** cut 4, values **5.2** and **14.67**. Bag 3 has sizes 1, 2, 3, 5 and 7, but no size 4, so its cut falls halfway between 3 and 5.

At size 4, the three stumps say **5.75, 6.2 and 5.2**. The bagged prediction is their average, **5.72**. One stump on all the data says 5.75.

The stumps do not agree on where the jump is: 4, 4.5 or 5.5. Their average turns one sharp jump into several smaller steps, which is smoother.

### Chance of being left out

- With 8 rows: **0.344**
- With 100 rows: **0.366**
- With 10000 rows: **0.368**, which is 1/e.

### Variance of the average

With sigma^2 = 1 and rho = 0.5:

- 1 model: **1**
- 10 models: **0.55**
- 100 models: **0.505**

With rho = 0, 10 models give **0.1**. Independent models help much more.

### Out-of-bag

With 50 bags, each flat is predicted only by the stumps that did not see it. The out-of-bag predictions are 5.93, 5.64, 6.02, **8.1, 7.9**, 14.62, 15.29 and 15.01.

The flats of size 4 and 5, next to the jump, are predicted badly: without them, stumps put the jump in the wrong place. The out-of-bag mean squared error is **7.151**, and the out-of-bag R squared is **0.67**. scikit-learn's `BaggingRegressor` with 50 stumps gives **0.65**; it draws different samples.

The out-of-bag score is honest without a separate test set, because no flat is judged by a model that trained on it.

## The code

```python
def stump(xs, ys):
    cut, _ = best_cut(xs, ys)
    left = [y for x, y in zip(xs, ys) if x <= cut]
    right = [y for x, y in zip(xs, ys) if x > cut]
    return cut, mean(left), mean(right)


def predict(model, x):
    cut, a, b = model
    return a if x <= cut else b
```

With scikit-learn: `BaggingRegressor(DecisionTreeRegressor(), n_estimators=100, oob_score=True)` and `BaggingClassifier`. Normally the trees are grown deep: bagging is meant for models with low bias and high variance.

## What the sighted picture shows

Several thin staircase lines, one per model, each a little different, and one thick line for their average, which is smoother than any of them.

## When it goes wrong

- **Bagging a stable model.** Linear regression barely changes between samples, so bagging adds nothing.
- **Similar trees.** If one column is very strong, every tree splits on it first. The trees are correlated, and the average helps little.
- **Interpretability.** A hundred trees cannot be read like one.
- **Cost.** B models to train and to ask.

## The most important line

```python
bags = [sorted(rng.randrange(8) for _ in range(8)) for _ in range(3)]
```

Draw with replacement, as many rows as there are.

## Mental model to keep

### As a picture

Ask a hundred people to estimate the weight of a pumpkin. Each guess is wrong, but in different directions, so the average guess is better than nearly any one person's. Bagging creates the crowd by showing each person a slightly different set of examples.

### As a rule, without a picture

Bootstrap samples with replacement. One model each. Average or vote. About 36.8 percent of rows are out of each bag: use them for the out-of-bag score. Averaging removes the uncorrelated part of the variance.

## If you get confused, explore it by touch

Put eight numbered tokens in a bag. Draw one, note it, put it back. Do this eight times. Feel which tokens you never drew: on average, about three of the eight.

## Check yourself

1. With 2 rows, what is the chance that a given row is left out of a bootstrap sample?
2. With rho = 1, what is the variance of an average of 100 models with sigma^2 = 1?
3. Why are bagged trees usually grown deep?

### Answers

1. (1/2)^2 = 0.25.
2. 1. Perfectly correlated models gain nothing from averaging.
3. Deep trees have low bias and high variance, and bagging removes variance.

## Try next

- [Random forest](06-random-forest.md)
