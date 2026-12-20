# LightGBM and CatBoost

- **Category**: Trees and ensembles
- **Graphs used**: none.
- **Prerequisites**: [XGBoost](09-xgboost.md), [Turning categories into numbers](../01-data-preparation/05-turning-categories-into-numbers.md)
- **Code file**: [10-lightgbm-and-catboost.py](../code/08-trees-and-ensembles/10-lightgbm-and-catboost.py)

## The idea in plain words

LightGBM and CatBoost are two more gradient boosting libraries. They use the same leaf and gain formulas as XGBoost, but change how trees are grown and how data is handled.

**LightGBM**, from Microsoft, is built for speed:

- **Leaf-wise growth:** always split the one leaf, anywhere in the tree, that lowers the loss the most.
- **Histograms:** put each column's values into a small number of bins, and only try cuts between bins.
- **GOSS**, gradient-based one-side sampling: keep the examples with large gradients, and only a sample of the others.

**CatBoost**, from Yandex, is built for categories:

- **Ordered target statistics:** turn a category into a number using only the rows **before** the current one, so a row never sees its own answer.
- **Ordered boosting:** the same idea for the residuals.
- **Symmetric trees:** every node at one depth asks the same question.

## The example we will use

The eight flats: sizes 1 to 8, prices 5, 6, 5, 7, 15, 16, 14 and 15. And smaller examples for histograms, GOSS and categories, given below.

## The equation, piece by piece

### Leaf-wise growth

```
repeat until there are num_leaves leaves:
    among all current leaves, split the one with the largest gain
```

Level-wise growth instead splits every leaf at one depth before going deeper: 2^d leaves at depth d.

### GOSS

```
keep the top a share of examples by size of gradient
sample a share b of the rest
multiply the sampled small gradients by (1 - a) / b
```

### Ordered target statistic

```
value of row i = (sum of targets of earlier rows with the same category + a * prior)
                 / (number of such earlier rows + a)
```

- **prior** is usually the overall mean of the target, and **a** is a smoothing weight, often 1.

## The derivation

Why GOSS multiplies by (1 - a) / b:

1. The small-gradient examples are a share 1 - a of all examples.
2. We keep only a share b of all examples from among them, chosen at random.
3. Each kept one stands for (1 - a) / b of the small ones.
4. Multiplying their gradients by that factor makes the sum of the kept ones correct **on average**. The estimate has no bias, but it varies from one sample to the next.

Why ordered statistics avoid leakage:

1. Plain target encoding uses the mean target of each category over all rows, including the row itself.
2. A category seen once then gets exactly its own answer as its value: a perfect, false clue.
3. Using only earlier rows means a row's own answer never enters its value.

## Walkthrough with numbers

### Leaf-wise against level-wise

After the first cut at 4.5, there are two leaves: sizes 1 to 4, and 5 to 8.

- The best cut inside the left leaf lowers the SSE by **2.083**.
- The best cut inside the right leaf lowers it by **1**.

Leaf-wise growth with 3 leaves splits only the left leaf. Its leaves predict **5.333**, **7** and **15**. LightGBM with `num_leaves=3` gives exactly these.

Training SSE: **4.75** with 2 leaves, **2.667** with 3 leaf-wise leaves, and **1.667** with 4 level-wise leaves. Leaf-wise reaches most of the gain with fewer leaves. Its risk is deep, narrow branches on small data, which is why LightGBM also has `max_depth` and `min_child_samples`.

Level-wise trees have 2, 4, 8 and 1024 leaves at depths 1, 2, 3 and 10.

### Histograms

A column with the values 1.2, 3.7, 2.2, 8.9, 5.1, 6.4, 0.3 and 9.8. Sorted: 0.3, 1.2, 2.2, 3.7, 5.1, 6.4, 8.9 and 9.8.

Four bins of two values each, with edges at **1.7, 4.4 and 7.65**. The bin of each value, in the original order: **0, 1, 1, 3, 2, 2, 0 and 3**.

- Exact search would try **7** cuts. With 4 bins: **3**.
- With a million rows and 255 bins: 254 cuts instead of 999999.

The gradients of each bin are added once, and every cut is checked from those sums.

### GOSS

Ten gradients: 9, -8, 1, 0.5, -0.5, 2, -1, 0.2, 0.3 and -0.4. With a = 0.2 and b = 0.2:

- Keep the two largest by size: **9 and -8**.
- From the other eight, sample two, say **0.5 and 0.3**.
- Multiply them by (1 - 0.2) / 0.2 = **4**.

The estimate of the small gradients' sum is 4 times 0.8 = **3.2**. The true sum is **2.1**. One sample is off; but averaged over all **28** possible pairs, the estimate is exactly **2.1**. Only 4 of 10 rows are used.

### CatBoost's ordered encoding

Six customers, in order, with their city and whether they bought:

1. Pune, bought
2. Delhi, did not buy
3. Pune, did not buy
4. Pune, bought
5. Delhi, bought
6. Pune, did not buy

With prior 0.5 and a = 1:

1. Pune, no earlier Pune: (0 + 0.5) / (0 + 1) = **0.5**
2. Delhi, no earlier Delhi: **0.5**
3. Pune, one earlier Pune who bought: (1 + 0.5) / 2 = **0.75**
4. Pune, earlier Punes bought and did not: (1 + 0.5) / 3 = **0.5**
5. Delhi, one earlier Delhi who did not buy: (0 + 0.5) / 2 = **0.25**
6. Pune, earlier Punes 1, 0, 1: (2 + 0.5) / 4 = **0.625**

Plain encoding would give every Pune row 0.5 and every Delhi row 0.5, computed using the rows' own answers. And a city that appears once would get exactly **1** if that customer bought and **0** if not: the answer itself, hidden in a column.

CatBoost repeats this with several random orders of the rows, to reduce the effect of any one order.

## The code

```python
def ordered(cities, ys):
    out = []
    for i, c in enumerate(cities):
        seen = [y for cc, y in zip(cities[:i], ys[:i]) if cc == c]
        out.append((sum(seen) + A * PRIOR) / (len(seen) + A))
    return out
```

With the libraries: `lightgbm.LGBMRegressor(num_leaves=31, max_bin=255)`, with `data_sample_strategy="goss"` for GOSS, and `catboost.CatBoostClassifier(cat_features=[...])`. The code file checks the leaf-wise example against LightGBM. The GOSS and ordered encoding numbers are computed by hand with the published formulas; CatBoost's internal random orders make its own numbers differ.

## What the sighted picture shows

Two tree diagrams side by side. The level-wise tree is balanced and bushy, every branch the same depth. The leaf-wise tree is lopsided: one branch goes deep, others stop early. A histogram picture shows a column's values sorted into a row of bins, with candidate cuts only at the bin edges.

## When it goes wrong

- **Leaf-wise on small data.** It can grow a deep, narrow branch that fits noise. Limit `num_leaves` and `max_depth`.
- **Too few bins.** Fine differences between values are lost.
- **Plain target encoding without ordering.** Leakage and overfitting.
- **Comparing libraries with default settings.** Their defaults differ, so a fair comparison tunes each.

## The most important line

```python
seen = [y for cc, y in zip(cities[:i], ys[:i]) if cc == c]
```

A row may only learn from the rows before it.

## Mental model to keep

### As a picture

LightGBM is a gardener who always prunes, or here grows, wherever the plant would benefit most, instead of working row by row; and who measures with a coarse ruler, because it is much faster and almost as good. CatBoost is a teacher who grades each student's essay using only the essays handed in before it, so no student can mark their own work.

### As a rule, without a picture

LightGBM: leaf-wise growth, histograms of 255 bins, GOSS keeps large gradients and weights the sampled small ones by (1 - a) / b. CatBoost: ordered target statistics with a prior, ordered boosting, symmetric trees.

## If you get confused, explore it by touch

Put six cards in a row, each with a city and a bought mark. Cover all cards except the first. Reveal one at a time, and for each, count only the uncovered cards before it with the same city.

## Check yourself

1. Earlier rows of the same category have targets 1, 1 and 0. With prior 0.5 and a = 1, what is the ordered value?
2. How many leaves does a level-wise tree of depth 6 have?
3. Why can leaf-wise growth overfit more easily?

### Answers

1. (2 + 0.5) / 4 = 0.625.
2. 64.
3. It can keep splitting one branch deeper and deeper, chasing a few examples.

## Try next

- [Voting and averaging](11-voting-and-averaging.md)
