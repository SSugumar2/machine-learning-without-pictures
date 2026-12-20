# Searching for settings

- **Category**: Data preparation
- **Graphs used**: one, as a list. x is the learning rate on a log scale, and y is the score.
- **Prerequisites**: [Splitting and cross-validation](09-splitting-and-cross-validation.md), [The learning rate](../05-gradient-descent-and-optimisers/03-the-learning-rate.md)
- **Code file**: [10-searching-for-settings.py](../code/01-data-preparation/10-searching-for-settings.py)

## The idea in plain words

Some numbers are not learned by the model. You choose them before training: the learning rate, the depth of a tree, the strength of a penalty. They are called **hyperparameters**, and the right values depend on the data.

To choose them, try several values, measure each with cross-validation, and keep the best. There are three ways to decide which values to try:

- **Grid search:** every combination from fixed lists.
- **Random search:** random combinations.
- **Bayesian search:** use the results so far to guess where to try next.

## The example we will use

Two settings:

- the learning rate, as a power of 10: from 10^-4 to 10^-1, written as -4 to -1
- the tree depth: 2, 4, 6 or 8

A made-up validation score, which in real life would come from cross-validation:

```
score = 0.9 - 0.04 * (rate + 2.5)^2 - 0.002 * (depth - 4)^2
```

The best possible is **0.9**, at a rate of -2.5 and a depth of 4. Notice that the rate matters much more than the depth.

## The equation, piece by piece

- **Grid:** with a values for one setting and b for another, try a times b combinations.
- **Random:** draw n combinations at random from the ranges.
- **Bayesian:** fit a simple model of "score given settings" to the tries so far, and try next where that model promises the most.

Each try costs one full cross-validation: with 5 folds, 5 trainings.

## The derivation

Why does random search usually beat a grid of the same size?

1. Suppose only one setting really matters, here the rate.
2. A grid of 4 by 4 tries 16 combinations, but only **4 different rates**. Each rate is tried 4 times with different depths, which hardly matter.
3. 16 random tries give **16 different rates**.
4. So random search explores the important setting four times as finely, for the same cost.

In practice we rarely know which setting matters most, and that is exactly why random search is the safer choice.

## Walkthrough with numbers

### Grid search

Rates -4, -3, -2, -1 and depths 2, 4, 6, 8: **16** tries. The best is a rate of **-3** with depth 4, scoring **0.89**. The true best, -2.5, lies between two grid lines, so the grid could never find it.

### Random search

16 random tries with a fixed seed give **16 different rates**. The best is a rate of **-2.81** with depth 4, scoring **0.8962**. Closer than the grid.

### Bayesian search, in its simplest form

Try three rates first, with depth 4:

- rate -4: score **0.81**
- rate -3: score **0.89**
- rate -1: score **0.81**

Fit a parabola through these three points. It is `0.65 - 0.2 * rate - 0.04 * rate^2`. Its top is at -0.2 / (2 times 0.04) = **-2.5**. Try there next, and the score is 0.9: the best possible, after only four tries.

It worked perfectly because our score really is a parabola. Real Bayesian search uses a flexible model with its own uncertainty, usually a Gaussian process or a tree-based model, and balances "try where it looks best" against "try where we know little".

### The cost

- 16 random tries with 5 folds: **80** trainings.
- A grid of 4 by 4 by 4 with 5 folds: **320**.

Grids grow very quickly with each extra setting.

### Searching on a log scale

Learning rates and penalty strengths should be searched in multiples: 0.0001, 0.001, 0.01, 0.1. Searching in equal steps from 0.0001 to 0.1 would put almost every try near 0.1.

## The code

```python
def score(rate_power, depth):
    """A made-up validation score. Only the learning rate matters much."""
    return 0.9 - 0.04 * (rate_power + 2.5) ** 2 - 0.002 * (depth - 4) ** 2


def grid(values_a, values_b):
    return [(a, b) for a in values_a for b in values_b]


def best(points):
    return max(points, key=lambda p: score(*p))
```

With scikit-learn: `GridSearchCV`, `RandomizedSearchCV`, and `HalvingRandomSearchCV`, which drops poor settings early. The package Optuna does Bayesian-style search.

## What the sighted picture shows

A square with the two settings on the axes. The grid is a neat pattern of 16 dots in 4 rows and 4 columns. Random search is 16 dots scattered across the square, and their shadows on the rate axis fall in 16 different places, while the grid's shadows fall in only 4. Often a heat map shows the score over the square, with the best region as a bright patch.

## When it goes wrong

- **Reporting the search score as the final score.** You picked the best of many tries, so it is a little lucky. Test on a set that the search never saw.
- **Ranges that are too narrow.** If the best value is at the edge of your range, widen it.
- **Too many settings at once.** Fix the ones that matter little to sensible defaults.
- **Different random seeds.** Two runs with the same settings can differ. Small differences in score may be noise.

## The most important line

```python
return max(points, key=lambda p: score(*p))
```

Every method ends the same way: measure each try and keep the best. They differ only in which points they try.

## Mental model to keep

### As a picture

Looking for the best spot for a radio aerial on a roof. A grid places it at fixed marks. Random search places it anywhere, many times. Bayesian search listens to how the signal changed between the last tries, and moves towards where it seems to be getting better.

### As a rule, without a picture

Grid: all combinations, explodes with many settings. Random: same budget, finer on what matters. Bayesian: learns from earlier tries. Search rates on a log scale. Keep a final test set.

## If you get confused, explore it by touch

On a chessboard, put 4 coins in a 2 by 2 block, like a small grid. Put 4 more coins on squares in 4 different columns, as random search would. Slide every coin down its column to the near edge. The block lands on only 2 squares; the other four coins land on 4.

## Check yourself

1. One setting has 3 values, another 4, a third 5. How many grid tries?
2. With 3 folds, how many trainings is that?
3. The best value found is at the edge of the range. What do you do?

### Answers

1. 60.
2. 180.
3. Widen the range and search again.

## Try next

- [Underfitting, overfitting, bias and variance](11-underfitting-overfitting-bias-and-variance.md)
