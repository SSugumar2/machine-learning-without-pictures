# How a split is chosen

- **Category**: Trees and ensembles
- **Graphs used**: none. Groups are given as counts.
- **Prerequisites**: [Information](../00-foundations/19-information.md), [Probability by counting people](../00-foundations/16-probability-by-counting.md)
- **Code file**: [01-how-a-split-is-chosen.py](../code/08-trees-and-ensembles/01-how-a-split-is-chosen.py)

## The idea in plain words

A decision tree asks one question at a time, such as "is the wind strong?", and sends each example down one branch. To build a good tree, each question should leave the groups as **pure** as possible: ideally all "yes" on one side and all "no" on the other.

To compare questions we need a number for how mixed a group is. Two are common:

- **Entropy:** the information measure from [Information](../00-foundations/19-information.md).
- **Gini impurity:** the chance that two examples drawn at random from the group have different labels.

The best question is the one that lowers the mixing the most. For a number target, the mixing is measured by the **variance**.

## The example we will use

Ten days of a local cricket club. On each day we know the weather, the wind, the temperature, and whether the match was played.

1. Sunny, weak wind, 30 degrees: not played
2. Sunny, strong, 32: not played
3. Sunny, weak, 24: played
4. Cloudy, weak, 28: played
5. Cloudy, strong, 22: played
6. Rainy, weak, 20: played
7. Rainy, strong, 18: not played
8. Rainy, weak, 21: played
9. Sunny, weak, 22: played
10. Rainy, strong, 19: not played

Played on **6** days, not played on **4**.

## The equation, piece by piece

```
entropy = - sum over classes of p * log2(p)
gini    = 1 - sum over classes of p^2
```

- **p** is the share of the group in each class.
- Both are 0 for a pure group and largest for an even mix.

```
information gain = entropy before - weighted average of entropy after
weighted average = sum over groups of (group size / all) * entropy of group
```

```
gain ratio = information gain / split information
split information = - sum over groups of (group size / all) * log2(group size / all)
```

For a number target, replace entropy by the variance. This is **variance reduction**.

## The derivation

### Why Gini is the chance of a mismatch

1. Draw two examples, with replacement. The chance that both are of class c is p_c times p_c.
2. The chance that they match is the sum of p_c^2 over all classes.
3. The chance that they differ is **1 minus that sum**.

### Why gain ratio is needed

1. A column with a different value on every row, such as the date, splits the data into groups of one.
2. Every group of one is pure, so its entropy is 0 and the gain is the full starting entropy: the largest possible.
3. But such a split is useless for new days.
4. Split information is large for a split into many small groups. Dividing by it punishes them.

## Walkthrough with numbers

### At the start

6 played and 4 not: entropy **0.971**, Gini **0.48**.

### The weather question

- Cloudy: 2 played, 0 not. Entropy **0**.
- Rainy: 2 played, 2 not. Entropy **1**.
- Sunny: 2 played, 2 not. Entropy **1**.

Weighted average: 0.2 times 0, plus 0.4 times 1, plus 0.4 times 1 = 0.8. Gain: 0.971 - 0.8 = **0.171**.

### The wind question

- Strong: 1 played, 3 not. Entropy **0.811**.
- Weak: 5 played, 1 not. Entropy **0.65**.

Gain: **0.256**. Better than weather.

### The temperature question

For a number column, try a cut halfway between each pair of neighbouring values. The values are 18, 19, 20, 21, 22, 24, 28, 30 and 32, so the cuts are 18.5, 19.5, 20.5, 21.5, 23, 26, 29 and 31.

The gains, in that order: 0.144, **0.322**, 0.091, 0.02, 0.02, 0.091, **0.322** and 0.144.

The best cuts are 19.5 and 29, with a gain of **0.322**. At 19.5, the two coldest days, both not played, go to one side, and the other eight days, 6 played and 2 not, go to the other. The first cut found, 19.5, is kept.

So by information gain: temperature 0.322, wind 0.256, weather 0.171.

### Gain ratio

The split information is **1.522** for weather (three groups), **0.971** for wind, and **0.722** for temperature at 19.5 (a small group and a large one).

Gain ratios: weather **0.112**, wind **0.264**, temperature **0.446**.

And the day number as a column? Its gain is the full **0.971**, the best of all, but its gain ratio is only **0.292**, below temperature.

### Gini

The drops in Gini are 0.08 for weather, 0.163 for wind, and 0.18 for temperature, again at 19.5. Gini and entropy usually choose the same question.

Some reference values: a 50 to 50 mix has entropy 1 and Gini 0.5. A 90 to 10 mix has entropy 0.469 and Gini 0.18. A pure group has 0 for both.

### Variance reduction for a number

Suppose we want to predict the hours played each day: 0, 0, 3, 4, 4, 5, 0, 4, 3 and 0. Their variance is **3.81**.

The drops in variance are 0.835 for weather, 1.127 for wind, and **1.322** for temperature at 19.5. Temperature again.

## The code

```python
import math


def entropy(ys):
    n = len(ys)
    return -sum(ys.count(c) / n * math.log2(ys.count(c) / n) for c in set(ys))


def gini(ys):
    n = len(ys)
    return 1 - sum((ys.count(c) / n) ** 2 for c in set(ys))


def gain(rows, col, measure=entropy, cut=None):
    n = len(rows)
    after = sum(len(g) / n * measure(labels(g)) for g in groups(rows, col, cut).values())
    return measure(labels(rows)) - after


def split_info(rows, col, cut=None):
    n = len(rows)
    return -sum(len(g) / n * math.log2(len(g) / n) for g in groups(rows, col, cut).values())
```

With scikit-learn: `DecisionTreeClassifier(criterion="entropy")` or `"gini"`, and `DecisionTreeRegressor(criterion="squared_error")`. For the temperature column alone, scikit-learn chooses the same cut, 19.5.

## What the sighted picture shows

A box for the whole group with a small bar of two colours showing the mix, and arrows down to smaller boxes, one per answer, each with its own bar. A good split has bars of nearly one colour. Another common picture plots entropy and Gini against the share of one class: both are arches, 0 at the ends and highest in the middle, with entropy's arch higher.

## When it goes wrong

- **Columns with many values.** Information gain prefers them. Use gain ratio, or binary splits only, as CART does.
- **Ties.** Two cuts may be equally good. Libraries keep the first or choose at random.
- **Greedy choice.** The best first question does not always lead to the best tree. Trees never look ahead.

## The most important line

```python
after = sum(len(g) / n * measure(labels(g)) for g in groups(rows, col, cut).values())
```

The mixing after a question is the average mixing of its groups, weighted by their sizes.

## Mental model to keep

### As a picture

Sorting a box of mixed red and blue beads by asking questions about them. A good question, such as "is it big?", gives one box of mostly red and one of mostly blue. A poor question gives two boxes that are still half and half.

### As a rule, without a picture

Entropy and Gini measure mixing, 0 when pure. Gain = mixing before minus the size-weighted mixing after. Try every column and every cut, keep the largest gain. Gain ratio punishes splits into many small groups. For numbers, use variance.

## If you get confused, explore it by touch

Put 6 coins and 4 buttons in a bowl. Split them into two bowls by a rule, such as "the 2 objects nearest you". Feel how pure each bowl is. Try another rule and compare.

## Check yourself

1. A group has 3 of one class and 1 of the other. What are its entropy and Gini?
2. A question splits a group into two pure halves. What is the information gain if the group started at entropy 1?
3. Why does information gain like a column such as the date?

### Answers

1. Entropy 0.811, Gini 0.375.
2. 1.
3. It splits the data into groups of one, which are all pure.

## Try next

- [Decision tree for classification](02-decision-tree-for-classification.md)
