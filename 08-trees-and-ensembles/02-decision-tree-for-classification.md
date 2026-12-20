# Decision tree for classification

- **Category**: Trees and ensembles
- **Graphs used**: none. Trees are given as nodes and their children.
- **Prerequisites**: [How a split is chosen](01-how-a-split-is-chosen.md)
- **Code file**: [02-decision-tree-for-classification.py](../code/08-trees-and-ensembles/02-decision-tree-for-classification.py)

## The idea in plain words

A decision tree is a set of questions arranged like a family tree. Start at the first question, the **root**. Each answer leads to a **child** node, which asks another question, until a node that gives an answer, a **leaf**.

To build one, choose the best question for all the data, split the data, and do the same again inside each group. Stop when a group is pure or no question helps.

Three classic ways to do this:

- **ID3:** categories only, information gain, one branch for each value.
- **C4.5:** gain ratio, and number columns with a cut.
- **CART:** every question has exactly two answers, and uses Gini. scikit-learn uses CART.

## The example we will use

The ten cricket days from [How a split is chosen](01-how-a-split-is-chosen.md): weather, wind, temperature, and whether the match was played. 6 played, 4 not.

## How we write a tree

Each node has a number. We say what it asks, how many played and not-played days reach it, and what its children are. Children are listed in a fixed order: for categories in alphabetical order, and for a cut, "at most" first, then "above".

## The equation, piece by piece

```
build(group):
    if the group is pure, or no question helps:
        return a leaf with the most common class
    choose the question with the largest gain
    for each answer: build(the part of the group with that answer)
```

This is **recursion**: the function calls itself on smaller and smaller groups.

## The derivation

Why does building stop?

1. Every question that is used splits a group into smaller groups.
2. A question is only used if its gain is above 0, which needs at least two non-empty groups.
3. Groups cannot get smaller forever: at worst, they reach one day each, which is pure.
4. So the building always stops, and the tree has at most as many leaves as rows.

## Walkthrough with numbers

### ID3, using weather and wind only

**Node 1**, the root, holds all 10 days, 6 played and 4 not. It asks: which wind? Wind has the larger gain, 0.256 against 0.171.

- Its first child, for strong wind, is **node 2**.
- Its second child, for weak wind, is **node 6**.

**Node 2**, strong wind: 1 played, 3 not. It asks: which weather? The gain inside this group is 0.811, the whole entropy, because the weather separates it perfectly.

- Cloudy: **node 3**, a leaf: played. 1 day.
- Rainy: **node 4**, a leaf: not played. 2 days.
- Sunny: **node 5**, a leaf: not played. 1 day.

**Node 6**, weak wind: 5 played, 1 not. It asks: which weather? Gain 0.191.

- Cloudy: **node 7**, a leaf: played. 1 day.
- Rainy: **node 8**, a leaf: played. 2 days.
- Sunny: **node 9**, a leaf: played. 2 played and 1 not.

Node 9 is not pure, but no question is left: weather and wind are both used. The three sunny days with weak wind were 30 degrees, not played; 24, played; and 22, played. Only temperature could tell them apart, and ID3 here does not use it.

The tree has **6** leaves. Notice that all three children of node 6 say "played". Its question changed nothing. [Pruning](04-pruning.md) removes such questions.

### C4.5 and CART, now with temperature

Both choose the same tree here:

**Node 1**, all 10 days, asks: is the temperature at most 19.5?

- Yes: **node 2**, a leaf: not played. 0 played, 2 not.
- No: **node 3**, 6 played, 2 not.

**Node 3** asks: is the temperature at most 29?

- Yes: **node 4**, a leaf: played. 6 played, 0 not.
- No: **node 5**, a leaf: not played. 0 played, 2 not.

Only **3** leaves, and every day is classified correctly. In node 3, the Gini drop of this cut is **0.375**, the whole Gini of the group, against only 0.042 for the wind question.

In words: matches are played when the temperature is from 20 to 29 degrees.

### New days

- Sunny, strong wind, 25 degrees: ID3 says **not played**, CART says **played**.
- Rainy, weak wind, 17 degrees: ID3 says **played**, CART says **not played**.
- Cloudy, weak wind, 33 degrees: ID3 says **played**, CART says **not played**.

Two trees that both fit the training data well can disagree on new days. Ten days are not enough to know which is right.

### How the three differ

- **ID3** makes one branch per category value and only handles categories.
- **C4.5** uses gain ratio, handles numbers with a cut, and can handle missing values.
- **CART** always asks yes-or-no questions. For a category, the question is "is the weather sunny?" against all others. It can also do regression.

## The code

```python
def best_split(rows, cols, measure, use_ratio=False):
    """Returns (score, column, cut) of the best split, or None."""
    options = []
    for c in cols:
        if c == 2:
            vals = sorted(set(d[2] for d in rows))
            for a, b in zip(vals, vals[1:]):
                cut = (a + b) / 2
                g = gain(rows, 2, measure, cut)
                options.append((g / split_info(rows, 2, cut) if use_ratio else g, 2, cut))
        elif len(set(d[c] for d in rows)) > 1:
            g = gain(rows, c, measure)
            options.append((g / split_info(rows, c) if use_ratio else g, c, None))
    options = [o for o in options if o[0] > 1e-12]
    return max(options, key=lambda o: o[0]) if options else None


def build(rows, cols, measure=entropy, use_ratio=False, binary=False, out=None, depth=0):
    """Writes one line per node: depth, the question or the answer, and the counts."""
    out = [] if out is None else out
    ys = labels(rows)
    counts = f"{ys.count('yes')} yes {ys.count('no')} no"
    if binary:
        b = best_binary(rows)
    else:
        b = best_split(rows, cols, measure, use_ratio)
    if len(set(ys)) == 1 or b is None:
        out.append((depth, "answer " + max(set(ys), key=ys.count), counts))
        return out
    score, c, cut = b
    name = [k for k, v in COLS.items() if v == c][0]
    if binary and cut is not None and c != 2:
        out.append((depth, f"is {name} {cut}?", counts))
        build([d for d in rows if d[c] == cut], cols, binary=True, out=out, depth=depth + 1)
        build([d for d in rows if d[c] != cut], cols, binary=True, out=out, depth=depth + 1)
        return out
    if cut is not None:
        out.append((depth, f"is {name} at most {cut}?", counts))
    else:
        out.append((depth, f"which {name}?", counts))
    for key, g in sorted(groups(rows, c, cut).items(), key=lambda kv: (kv[0] != "low", kv[0])):
        build(g, cols, measure, use_ratio, binary, out, depth + 1)
    return out
```

With scikit-learn: `DecisionTreeClassifier`. On the temperature column alone it finds the same cuts, **19.5** and **29**, and 3 leaves. `export_text(tree)` prints a tree as indented text, which a screen reader reads line by line.

## What the sighted picture shows

A diagram drawn upside down, with the root box at the top and arrows to child boxes below. Each box shows its question, its counts and often a colour for its majority class. Leaves sit at the bottom.

## When it goes wrong

- **Growing until every leaf is pure.** The tree learns the noise. See [Pruning](04-pruning.md).
- **Small changes in the data.** A different first question changes the whole tree. Trees have high variance, which [Bagging](05-bagging.md) and [Random forest](06-random-forest.md) reduce.
- **Straight diagonal borders.** A tree can only cut along one column at a time, so a diagonal border becomes a staircase.
- **Categories with many values** in scikit-learn. They must be turned into numbers first.

## The most important line

```python
build(g, cols, measure, use_ratio, binary, out, depth + 1)
```

The tree is the same small step, repeated inside every group.

## Mental model to keep

### As a picture

A guessing game of twenty questions. Each question is chosen to split the remaining possibilities as cleanly as possible, and each answer leads to the next question, until the answer is clear.

### As a rule, without a picture

Choose the best question, split, repeat in each group, stop when pure or stuck. ID3: categories and gain. C4.5: gain ratio and number cuts. CART: yes-or-no questions with Gini. Read a tree as nodes and children.

## If you get confused, explore it by touch

Write each of the ten days on a card. Make a pile of all cards. Sort it into two piles by "temperature at most 19.5". Then sort the larger pile by "at most 29". Feel that every final pile holds only one answer.

## Check yourself

1. A group has 2 yes and 2 no, and a question splits it into one group of 2 yes and one of 2 no. What is the gain?
2. How many leaves can a tree have at most with 10 rows?
3. Why did ID3 leave node 9 impure?

### Answers

1. 1, the whole starting entropy.
2. 10.
3. No unused question was left that could separate its days.

## Try next

- [Regression tree](03-regression-tree.md)
