# Association rules

- **Category**: Clustering, reduction and patterns
- **Graphs used**: none. Shopping baskets are given as lists.
- **Prerequisites**: [Probability by counting people](../00-foundations/16-probability-by-counting.md)
- **Code file**: [12-association-rules.py](../code/09-clustering-reduction-and-patterns/12-association-rules.py)

## The idea in plain words

Association rules find things that often happen together, such as items bought in the same basket: "people who buy bread often buy milk". A rule is written **A -> C**: if a basket has A, it often has C.

Five numbers judge a rule:

- **Support:** how often A and C appear together, out of all baskets.
- **Confidence:** out of baskets with A, how often C is there too.
- **Lift:** how much more often C appears with A than in general.
- **Leverage:** how much more often A and C appear together than they would by chance.
- **Conviction:** how much more often the rule would be wrong if A and C were unrelated.

Counting every possible combination of items is impossible for large shops. **Apriori** and **FP-growth** find the frequent combinations efficiently.

## The example we will use

Six baskets:

1. bread, milk
2. bread, butter, milk
3. bread, butter
4. milk, tea
5. bread, butter, milk, tea
6. bread, milk

## The equation, piece by piece

```
support(A)      = baskets containing A / all baskets
confidence(A->C) = support(A and C) / support(A)
lift            = confidence / support(C)
leverage        = support(A and C) - support(A) * support(C)
conviction      = (1 - support(C)) / (1 - confidence)
```

- Lift 1 and leverage 0 mean A and C are unrelated.
- Lift above 1: they come together more than by chance.
- Conviction is infinite when the confidence is 1: the rule is never wrong.

## The derivation

### The Apriori principle

1. If a set of items appears in a basket, every smaller set inside it appears too.
2. So a set can never be more common than any of its parts.
3. Turned around: if a set is rare, every larger set containing it is rare too.
4. So once a set fails the minimum support, all its larger sets can be skipped without counting.

### Why confidence alone can mislead

1. If C is in almost every basket, confidence(A -> C) is high for any A.
2. Lift divides by support(C), so it asks whether A really makes C more likely.

## Walkthrough with numbers

### Supports

- bread: 5 of 6 = **0.833**
- milk: **0.833**
- butter: **0.5**
- tea: **0.333**

### Four rules

Each list gives support, confidence, lift, leverage and conviction.

- **bread -> milk:** 0.667, 0.8, **0.96**, -0.028, 0.833. Common, but bread makes milk slightly **less** likely than usual. Lift below 1.
- **milk -> bread:** the same numbers here. Support, lift and leverage are always the same both ways; confidence and conviction can differ.
- **butter -> bread:** 0.5, **1.0**, **1.2**, 0.083, infinite. Every basket with butter has bread.
- **tea -> milk:** 0.333, 1.0, 1.2, 0.056, infinite. Also never wrong, but only seen twice.

### Apriori, minimum support 0.5

**Level 1.** Keep bread, butter and milk. Drop tea, at 0.333.

**Level 2.** Pairs from the kept items:

- bread and butter: **0.5**, kept
- bread and milk: **0.667**, kept
- butter and milk: **0.333**, dropped

**Level 3.** The only candidate, bread, butter and milk, contains butter and milk, which failed. So it is **skipped without counting**. Its support would have been 0.333 anyway.

With 4 items there are 15 possible sets; with 100 items, more than 10^30.

### FP-growth

FP-growth first sorts items by how often they appear: **bread, milk, butter, tea**. Then it writes each basket as a path in that order into a tree, sharing common beginnings and counting how many baskets pass through each node.

The tree, each node with its count:

- bread 5
  - bread > milk 4
    - bread > milk > butter 2
      - bread > milk > butter > tea 1
  - bread > butter 1
- milk 1
  - milk > tea 1

Six baskets became 7 nodes. All frequent sets can be read from the tree without going back to the baskets. The package mlxtend finds the same **5** frequent sets with both Apriori and FP-growth.

## The code

```python
def support(items):
    return sum(items <= b for b in BASKETS) / N


def rule(a, c):
    sa, sc, sac = support(a), support(c), support(a | c)
    conf = sac / sa
    lift = conf / sc
    lev = sac - sa * sc
    conv = (1 - sc) / (1 - conf) if conf < 1 else float("inf")
    return [r(sac), r(conf), r(lift), r(lev), r(conv) if conv != float("inf") else -1]
```

With the package mlxtend: `apriori(df, min_support=0.5)`, `fpgrowth(df, min_support=0.5)` and `association_rules(sets, metric="lift")`.

## What the sighted picture shows

A table of rules sorted by lift, or a network where items are dots and rules are arrows, with thicker arrows for higher confidence. Sometimes a scatter plot of rules, with support on x and confidence on y, and lift as the colour.

## When it goes wrong

- **Trusting confidence alone.** Common items make every rule look confident.
- **Rules from few baskets.** tea -> milk has a confidence of 1 from two baskets.
- **Too low a minimum support.** Millions of rules, most meaningless.
- **Reading rules as causes.** Bread does not cause milk; both are just bought often.

## The most important line

```python
lift = conf / sc
```

A rule only matters if A makes C more likely than C already is.

## Mental model to keep

### As a picture

A shopkeeper watching her counter. She notices which items are put down together. But she is careful: milk is in almost every basket, so "milk with bread" means little. "Butter, and therefore bread" means more, because bread comes along with butter even more often than usual.

### As a rule, without a picture

Support: together over all. Confidence: together over A. Lift: confidence over support of C. Leverage: together minus the chance product. Apriori: a rare set makes all its larger sets rare. FP-growth: a shared tree of sorted baskets.

## If you get confused, explore it by touch

Write each basket on a card, with one bead per item: different shapes for bread, milk, butter and tea. Count the cards with a bread bead, then among those the cards with a milk bead too.

## Check yourself

1. support(A and C) = 0.3 and support(A) = 0.5. What is the confidence?
2. With support(C) = 0.4, what is the lift?
3. Why can Apriori skip a set without counting it?

### Answers

1. 0.6.
2. 1.5.
3. One of its smaller sets is already rare, so it cannot be common.

## Try next

- [Anomaly detection](13-anomaly-detection.md)
