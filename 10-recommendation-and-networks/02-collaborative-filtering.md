# Collaborative filtering

- **Category**: Recommendation and networks
- **Graphs used**: none. A table of people and their ratings, given row by row.
- **Prerequisites**: [Covariance and correlation](../00-foundations/15-covariance-and-correlation.md), [K-nearest neighbours](../07-neighbours-probability-and-margins/02-k-nearest-neighbours.md)
- **Code file**: [02-collaborative-filtering.py](../code/10-recommendation-and-networks/02-collaborative-filtering.py)

## The idea in plain words

Collaborative filtering ignores what items are about. It uses only **who rated what**.

- **User-based:** find people whose ratings resemble yours, and look at what they thought of the item.
- **Item-based:** find items that tend to be rated like this item, and look at how you rated those.

It is k-nearest neighbours on a ratings table with holes.

## The example we will use

Five people rate four films, A to D, from 1 to 5. A dash means not rated:

- **Asha:** 5, 4, 1, dash
- **Ben:** 4, 5, 2, 1
- **Chitra:** 1, 2, 5, 4
- **Dev:** 2, dash, 4, 5
- **Esha:** 5, 5, dash, 2

17 of the 20 cells are filled. Films A and B seem to be one kind, C and D another.

## The equation, piece by piece

### User-based

```
similarity(u, v) = Pearson correlation of u's and v's ratings, on the films both rated
prediction(u, item) = mean of u + sum over the k most similar v of sim(u, v) * (v's rating - mean of v)
                                  / sum of |sim(u, v)|
```

- Subtracting each person's mean removes the difference between generous and strict raters.

### Item-based

```
similarity(i, j) = cosine of the two films' columns, after subtracting each person's mean
prediction(u, item) = sum over similar films j that u rated of sim(item, j) * u's rating of j
                      / sum of sim(item, j)
```

Here only films with a positive similarity are used.

## The derivation

Why subtract each person's mean:

1. Asha's average rating is 3.333, and Esha's is 4.
2. A 4 from Esha is just above her usual; a 4 from Asha is clearly above hers.
3. Comparing ratings minus each person's mean compares **how much they liked something compared with their own habit**.
4. The prediction adds the neighbours' differences to the target person's own mean, putting the answer on their scale.

## Walkthrough with numbers

### User means

Asha **3.333**, Ben **3**, Chitra **3**, Dev **3.667**, Esha **4**.

### How similar is Asha to each other person?

- Ben: **0.74**
- Chitra: **-0.981**, almost opposite tastes
- Dev: **-0.73**
- Esha: **0.919**

### Asha and film D, user-based, k = 2

The two most similar people who rated D are **Esha** and **Ben**.

- Esha rated D 2, which is 2 below her mean of 4.
- Ben rated D 1, which is 2 below his mean of 3.

Both rated D well below their usual. The prediction for Asha: 3.333 + (0.919 times -2 + 0.74 times -2) / (0.919 + 0.74) = **1.33**.

### Dev and film B, item-based

After subtracting each person's mean, film B's similarity with:

- A: **0.813**
- C: **-0.737**
- D: **-0.953**

Only A is positively similar. Dev rated A 2, so the prediction is **2**.

## The code

```python
import math


def mean(u):
    vals = [v for v in R[u].values() if v is not None]
    return sum(vals) / len(vals)


def sim_users(u, v):
    both = [i for i in ITEMS if R[u][i] is not None and R[v][i] is not None]
    a = [R[u][i] - mean(u) for i in both]
    b = [R[v][i] - mean(v) for i in both]
    top = sum(x * y for x, y in zip(a, b))
    return top / math.sqrt(sum(x * x for x in a) * sum(y * y for y in b))


def predict_user(u, item, k=2):
    others = [v for v in USERS if v != u and R[v][item] is not None]
    best = sorted(others, key=lambda v: -sim_users(u, v))[:k]
    top = sum(sim_users(u, v) * (R[v][item] - mean(v)) for v in best)
    return mean(u) + top / sum(abs(sim_users(u, v)) for v in best), best


def sim_items(i, j):
    pairs = [(a, b) for a, b in zip(item_vec(i), item_vec(j)) if a is not None and b is not None]
    top = sum(a * b for a, b in pairs)
    return top / math.sqrt(sum(a * a for a, b in pairs) * sum(b * b for a, b in pairs))
```

There is no collaborative filtering in scikit-learn. The package Surprise has `KNNWithMeans(sim_options={"user_based": True})`; it is not used here.

## What the sighted picture shows

A ratings grid with people as rows and films as columns, filled cells shaded by rating and empty cells blank. Arrows from the two most similar rows point to the empty cell being predicted.

## When it goes wrong

- **Sparse tables.** Real tables are over 99 percent empty, so two people may share no rated films.
- **New users and new items.** No ratings, no neighbours: the **cold start** problem. Content-based methods help here.
- **Popular items dominate.** They have the most ratings and appear everywhere.
- **Scale.** Comparing every pair of millions of users is slow. Item-based similarities change more slowly and can be computed ahead.

## The most important line

```python
return mean(u) + top / sum(abs(sim_users(u, v)) for v in best), best
```

Your own average, moved by how much people like you differed from theirs.

## Mental model to keep

### As a picture

Asking friends with the same taste. You know which friends usually agree with you about films. When you wonder about a new film, you ask those friends, and listen to whether they liked it more or less than they usually like things.

### As a rule, without a picture

User-based: similar people, weighted by Pearson correlation, their ratings minus their mean, added to your mean. Item-based: similar films, weighted by adjusted cosine, your own ratings of them. No content needed; needs ratings.

## If you get confused, explore it by touch

Lay out the ratings as stacks of coins in a 5 by 4 grid, leaving three gaps. Find the row whose tall and short stacks match Asha's best, and look at that row's stack in the gap's column.

## Check yourself

1. Your mean is 3. Two neighbours have similarity 0.8 and 0.2, and rated the item 1 above and 1 below their means. What is the prediction?
2. Why can a similarity be negative?
3. What is the cold start problem?

### Answers

1. 3 + (0.8 - 0.2) / 1 = 3.6.
2. Two people may have opposite tastes: one likes what the other dislikes.
3. A new user or item has no ratings, so no neighbours can be found.

## Try next

- [Matrix factorisation](03-matrix-factorisation.md)
