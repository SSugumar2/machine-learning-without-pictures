# Matrix factorisation

- **Category**: Recommendation and networks
- **Graphs used**: none. A table of ratings, given row by row.
- **Prerequisites**: [Collaborative filtering](02-collaborative-filtering.md), [Singular value decomposition](../09-clustering-reduction-and-patterns/08-singular-value-decomposition.md), [Gradient descent by amount of data](../05-gradient-descent-and-optimisers/02-gradient-descent-by-amount-of-data.md)
- **Code file**: [03-matrix-factorisation.py](../code/10-recommendation-and-networks/03-matrix-factorisation.py)

## The idea in plain words

Matrix factorisation gives every person and every item a short list of hidden numbers, called **factors**. A predicted rating is the overall mean plus the dot product of the person's factors and the item's factors.

The factors are learned from the **known** ratings only, by stochastic gradient descent. Nobody tells the method what the factors mean; it discovers patterns such as "likes action" or "likes romance".

It is like the [Singular value decomposition](../09-clustering-reduction-and-patterns/08-singular-value-decomposition.md) of the ratings table, but it works with a table full of holes.

## The example we will use

The ratings table from [Collaborative filtering](02-collaborative-filtering.md):

- **Asha:** 5, 4, 1, dash
- **Ben:** 4, 5, 2, 1
- **Chitra:** 1, 2, 5, 4
- **Dev:** 2, dash, 4, 5
- **Esha:** 5, 5, dash, 2

17 known ratings, with a mean of **3.353**. First, one factor per person and per film.

## The equation, piece by piece

```
prediction(u, i) = mean + p_u . q_i
cost = sum over known ratings of (rating - prediction)^2 + lambda * (|p_u|^2 + |q_i|^2)
```

- **p_u** is the person's list of factors, and **q_i** the film's.
- **lambda** is a penalty that keeps the factors small, as in [Ridge regression (L2)](../06-regression-models/05-ridge-regression-l2.md).

For each known rating, in random order:

```
error = rating - prediction
p_u = p_u + rate * (error * q_i - lambda * p_u)
q_i = q_i + rate * (error * p_u - lambda * q_i)
```

## The derivation

1. For one rating, the cost is (y - mean - p . q)^2 + lambda (|p|^2 + |q|^2).
2. The slope with respect to p is -2 error times q + 2 lambda p.
3. Taking a step downhill, and folding the 2 into the rate: p moves by rate times (error times q - lambda times p).
4. The same for q, with the roles swapped.

Each person's factors are pulled towards the factors of the films they rated highly, and away from those they rated low. Each film's factors are pulled the same way by the people. Over many rounds they settle into a shared map of tastes.

## Walkthrough with numbers

### One step by hand

All factors start at 0.5. The rate is 0.02, and lambda 0.02.

Asha rated film A 5. The prediction: 3.353 + 0.5 times 0.5 = **3.603**. The error: **1.397**.

New factors: Asha's becomes 0.5 + 0.02 times (1.397 times 0.5 - 0.02 times 0.5) = **0.5138**, and film A's the same, **0.5138**. Both moved up a little, so the next guess for Asha and A will be higher.

### Training with one factor

From random starting values, with lambda 0.02. The root mean squared error on the known ratings: **1.633** at the start, then **1.617** after 1 round, **1.53** after 10, **0.532** after 100, and **0.532** after 3000.

The learned factors:

- People: Asha **1.33**, Ben **1.21**, Chitra **-1.23**, Dev **-0.94**, Esha **1.29**
- Films: A **1.25**, B **1.02**, C **-1.3**, D **-1.23**

One factor has found the pattern: positive people like films A and B, negative people like films C and D. Nobody said this; it came from the ratings.

### The missing ratings

- **Asha, film D:** 3.353 + 1.33 times -1.23 = **1.72**. Low: she likes the other kind.
- **Dev, film B:** **2.39**.
- **Esha, film C:** **1.68**.

### Too many factors

With **two** factors and no penalty, the known ratings are fitted much better, an error of **0.239**, but the prediction for Asha and D becomes **4.98**. With 17 ratings, the second factor learned noise. With a penalty of 0.1, the error is **0.288** and the prediction **3.26**, still too high.

On so little data, one factor is the honest choice. Choose the number of factors and the penalty by validation on held-out ratings.

### Why it scales

With one factor, the 5 people and 4 films need only **9** numbers. With a million users, 100000 films and 50 factors: **55 million** numbers, against **100 billion** cells in the full table.

## The code

```python
def guess(P, Q, u, i):
    return MU + sum(a * b for a, b in zip(P[u], Q[i]))


def sgd_step(P, Q, u, i, y, lam):
    err = y - guess(P, Q, u, i)
    pu, qi = P[u][:], Q[i][:]
    P[u] = [p + RATE * (err * q - lam * p) for p, q in zip(pu, qi)]
    Q[i] = [q + RATE * (err * p - lam * q) for p, q in zip(pu, qi)]
    return err
```

With the package Surprise: `SVD(n_factors=1)`, which also adds a bias for each person and item. For implicit data, such as clicks instead of ratings, alternating least squares is common, for example in the package implicit. Neither is used here.

## What the sighted picture shows

A ratings table drawn as the product of two thin tables: a tall one with a row of factors per person, and a wide one with a column of factors per film. For two factors, people and films are often drawn as dots on the same plane, with each person near the films they like.

## When it goes wrong

- **Too many factors** for the data, as shown.
- **No penalty.** Factors grow to fit noise.
- **Cold start.** A person with no ratings has no factors.
- **Learning rate.** Too large, and the factors explode; too small, and training takes forever.

## The most important line

```python
P[u] = [p + RATE * (err * q - lam * p) for p, q in zip(pu, qi)]
```

Each rating pulls the person and the film towards each other, a little.

## Mental model to keep

### As a picture

A map of tastes on which every person and every film is a pin. A person likes films whose pins point the same way as theirs. Each known rating nudges the two pins: closer if the rating was high, apart if it was low. After many nudges, the map explains the ratings, and the empty cells can be read off it.

### As a rule, without a picture

Prediction = mean + person factors dot film factors. Learn the factors from known ratings by stochastic gradient descent with a penalty. Choose the number of factors and the penalty by validation.

## If you get confused, explore it by touch

Give each person a card with an arrow pointing left or right, and each film the same. A high rating means the arrows should point the same way, a low one opposite. Turn the cards until most ratings agree, then read off the missing pairs.

## Check yourself

1. The mean is 3, a person's factor is 2, and a film's is -0.5. What is the prediction?
2. With those factors, the person actually rated the film 4. What is the error?
3. Why can more factors give a worse prediction?

### Answers

1. 3 - 1 = 2.
2. 4 - 2 = 2.
3. With few ratings, extra factors fit noise in the known ratings.

## Try next

- [Networks and their centralities](04-networks-and-their-centralities.md)
