# K-nearest neighbours

- **Category**: Neighbours, probability and margins
- **Graphs used**: people standing in a room, given by coordinates.
- **Prerequisites**: [Distance measures](01-distance-measures.md), [Splitting and cross-validation](../01-data-preparation/09-splitting-and-cross-validation.md)
- **Code file**: [02-k-nearest-neighbours.py](../code/07-neighbours-probability-and-margins/02-k-nearest-neighbours.py)

## The idea in plain words

To guess something about a new person, ask the people standing nearest to them. For a class, take a vote. For a number, take an average.

K-nearest neighbours, KNN, learns nothing in advance. It simply keeps all the training examples and does the work when a question arrives. This is called a **lazy** learner.

## The example we will use

Seven people stand in a room. Each belongs to team A or team B:

- **Team A:** Asha at (1, 1), Ben at (2, 1), Chitra at (1, 2)
- **Team B:** Dev at (5, 5), Esha at (6, 5), Farid at (5, 6), and Gopal at (3, 3)

So team A stands near the corner at the origin, team B near (5, 5), and Gopal of team B stands alone, closer to team A.

A new person, **Neha**, enters at **(3, 2)**. Which team is she likely in?

For regression, each person also has an exam mark: Asha 50, Ben 55, Chitra 52, Dev 80, Esha 85, Farid 82 and Gopal 60.

## The equation, piece by piece

```
1. measure the distance from the new point to every training point
2. take the k nearest
3. classification: the most common class among them
   regression: the average of their values
```

### Weighted votes

```
weight = 1 / distance
```

A nearer neighbour gets a bigger say. Weighted regression uses the weighted average: sum of (weight times value) / sum of weights.

## The derivation

Why does a small k overfit and a large k underfit? This is the [bias and variance](../01-data-preparation/11-underfitting-overfitting-bias-and-variance.md) trade-off again.

1. With k = 1, the answer depends on a single person. Move Neha slightly, or change one person's team, and the answer can flip. High **variance**.
2. With k equal to everyone, the answer is always the most common team in the whole room, wherever Neha stands. It cannot follow any local pattern. High **bias**.
3. Between these, k averages over enough people to calm the noise, but few enough to stay local.

## Walkthrough with numbers

### The distances from Neha

In order from nearest:

1. Gopal, B: **1**
2. Ben, A: **1.414**
3. Chitra, A: **2**
4. Asha, A: **2.236**
5. Dev, B: **3.606**
6. Esha, B: **4.243**
7. Farid, B: **4.472**

### Votes for different k

- **k = 1:** Gopal alone. Team **B**.
- **k = 3:** Gopal B, Ben A, Chitra A. Team **A**, 2 votes to 1.
- **k = 5:** add Asha A and Dev B. Team **A**, 3 to 2.

With k = 1, a single person standing in an unusual place decided everything.

### Weighted votes with k = 3

- Gopal: 1 / 1 = 1
- Ben: 1 / 1.414 = 0.707
- Chitra: 1 / 2 = 0.5

Team A has **1.207**, team B **1.0**. Still A, but closer than the plain 2 to 1 vote.

### Choosing k by leave-one-out

Take each person out in turn, predict their team from the other six, and count the mistakes:

- k = 1: **1** mistake
- k = 3: **1** mistake
- k = 5: **4** mistakes
- k = 7, which here uses all six others: **4** mistakes

The one mistake for k = 1 and 3 is Gopal himself: his nearest neighbours are all in team A. With k = 5 or more, the vote is swamped by the larger team. k = 1 and 3 tie; k = 3 is the safer choice because it does not rest on one person. An odd k avoids ties between two classes.

### Regression

With k = 3, Neha's predicted mark is the mean of Gopal, Ben and Chitra: (60 + 55 + 52) / 3 = **55.67**. Weighted by 1 / distance: **56.59**, pulled towards Gopal, the nearest.

### The curse of dimensionality

Put 200 random points in a cube and one more random point. Compare its nearest and farthest neighbours:

- 2 columns: nearest / farthest = **0.03**
- 10 columns: **0.37**
- 100 columns: **0.74**
- 1000 columns: **0.92**

In 1000 dimensions, the nearest point is almost as far away as the farthest. "Nearest" loses its meaning.

Another view: to hold 10 percent of points spread evenly in a cube, a smaller cube needs an edge of 0.1 in 1 dimension, **0.316** in 2, **0.794** in 10, and **0.977** in 100. A "neighbourhood" that holds 10 percent of the data covers almost the whole range of every column. It is not local any more.

## The code

```python
import math


def nearest(point, k, people=PEOPLE):
    ranked = sorted(people, key=lambda n: math.dist(point, people[n][0]))
    return [(n, math.dist(point, people[n][0])) for n in ranked[:k]]


def vote(point, k, weighted=False, people=PEOPLE):
    votes = {}
    for n, d in nearest(point, k, people):
        votes[people[n][1]] = votes.get(people[n][1], 0) + (1 / d if weighted else 1)
    return max(votes, key=votes.get), votes
```

With scikit-learn: `KNeighborsClassifier(n_neighbors=3)` and `KNeighborsRegressor`, with `weights="distance"` for weighted votes.

## What the sighted picture shows

A scatter of coloured dots, a new dot marked with a star, and a circle drawn around the star just large enough to hold its k nearest neighbours. Another picture colours the whole square by the predicted class. For k = 1 the border between colours is jagged, with small islands around single dots. For larger k it becomes smoother.

## When it goes wrong

- **No scaling.** See [Distance measures](01-distance-measures.md).
- **Many columns.** The curse of dimensionality. Reduce the columns first.
- **Slow predictions.** Every question measures the distance to every example. Tree structures such as k-d trees and ball trees, or approximate search, make this faster.
- **Unequal classes.** The big class wins most votes. Use weighted votes or balance the data.

## The most important line

```python
ranked = sorted(people, key=lambda n: math.dist(point, people[n][0]))
```

KNN is nothing more than sorting by distance.

## Mental model to keep

### As a picture

Neha walks into a room where everyone wears a team badge, but her own badge is blank. She looks at the three people standing nearest her and takes the badge most of them wear.

### As a rule, without a picture

Sort by distance, take k, vote or average. Small k: jumpy. Large k: blurred. Choose k by cross-validation. Scale. Beware many columns.

## If you get confused, explore it by touch

Lay out coins for team A and buttons for team B on a table, as in the example. Put a marker for Neha at (3, 2). Spread your hand from the marker and touch the objects in order of closeness. Count coins and buttons after one, three and five.

## Check yourself

1. Among the 5 nearest, 3 are A and 2 are B. What does KNN say with k = 5?
2. In 2 dimensions, what edge length holds 1 percent of evenly spread points?
3. Why does k = 1 give a jagged border?

### Answers

1. A.
2. 0.1, because 0.1 times 0.1 = 0.01.
3. Each single training point claims its own small area, even if it is an odd one out.

## Try next

- [Naive Bayes](03-naive-bayes.md)
