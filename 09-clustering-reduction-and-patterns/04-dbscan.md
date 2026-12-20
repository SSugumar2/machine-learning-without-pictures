# DBSCAN

- **Category**: Clustering, reduction and patterns
- **Graphs used**: people standing along a corridor, given by positions.
- **Prerequisites**: [K-means](02-k-means.md)
- **Code file**: [04-dbscan.py](../code/09-clustering-reduction-and-patterns/04-dbscan.py)

## The idea in plain words

DBSCAN, density-based spatial clustering of applications with noise, finds groups as **crowded areas**, separated by empty space. It does not need k, it finds groups of any shape, and it can say "this person belongs to no group": **noise**.

Two settings:

- **eps:** the radius of a person's neighbourhood.
- **min_samples:** how many people, themselves included, must be within eps to make a crowd.

Every person is one of three kinds:

- **Core:** at least min_samples people within eps.
- **Border:** not core, but within eps of a core person.
- **Noise:** neither.

A group is all core people that can reach each other through chains of core people within eps, plus their border people.

## The example we will use

Nine people stand along a corridor at positions **1, 2, 3, 4, 8, 12, 13, 14 and 20**. eps = **1.5**, min_samples = **3**.

## The equation, piece by piece

```
neighbours(p) = everyone q with distance(p, q) <= eps, p included
core      if  number of neighbours >= min_samples
border    if  not core, and a core person is among its neighbours
noise     otherwise
```

## The derivation

Why DBSCAN can find any shape:

1. A group grows by stepping from core person to core person, each step at most eps.
2. Any chain of such steps is allowed, however it bends.
3. So a group can be a ring, a curve or a snake, as long as it is crowded all along.

K-means cannot do this: its borders are always straight lines halfway between centres.

## Walkthrough with numbers

### Counting neighbours

Within 1.5 of each person, themselves included:

- Position 1: 1 and 2. Count **2**.
- Position 2: 1, 2 and 3. Count **3**.
- Position 3: 2, 3 and 4. Count **3**.
- Position 4: 3 and 4. Count **2**.
- Position 8: alone. Count **1**.
- Position 12: 12 and 13. Count **2**.
- Position 13: 12, 13 and 14. Count **3**.
- Position 14: 13 and 14. Count **2**.
- Position 20: alone. Count **1**.

### The three kinds

- **Core:** 2, 3 and 13.
- **Border:** 1 and 4, next to core 2 and 3; 12 and 14, next to core 13.
- **Noise:** 8 and 20.

### The groups

- **Group 1:** 1, 2, 3 and 4. Core 2 and 3 are within 1.5 of each other.
- **Group 2:** 12, 13 and 14.
- 8 and 20 belong to no group.

scikit-learn's labels: 0, 0, 0, 0, **-1**, 1, 1, 1, **-1**. The label -1 means noise.

### Changing the settings

- **eps 4.5:** everything from 1 to 14 becomes one group, because 8 now connects the two crowds. Only 20 is noise.
- **min_samples 4:** nobody has 4 neighbours within 1.5, so **everyone is noise**.

### OPTICS

OPTICS avoids choosing one eps. For each person it records two things:

- The **core distance:** how far you must reach to find min_samples people. Here, from 1 to 20: 2, 1, 1, 2, 4, 2, 1, 2 and 7.
- The **reachability:** how far the person is from the group visited before them, never less than that neighbour's core distance.

Visiting in the order 1, 2, 3, 4, 8, 12, 13, 14 and 20, the reachabilities are: none for the first, then 2, 1, 1, **4**, **4**, 2, 1 and **6**.

Low values mean "inside a crowd", and jumps mean "a gap". Cutting the list at any height gives the DBSCAN groups for that eps.

### HDBSCAN

HDBSCAN builds the groups for every eps at once, as a tree, and keeps the groups that last longest. With a minimum group size of 3, it gives the labels 0, 0, 0, 0, **0**, 1, 1, 1, -1: it keeps 8 with the first group, and only 20 is noise.

## The code

```python
def neighbours(p):
    return [q for q in POS if abs(p - q) <= EPS]


def core_distance(p):
    return sorted(abs(p - q) for q in POS)[MIN - 1]
```

With scikit-learn: `DBSCAN(eps=1.5, min_samples=3)`, `OPTICS(min_samples=3)` and `HDBSCAN(min_cluster_size=3)`.

## What the sighted picture shows

Dots coloured by group, with noise drawn in grey or as small crosses. Core dots are often drawn larger than border dots. For OPTICS, a reachability plot: a bar per person, in visiting order, with low bars forming valleys for the groups and tall bars as walls between them.

## When it goes wrong

- **Groups of different density.** One eps cannot suit both a tight crowd and a loose one. OPTICS and HDBSCAN handle this better.
- **Choosing eps.** A common method: sort everyone's distance to their k-th nearest neighbour and look for the elbow.
- **Many columns.** Distances become alike, and crowding loses its meaning.
- **Border people between two groups** can be given to either, depending on the order.

## The most important line

```python
core = [p for p in POS if len(neighbours(p)) >= MIN]
```

A group is wherever the crowd is thick enough.

## Mental model to keep

### As a picture

A city seen from a plane at night. The bright areas are towns, whatever their shape. Isolated single lights in the countryside belong to no town. A town is wherever lights are packed closely enough, and it extends as far as the dense lights continue.

### As a rule, without a picture

Count neighbours within eps. Core: at least min_samples. Border: near a core. Noise: the rest. Groups: core people linked through chains, plus their borders. No k needed, any shape, noise allowed.

## If you get confused, explore it by touch

Lay coins along a ruler at the positions of the example. Hold your fingers 1.5 units apart and centre them on each coin, counting coins inside. Mark the coins with 3 or more as core.

## Check yourself

1. With eps 1.5, how many points are within reach of 5 among 5, 6, 7 and 10, itself included?
2. With min_samples 3, is the point at 5 core?
3. Why does DBSCAN not need the number of groups?

### Answers

1. 2: itself and 6.
2. No. It needs 3.
3. Groups come from where the crowds are, not from a chosen number.

## Try next

- [Gaussian mixture and the EM algorithm](05-gaussian-mixture-and-the-em-algorithm.md)
