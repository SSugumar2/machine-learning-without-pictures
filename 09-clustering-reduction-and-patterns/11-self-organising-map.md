# Self-organising map

- **Category**: Clustering, reduction and patterns
- **Graphs used**: people in a room, and three neurons in a row.
- **Prerequisites**: [K-means](02-k-means.md)
- **Code file**: [11-self-organising-map.py](../code/09-clustering-reduction-and-patterns/11-self-organising-map.py)

## The idea in plain words

A self-organising map, SOM, also called a Kohonen map, is a grid of **neurons**. Each neuron holds a position in the data, its **weight**. Training pulls neurons towards the data, but with a twist: when one neuron is pulled, its **neighbours on the grid** are pulled too, a little less.

Over time, neurons that are neighbours on the grid end up near each other in the data. The grid becomes a flat map of the data, in which nearby cells hold similar data.

It is like k-means where the centres are tied together in a fixed grid.

## The example we will use

Three neurons in a row, numbered 0, 1 and 2. Their starting weights:

- Neuron 0: (1, 1)
- Neuron 1: (2, 2)
- Neuron 2: (3, 3)

First, one training step with the data point **(4, 0)**. Then training on eight points in three groups:

- near (0, 0): (0, 0), (0, 1), (1, 0)
- near (9, 9): (9, 9), (9, 8), (8, 9)
- near (5, 0): (5, 0), (5, 1)

## The equation, piece by piece

```
1. find the best matching unit, BMU: the neuron whose weight is nearest to the data point
2. for every neuron k:
       h = e^( -(grid distance from k to BMU)^2 / (2 sigma^2) )
       weight_k = weight_k + rate * h * (data point - weight_k)
```

- **h** is the neighbourhood strength: 1 for the BMU itself, smaller for grid neighbours further along.
- **rate** and **sigma** both shrink during training: first large moves that organise the whole grid, later small moves that fine-tune.

## The derivation

Why the grid ends up ordered:

1. When the BMU moves towards a data point, its grid neighbours move the same way, a bit less.
2. So neighbours on the grid are always pulled in similar directions.
3. Over many steps, they settle near each other in the data.
4. As sigma shrinks, each neuron becomes more independent and settles on its own patch, like a k-means centre.

## Walkthrough with numbers

### One step with (4, 0)

Distances from (4, 0) to the neurons: **3.162, 2.828 and 3.162**. The best matching unit is **neuron 1**.

Neighbourhood strength with sigma 1:

- grid distance 0: **1**
- grid distance 1: **0.607**

Neurons 0 and 2 are both at grid distance 1.

With a rate of 0.5:

- Neuron 1 moves half-way to (4, 0): from (2, 2) to **(3, 1)**.
- Neuron 0 moves 0.5 times 0.607 = 0.303 of the way: from (1, 1) to **(1.91, 0.697)**.
- Neuron 2 moves the same share: from (3, 3) to **(3.303, 2.09)**.

All three moved towards the point, the winner the most.

### Training on eight points

300 steps, with the rate falling from 0.51 to about 0.01 and sigma from 1.1 to about 0.1, starting from (4, 4), (5, 5) and (4, 5). The final weights:

- Neuron 0: **(0.4, 0.3)**, near the (0, 0) group
- Neuron 1: **(4.9, 0.7)**, near the (5, 0) group
- Neuron 2: **(8.5, 8.5)**, near the (9, 9) group

Each data point's winner: the three near (0, 0) go to neuron 0, the three near (9, 9) to neuron 2, and the two near (5, 0) to neuron 1.

The average distance from each point to its winner, the **quantisation error**, is **0.63**.

The middle neuron on the grid, 1, sits between the other two in the data: distance **4.6** to neuron 0 and **8.6** to neuron 2, while neurons 0 and 2 are **11.6** apart. The grid order matches the data.

## The code

```python
import math


def bmu(x, w):
    return min(range(len(w)), key=lambda k: math.dist(x, w[k]))


def update(x, w, rate, sigma):
    b = bmu(x, w)
    out = []
    for k in range(len(w)):
        h = math.exp(-(GRID[k] - GRID[b]) ** 2 / (2 * sigma * sigma))
        out.append([a + rate * h * (xi - a) for a, xi in zip(w[k], x)])
    return out, b
```

There is no SOM in scikit-learn. The package MiniSom is a common choice: `MiniSom(x, y, input_len, sigma, learning_rate)`. It is not used here.

## What the sighted picture shows

A grid of hexagons or squares, each cell coloured by the data it represents, often with a "U-matrix": darker borders between cells whose neurons are far apart, showing the edges between groups like walls on a map.

## When it goes wrong

- **Rate or sigma shrinking too fast.** The grid freezes before it is ordered, and may stay twisted.
- **Grid size.** Too small, and groups merge; too large, and many cells hold nothing.
- **Unscaled columns.** As always with distances.
- **No clear cost.** Unlike k-means, there is no single number that training always lowers, so judge it with the quantisation error and by looking.

## The most important line

```python
h = math.exp(-(GRID[k] - GRID[b]) ** 2 / (2 * sigma * sigma))
```

The winner moves the most, and its grid neighbours follow.

## Mental model to keep

### As a picture

A fishing net thrown over a landscape of hills. Wherever a stone is dropped, the knot of the net nearest to it is pulled down, and the nearby knots are dragged along. After many stones, the net drapes over the land, and neighbouring knots lie on neighbouring ground.

### As a rule, without a picture

Find the nearest neuron. Pull it and its grid neighbours towards the point, by rate times h. Shrink rate and sigma over time. Result: a grid where nearby cells hold similar data.

## If you get confused, explore it by touch

Tie three buttons in a row on a short string. Place a coin on the table. Pull the button closest to the coin towards it: the other two follow, the one next to it more than the one further away.

## Check yourself

1. A neuron at (2, 2) is the winner for the point (6, 2), with rate 0.5. Where does it move along the first column?
2. What is h for grid distance 1 with sigma 1?
3. Why does sigma shrink during training?

### Answers

1. From 2 to 4, since 2 + 0.5 times (6 - 2) = 4. The second column stays 2.
2. 0.607.
3. So that the grid first organises as a whole, then each neuron fine-tunes on its own patch.

## Try next

- [Association rules](12-association-rules.md)
