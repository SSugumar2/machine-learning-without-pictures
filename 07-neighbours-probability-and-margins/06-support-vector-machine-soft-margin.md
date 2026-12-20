# Support vector machine: soft margin

- **Category**: Neighbours, probability and margins
- **Graphs used**: people standing in a room, given by coordinates.
- **Prerequisites**: [Support vector machine: the widest street](05-support-vector-machine-the-widest-street.md), [Margin losses](../03-loss-and-cost-functions/08-margin-losses.md)
- **Code file**: [06-support-vector-machine-soft-margin.py](../code/07-neighbours-probability-and-margins/06-support-vector-machine-soft-margin.py)

## The idea in plain words

Real teams overlap. When nobody can draw a clean street, a hard margin has no answer. The **soft margin** allows people to stand inside the street, or even on the wrong side, but charges a price for each.

The knob **C** sets that price:

- **Small C:** mistakes are cheap. A wide street, with some people inside it.
- **Large C:** mistakes are expensive. A narrow street that tries hard to get everyone right.

## The example we will use

The teams from the last file, plus one more person:

- **Minus team:** Asha (1, 1), Ben (0, 1), Chitra (1, 0), Dev (0, 0)
- **Plus team:** Esha (3, 3), Farid (4, 3), Gopal (3, 4), Hari (4, 4), and **Raj (0.5, 1)**

Raj is on the plus team, but he stands in the middle of the minus team. No straight rule can put him on the plus side without also taking minus people.

## The equation, piece by piece

```
minimise   0.5 * |w|^2  +  C * sum of slack_i
so that    y_i * f(x_i) >= 1 - slack_i,   slack_i >= 0
```

- **slack** is how far a person falls short of their edge of the street. 0 for anyone on the right side and outside the street.

The smallest slack that works is:

```
slack = max(0, 1 - y * f(x))
```

This is the **hinge loss**. So the soft margin SVM is: a small w for a wide street, plus C times the total hinge loss.

### The dual form

```
maximise   sum of alpha_i  -  0.5 * sum over i and j of alpha_i alpha_j y_i y_j (x_i . x_j)
so that    0 <= alpha_i <= C,   sum of alpha_i y_i = 0
```

The only change from the hard margin is the upper limit C on each alpha. A person cannot pull on the street with more than C of force.

## The derivation

### Hinge loss by cases

1. y times f is 1 or more: the person is on the right side, on or beyond their edge. No slack needed. Hinge 0.
2. Between 0 and 1: right side, but inside the street. Hinge between 0 and 1.
3. Exactly 0: on the middle line. Hinge 1.
4. Below 0: on the wrong side. Hinge above 1, growing with the distance.

For y times f = 2, 1, 0.5, 0 and -0.5, the hinge is **0, 0, 0.5, 1 and 1.5**.

### Where the limit C on alpha comes from

1. Build the Lagrange function with a multiplier alpha for each "y f at least 1 - slack" and a multiplier mu for each "slack at least 0".
2. The derivative with respect to each slack is C - alpha - mu, and it must be 0.
3. Since mu is at least 0, alpha is at most **C**.
4. The rest is the same as for the hard margin, which gives the dual form above.

At the best solution, the dual value and the cost of the first form are equal. Here both are **2.346**, for C = 1.

## Walkthrough with numbers

### The old rule with Raj

The old rule was f = 0.5 x1 + 0.5 x2 - 2. Raj gets f = **-1.25**: deep on the minus side. As a plus person, his hinge is 1 - (1 times -1.25) = **2.25**. Everyone else's hinge is 0.

With C = 1, the cost is 0.5 times |w|^2 = 0.25, plus 2.25: **2.5**.

### Three values of C

For each C, scikit-learn finds the best rule. Each list gives w, b, the street width, the number of support vectors, and how many of the 9 people are on their right side.

- **C = 0.1:** w = (0.333, 0.333), b = -1.333. Width **4.243**. **7** support vectors. **8** right.
- **C = 1:** w = (0.308, 0.538), b = -1.538. Width **3.225**. **4** support vectors. 8 right. Cost **2.346**.
- **C = 100:** w is about (0, 1), b about -2. Width about **2**. 4 support vectors. 8 right.

Raj is wrong in every case: no straight rule can include him. C decides how much width the street gives up to keep everyone else out of it.

- With small C, the street stays wide and diagonal. Asha and Esha stand inside it, and Raj is on the wrong side. Those mistakes are cheap.
- With large C, the street turns almost level, along the line x2 = 2. Asha and Ben now stand exactly on the minus edge, Esha on the plus edge, and nobody else is inside. The only cost left is Raj's hinge of about 2. But this street is narrow.

### The support vectors at C = 1

They are **Asha, Ben, Esha and Raj**, with y times alpha of **-1, -0.269, 0.269 and 1**.

- Asha and Raj have alpha = 1 = C, the limit. They are inside the street or on the wrong side.
- Ben and Esha have alpha below C. They are exactly on the edges.

These y alpha values add up to **0**, as required. And w = sum of y alpha x gives back **(0.308, 0.538)**.

### Choosing C

Choose C by cross-validation, searched on a log scale: 0.01, 0.1, 1, 10, 100. See [Searching for settings](../01-data-preparation/10-searching-for-settings.md).

## The code

```python
def hinge(p, y, w, b):
    return max(0, 1 - y * (w[0] * p[0] + w[1] * p[1] + b))


def objective(w, b, c):
    return 0.5 * (w[0] ** 2 + w[1] ** 2) + c * sum(hinge(p, y, w, b) for p, y in zip(X, Y))
```

With scikit-learn: `SVC(kernel="linear", C=1)`, or `LinearSVC` for large data. `support_` lists the support vectors and `dual_coef_` holds y times alpha.

## What the sighted picture shows

The same street picture as before, with a few dots inside the street and one on the wrong side, each with a short line showing how far it is from its own edge: the slack. With small C, the street is wide and holds many dots. With large C, it is narrow.

## When it goes wrong

- **C too large.** The model chases every odd example: overfitting.
- **C too small.** The street is so wide that it holds almost everyone: underfitting.
- **Unscaled columns.** The best C changes with the units.
- **Reading f as a probability.** It is a distance, not a chance. Use calibration, `SVC(probability=True)`, if chances are needed.

## The most important line

```python
return max(0, 1 - y * (w[0] * p[0] + w[1] * p[1] + b))
```

The price of standing short of your own edge of the street.

## Mental model to keep

### As a picture

The road builder now has a budget. He can lay a narrow road that squeezes around everyone, or a wide road that runs over a few people's gardens, paying each of them compensation. C is the compensation price per metre. Cheap compensation: a wide road. Expensive: a narrow, careful road.

### As a rule, without a picture

Cost = 0.5 |w|^2 + C times total hinge. Hinge = max(0, 1 - y f). Small C: wide and tolerant. Large C: narrow and strict. In the dual, every alpha is between 0 and C.

## If you get confused, explore it by touch

Put a rubber band around two nails as the street edges, and a third nail inside the band to stand for Raj. Feel how the band stretches. A strict builder, large C, moves the edges to free Raj; a relaxed one leaves the band stretched.

## Check yourself

1. A plus person has f = 0.25. What is the hinge loss?
2. A minus person has f = -3. What is the hinge loss?
3. Can alpha be larger than C?

### Answers

1. 0.75.
2. 0. They are well on their own side.
3. No. C is its upper limit.

## Try next

- [Kernels](07-kernels.md)
