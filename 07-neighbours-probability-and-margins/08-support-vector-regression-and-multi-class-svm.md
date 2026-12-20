# Support vector regression and multi-class SVM

- **Category**: Neighbours, probability and margins
- **Graphs used**: one, as points. x is the input and y the target.
- **Prerequisites**: [Support vector machine: soft margin](06-support-vector-machine-soft-margin.md), [Absolute losses](../03-loss-and-cost-functions/03-absolute-losses.md)
- **Code file**: [08-support-vector-regression-and-multi-class-svm.py](../code/07-neighbours-probability-and-margins/08-support-vector-regression-and-multi-class-svm.py)

## The idea in plain words

Two extensions of the SVM.

**Support vector regression, SVR,** turns the street idea around. Instead of a street that should be empty, it lays a tube that should hold the points. Points inside the tube cost nothing. Only points outside pay, by how far they are outside.

**Multi-class SVM.** An SVM separates two teams. For more teams, combine several SVMs:

- **One-vs-rest:** one SVM per team, "this team against everyone else".
- **One-vs-one:** one SVM for every pair of teams, then a vote.

## The example we will use

Five points: x is 1, 2, 3, 4 and 5, and y is 2, 4, 5, 4 and 6.

For many classes, six people on a line: team A at 0 and 1, team B at 4 and 5, team C at 8 and 9.

## The equation, piece by piece

### The epsilon-insensitive loss

```
loss = max(0, |error| - epsilon)
```

**Read aloud:** "the loss is zero if the error is within epsilon; otherwise it is the amount by which the error exceeds epsilon."

- **epsilon** is the half-width of the tube.

### SVR

```
minimise  0.5 * |w|^2  +  C * sum of max(0, |y - f(x)| - epsilon)
```

Like the classifier: a flat rule, which means a small w, and a price C for each point outside the tube.

## The derivation

How many classifiers does each multi-class method need?

1. **One-vs-rest:** one per class: **K**.
2. **One-vs-one:** one per pair. Each of the K classes can pair with K - 1 others, and each pair is counted twice that way: **K (K - 1) / 2**.

For 10 classes: 10 against **45**. For 100 classes: 100 against **4950**. But each one-vs-one SVM only trains on two classes, so it is smaller and faster. SVMs slow down quickly with more rows, so one-vs-one is often not slower overall. scikit-learn's `SVC` uses one-vs-one inside.

## Walkthrough with numbers

### The epsilon-insensitive loss

With epsilon 0.5: an error of 0.2 costs **0**, 0.5 costs **0**, and 1.5 costs **1**.

### SVR for three tube widths

With C = 100, a linear SVR gives, for each epsilon, the slope, the intercept and the number of support vectors:

- epsilon 0.1: slope **0.667**, intercept **2.567**, 5 support vectors
- epsilon 0.5: slope **0.667**, intercept **2.167**, 5 support vectors
- epsilon 1.0: slope **0.5**, intercept **2.5**, **2** support vectors

The least squares line through the same points is y = **1.8 + 0.8x**, for comparison.

### Looking at epsilon 0.5

Predictions: **2.833, 3.5, 4.167, 4.833 and 5.5**. Errors, real minus predicted: **-0.833, 0.5, 0.833, -0.833 and 0.5**.

- The points at x = 2 and x = 5 sit exactly on the edge of the tube, 0.5 away.
- The other three stick out by 0.333.
- All five are support vectors, because they are on or outside the tube.

With epsilon 1, the tube is wide enough that three points lie inside it, and only **2** points decide the line.

### One-vs-one on the line

Each pair of teams gets the boundary halfway between them, as in the widest street:

- A against B: **2.5**
- B against C: **6.5**
- A against C: **4.5**

A new person at **3**:

- A or B: 3 is above 2.5, so **B**.
- B or C: 3 is below 6.5, so **B**.
- A or C: 3 is below 4.5, so **A**.

Votes: A **1**, B **2**, C **0**. Team **B**.

A new person at **6**: A or B says B, B or C says B, A or C says C. Votes: A 0, B **2**, C 1. Team **B**. scikit-learn agrees for both people.

### One-vs-rest

There are 3 rules: "A or not", "B or not", "C or not". The new person goes to the team whose rule gives the largest f. Note that "B or not" is hard with a straight rule on one line, because "not B" is on both sides of B. One-vs-rest can then struggle where one-vs-one does not.

## The code

```python
def eps_loss(e, eps):
    return max(0, abs(e) - eps)


def ovo_votes(x):
    votes = {"A": 0, "B": 0, "C": 0}
    votes["A" if x < 2.5 else "B"] += 1
    votes["B" if x < 6.5 else "C"] += 1
    votes["A" if x < 4.5 else "C"] += 1
    return votes
```

With scikit-learn: `SVR(kernel="linear", C=100, epsilon=0.5)`, `SVC` for one-vs-one, and `LinearSVC` or `OneVsRestClassifier(SVC())` for one-vs-rest.

## What the sighted picture shows

For SVR: a scatter of points with a straight line through them, and two dashed lines parallel to it, epsilon above and epsilon below, forming a tube. Points inside the tube are plain; points outside or on its edge are circled. For many classes: the plane divided into coloured regions, one per class.

## When it goes wrong

- **epsilon too large.** The tube swallows everything, and the line hardly listens to the data.
- **epsilon in the wrong units.** It is in the units of y. Scale y, or choose epsilon from its spread.
- **Ties in one-vs-one voting.** With three classes, each can get one vote. Libraries then use the decision values to break the tie.
- **Many classes with kernels.** The number of pairs grows fast.

## The most important line

```python
return max(0, abs(e) - eps)
```

Inside the tube, nothing to pay.

## Mental model to keep

### As a picture

SVR: a straight glass tube laid over a line of marbles. Marbles inside the tube are content. A marble poking out pulls on the tube, and the tube shifts to hold as many as it can, while staying as level as possible. One-vs-one: a round-robin tournament between teams, where the team with the most wins takes the new person.

### As a rule, without a picture

SVR: epsilon tube, loss max(0, |error| - epsilon), support vectors are on or outside the tube. Multi-class: one-vs-rest needs K rules; one-vs-one needs K (K - 1) / 2 rules and a vote.

## If you get confused, explore it by touch

Place five coins along a ruler at the heights of the example. Lay two pencils parallel across them, one finger-width apart. Count how many coins fall between the pencils. Move the pencils apart and count again.

## Check yourself

1. With epsilon 0.5, what do errors of 0.3 and -2 cost?
2. How many one-vs-one classifiers are needed for 6 classes?
3. Why does a wider tube need fewer support vectors?

### Answers

1. 0 and 1.5.
2. 15.
3. More points fall inside it, and those have no say.

## Try next

- [How a split is chosen](../08-trees-and-ensembles/01-how-a-split-is-chosen.md)
