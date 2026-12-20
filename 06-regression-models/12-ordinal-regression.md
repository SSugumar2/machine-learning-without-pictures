# Ordinal regression

- **Category**: Regression models
- **Graphs used**: none. The model is described as a ruler with two marks.
- **Prerequisites**: [Logistic regression](10-logistic-regression.md), [Multinomial regression](11-multinomial-regression.md)
- **Code file**: [12-ordinal-regression.py](../code/06-regression-models/12-ordinal-regression.py)

## The idea in plain words

Some classes have an **order**: weak, fair, good. Or 1 to 5 stars. We know that good is above fair, but not by how much.

Softmax ignores the order. Linear regression would pretend that the steps are equal. Ordinal regression does it properly: there is **one score on one ruler**, and **cut points** divide the ruler into the classes.

## The example we will use

Ten students, the hours they practised, and the grade they got. 0 is weak, 1 is fair and 2 is good.

- Weak: 1, 2 and 3 hours
- Fair: 3, 4, 5 and 6 hours
- Good: 5, 7 and 8 hours

To understand the calculation we first use a simple model: w = 1, with the cuts at 2 and 4.

## The equation, piece by piece

```
P(grade is at most k) = sigmoid(cut_k - w * x)
P(grade is exactly k) = P(at most k) - P(at most k - 1)
```

**Read aloud:** "the probability that the grade is at most k equals the sigmoid of cut k minus w times x."

- **w * x** is the position of the student on the ruler. There is only **one** weight for each input, whatever the number of classes.
- **cut_k** is the mark between class k and the next one. Three classes need 2 cuts. The cuts must be in rising order.
- The minus sign makes a positive w mean "more x, higher grade".

The name of this model is **proportional odds**, or ordered logit.

LaTeX: `P(y \le k) = \sigma(\theta_k - w x)`

## The derivation

### A hidden score

1. Imagine that each student has a hidden ability: `w * x + luck`.
2. The grade is decided by the cuts. Below the first cut: weak. Between the cuts: fair. Above the second: good.
3. The luck follows the logistic distribution. The chance that it is below some value t is exactly `sigmoid(t)`.
4. The grade is at most k when `w*x + luck < cut_k`, that is, when `luck < cut_k - w*x`.
5. So the chance is **`sigmoid(cut_k - w*x)`**.

### Why "proportional odds"?

1. The odds of "at most k" are `e^(cut_k - w*x)`.
2. Let x grow by 1. The odds are multiplied by `e^(-w)`.
3. The cut does not appear in this factor. So **one more hour has the same effect on the odds at every cut**.

Check with w = 1, going from 4 hours to 3: the odds of "at most weak" are multiplied by 2.718, and the odds of "at most fair" also by 2.718.

This is the main assumption of the model. One more hour helps equally in getting out of weak and in getting into good.

## Walkthrough with numbers

### The simple model: w = 1, cuts 2 and 4

**A student with 3 hours:**

1. At most weak: sigmoid(2 - 3) = sigmoid(-1) = **0.269**.
2. At most fair: sigmoid(4 - 3) = sigmoid(1) = **0.731**.
3. At most good: always **1**.
4. Exactly weak: 0.269. Exactly fair: 0.731 - 0.269 = **0.462**. Exactly good: 1 - 0.731 = **0.269**.

This student stands at 3, exactly halfway between the cuts 2 and 4. So fair is the most likely, and the two neighbours are equally likely.

**1 hour:** 0.731, 0.222, 0.047. Mostly weak.

**5 hours:** 0.047, 0.222, 0.731. Mostly good.

Notice how the probability moves. It does not jump from weak to good. It travels through fair.

### The fitted model

For our ten students the best values are **w = 1.92, with the cuts at 5.74 and 11.0**. The cost is 0.469.

- 1 hour: weak 0.98, fair 0.02, good 0.00
- 3 hours: 0.49, 0.50, 0.01
- 5 hours: 0.02, 0.78, 0.20
- 8 hours: 0.00, 0.01, 0.99

Divide the cuts by w, and they become hours: **2.98 and 5.72**. So about 3 hours are needed to have an even chance to leave weak, and about 5.7 hours for an even chance to be good.

One more hour multiplies the odds of a better grade by e^1.92 = **6.84**.

### Why not softmax?

Count the learned numbers for 5 classes and 3 inputs.

- Ordinal: 3 weights and 4 cuts = **7**
- Softmax with a reference class: 4 times 3 weights and 4 biases = **16**

With fewer numbers, ordinal regression needs fewer examples. And its answers respect the order.

## The code

```python
import math


def sigmoid(z):
    return 1 / (1 + math.exp(-z))


def chances(x, w, cuts):
    """Chance of each ordered class."""
    up_to = [sigmoid(cut - w * x) for cut in cuts] + [1.0]
    before = 0.0
    result = []
    for value in up_to:
        result.append(value - before)
        before = value
    return result


def cost(w, cuts):
    return -sum(math.log(chances(x, w, cuts)[y]) for x, y in zip(HOURS, GRADE)) / len(HOURS)
```

In Python: `OrderedModel` in statsmodels, and `LogisticAT` in the package `mord`. The best values above were found with SciPy's `minimize`, with the second cut written as "first cut plus a positive amount", so that the order cannot break.

## What the sighted picture shows

A bell-shaped curve standing over a ruler, and two upright lines at the cuts. The area to the left of the first line is the share of weak, the area between the lines is fair, and the area on the right is good. When the student practises more, the whole bell slides to the right under the fixed lines, and area moves from weak through fair to good.

## When it goes wrong

- **The effect is not the same at every cut.** Perhaps practice helps much from weak to fair, and then talent decides. Test it, for example by fitting a separate yes or no model at each cut and comparing the weights. If they differ a lot, use a more general model or softmax.
- **The classes have no order.** Red, green and blue do not lie on a ruler.
- **Sign conventions.** Some programs use `cut + w*x`, and then a positive w means a lower class. Test it with one clear example.
- **An empty class.** If nobody has 3 stars, the two cuts around it cannot be determined.

## The most important line

```python
up_to = [sigmoid(cut - w * x) for cut in cuts] + [1.0]
```

One position, several marks. The classes are the gaps between them.

## Mental model to keep

### As a picture

A train on a straight track, and two station signs. w times x is where the driver intends to stop, but he always stops a little too early or too late. Before the first sign is the town of Weak, between the signs is Fair, and after the second is Good. With more practice the intended place moves forward. The signs never move.

### As a rule, without a picture

One score, with ordered cuts. P(at most k) = sigmoid(cut k minus score). Subtract neighbours to get the single classes. One factor for the odds at all cuts.

## If you get confused, explore it by touch

Lay a ruler on a table and put two matches across it at 2 and 4. Hold a bunch of ten beans above the number 3 and let them drop. Most land between the matches and some on each side. Move your hand to 5 and drop them again.

## Check yourself

1. P(at most fair) is 0.7, and P(at most weak) is 0.2. What is P(exactly fair)?
2. How many cuts do 5 classes need?
3. A person rates 1 to 5 stars. Why not simply use linear regression?

### Answers

1. 0.5.
2. 4.
3. It assumes that all steps between stars are equally large, and it can predict 6.3 stars.

## Try next

- [Generalised linear models](13-generalised-linear-models.md)
