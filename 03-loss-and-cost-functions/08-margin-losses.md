# Margin losses

- **Category**: Loss and cost functions
- **Graphs used**: one. x is the margin, and y is the loss.
- **Prerequisites**: [Loss, cost and objective](01-loss-cost-and-objective.md)
- **Code file**: [08-margin-losses.py](../code/03-loss-and-cost-functions/08-margin-losses.py)

## The idea in plain words

Cross-entropy is never fully satisfied. Even a very good answer still costs a little. A margin loss says: **"Right, with enough distance to spare? Then I have nothing to say."** Only wrong answers and narrow right answers cost something.

This is the loss of the support vector machine. Its best known form is called **hinge loss**.

## The example we will use

Here the two classes are written as **1 and -1**, not 1 and 0. The model gives a score. A positive score means class 1, and a negative one means class -1.

- Case 1: truth 1, score 2
- Case 2: truth 1, score 0.4
- Case 3: truth -1, score 0.5
- Case 4: truth -1, score -3

## The equation, piece by piece

```
margin = y * score
loss   = max(0, 1 - margin)
```

**Read aloud:** "The loss is the larger of zero, and one minus y times the score."

- **margin** is positive if the sign of the score is right, and negative if it is wrong. Its size says by how much. One number tells us both things, and that is why the classes are 1 and -1.
- **1** is the distance we demand.
- **max(0, ...)** means: never below 0. There is no reward for being more right than needed.

The **squared hinge** is the same, squared. Small shortfalls cost less, and large ones cost more.

LaTeX: `\max(0, 1 - y s)`

## The graph, step by step

x is the margin.

- (-2, 3), (-1, 2): wrong answers
- (0, 1): exactly undecided
- (0.5, 0.5): right, but too close
- (1, 0): right, with just enough distance
- (2, 0): right, with plenty

From the left it is a straight falling line. At (1, 0) it bends and lies on the x axis from there on. It is like a door hinge, opened at an angle, and this gave it its name.

Compare the logistic loss, which is cross-entropy written with the same margin: 2.127, 1.313, 0.693, 0.474, 0.313 and 0.127 at the same six places. It is similar on the left, but on the right it never reaches 0.

## How it learns

The gradient for the score:

- margin of 1 or more: **0**. Nothing to learn here.
- margin below 1: **-y**. Push the score towards the right side, always with the same strength.

For our four cases: 0, -1, 1, 0. Only cases 2 and 3 take part in the learning.

This has a large consequence. The final model depends only on the examples that are wrong or close to the border. They are the **support vectors**. In a support vector machine, which adds up the losses, all the others could be deleted without changing the model.

## The derivation

Where does this formula come from?

1. We want every example on its right side, with some distance: `y * score >= 1`.
2. In real data this is not always possible. So allow a shortfall, called slack: `y * score >= 1 - slack`, where slack is 0 or more.
3. We want as little slack as possible. From line 2, the slack must be at least `1 - y * score`.
4. It must also be at least 0.
5. The smallest number that satisfies both is the larger of the two: **`max(0, 1 - y * score)`**.

So the hinge loss is simply the amount by which an example breaks the rule.

Why 1? Any positive number would do. The model could double all its weights and double every score. The 1 only fixes the scale.

## Walkthrough with numbers

1. Case 1: margin 1 times 2 = 2. Loss max(0, -1) = **0**.
2. Case 2: margin 0.4. Loss **0.6**. The answer is right, but too close to the border.
3. Case 3: margin -1 times 0.5 = -0.5. Loss **1.5**. Wrong side.
4. Case 4: margin 3. Loss **0**.
5. The cost: 2.1 divided by 4 = **0.525**.

Squared hinge: 0, 0.36, 2.25 and 0. Case 2 became cheaper and case 3 dearer. Its gradients for cases 2 and 3 are -1.2 and 3, so here the push does depend on the shortfall.

### More than two classes

Compare the score of the right class with every other score. Each rival must be at least 1 lower.

The scores are 3, 2.5 and 1.

- If the first class is right: the second is only 0.5 lower, so 1 + 2.5 - 3 = **0.5**. The third is 2 lower, so 0. The loss is **0.5**.
- If the second class is right: the first is even higher, 1 + 3 - 2.5 = 1.5. The third is 1.5 lower, so 0. The loss is **1.5**.

## The code

```python
def hinge(y, score):
    return max(0, 1 - y * score)


def squared_hinge(y, score):
    return hinge(y, score) ** 2


def multiclass_hinge(scores, true_class):
    total = 0
    for k, s in enumerate(scores):
        if k != true_class:
            total += max(0, 1 + s - scores[true_class])
    return total
```

In scikit-learn, `LinearSVC` uses the squared hinge by default, and `SVC` uses the hinge. The metric is `hinge_loss`.

## What the sighted picture shows

A straight line coming down from the top left, meeting the x axis at 1 and lying on it afterwards. Usually the step-shaped "right or wrong" loss is drawn on the same graph: level at 1 for negative margins, and level at 0 for positive ones. The hinge lies above this step everywhere. So making the hinge small also keeps the number of mistakes small.

## When it goes wrong

- **Classes written as 0 and 1.** Then y times the score is 0 for a whole class, and nothing works. Use -1 and 1.
- **You need probabilities.** A hinge score is not a probability. Use logistic loss, or calibrate the scores afterwards.
- **Inputs with very different sizes.** The distance of 1 is measured in score units, so scale the inputs first.

## The most important line

```python
return max(0, 1 - y * score)
```

The 0 is what makes this loss special. It is able to be completely satisfied.

## Mental model to keep

### As a picture

A railway platform with a raised warning strip near the edge. Anyone who stands well behind the strip is ignored by the guard. Whoever stands on the strip gets a warning, although they have not fallen. Whoever is over the edge gets a louder one, the louder the further they are.

### As a rule, without a picture

margin = truth times score. Loss = what is missing to 1, and never below 0. Only examples with a margin below 1 teach the model.

## If you get confused, explore it by touch

Open a book so that one half lies flat on the table and the other half leans upward. The spine is the margin of 1. The flat half is everything that costs nothing.

## Check yourself

1. Truth -1, score -0.2. What is the hinge loss?
2. Truth 1, score 5. What is the gradient?
3. You remove 100 training examples that all have a margin above 1 from a support vector machine. How does the model change?

### Answers

1. The margin is 0.2, so the loss is 0.8. The side is right, but too close.
2. 0.
3. Not at all.

## Try next

- [Losses between distributions](09-losses-between-distributions.md)
