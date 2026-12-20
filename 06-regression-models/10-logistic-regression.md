# Logistic regression

- **Category**: Regression models
- **Graphs used**: one. x is the hours of study, and y is the probability of passing.
- **Prerequisites**: [Simple linear regression](01-simple-linear-regression.md), [Binary cross-entropy](../03-loss-and-cost-functions/05-binary-cross-entropy.md), [The chain rule](../00-foundations/08-the-chain-rule.md)
- **Code file**: [10-logistic-regression.py](../code/06-regression-models/10-logistic-regression.py)

## The idea in plain words

Will this student pass: yes or no? A straight line is a poor answer, because it soon gives 1.4 or -0.3, and these are not probabilities.

Logistic regression keeps the line but sends its result through the **sigmoid**, which turns any number into a probability between 0 and 1. Although its name says regression, it is used for **classification**. It is also exactly one neuron, so if you understand this file, you understand the smallest neural network.

## The example we will use

Six students, the hours they studied, and whether they passed:

- 1 hour: failed, 0
- 2 hours: failed, 0
- 3 hours: passed, 1
- 4 hours: failed, 0
- 5 hours: passed, 1
- 6 hours: passed, 1

Notice the students with 3 and 4 hours. The order is not perfect, as in real life.

## The equation, piece by piece

```
z = w * x + b
p = 1 / (1 + e^(-z))
```

**Read aloud:** "z equals w times x plus b. p equals one over one plus e to the minus z."

- **z** is the **score**, also called the logit. It can be any number.
- **w** says how much the score grows with each hour. Our result will be **1.214**.
- **b** is the score at 0 hours: **-4.249**.
- **p** is the probability of passing.

### From a probability to a decision

Usually: p of 0.5 or more means "yes". Since p is 0.5 exactly when z is 0, the border is at `x = -b / w`. Here it is **3.5 hours**.

LaTeX: `p = \frac{1}{1 + e^{-(wx + b)}}`

## The graph, step by step

x is the hours and y is the probability.

- (1, 0.05)
- (2, 0.14)
- (3, 0.35)
- (3.5, 0.50), the border
- (4, 0.65)
- (5, 0.86)
- (6, 0.95)

It is the S shape from the foundation file: nearly level on the left, just above 0, steepest at the border, and nearly level on the right, just below 1. The changes from hour to hour are 0.09, 0.21, 0.30, 0.21 and 0.09. One more hour helps most when you are near the border.

## Turn one knob at a time

Keep the border at 3.5 and change w.

- **w = 1:** p at 1, 3, 4 and 6 hours is 0.08, 0.38, 0.62, 0.92. A gentle S.
- **w = 3:** 0.00, 0.18, 0.82, 1.00. A steep S, almost a step.

So **the size of w is the confidence**. A negative w turns the S round: more of x means less probability.

Changing b alone moves the whole S to the left or to the right, and its shape stays.

### What does w mean?

In linear regression, w was "so much more for each unit". Here one more hour does not always add the same probability. But it always has the same effect on the **odds**.

**Odds** compare yes with no. A probability of 0.8 means 4 yes for each 1 no, so the odds are 4. A probability of 0.5 means odds of 1, and 0.2 means odds of 0.25.

One more hour **multiplies the odds by e^w** = e^1.214 = **3.37**. Check it: the odds are 0.05, 0.16, 0.54, 1.83, 6.18 and 20.8. Each is 3.37 times the one before. This number is called the **odds ratio**, and it is how results are reported in many studies.

## How wrong is it?

With the binary cross-entropy. Before learning, with w = 0 and b = 0, every p is 0.5, and the cost is **0.693**. With the best weights it is **0.413**. It cannot be 0 here, because 3 and 4 hours are in the wrong order.

## How it learns

```
gradient for w = average of (p_i - y_i) * x_i
gradient for b = average of (p_i - y_i)
```

Compare with linear regression: error times input, and error. **The same formulas.** Only the prediction is made in another way. The factor 2 is missing, because it came from the square.

## The derivation

### Where does the sigmoid come from?

We want a line that can be anything between minus and plus infinity, and a probability that stays between 0 and 1. Build a bridge in two steps.

1. The odds `p / (1 - p)` go from 0 to infinity. That removes the upper wall.
2. The log of the odds goes from minus infinity to infinity. That removes the lower wall. It is called the **log-odds** or logit.
3. Let the line predict the log-odds: `log(p / (1 - p)) = z`.
4. Undo the log: `p / (1 - p) = e^z`.
5. Multiply by (1 - p): `p = e^z - p*e^z`.
6. Bring the p terms together: `p * (1 + e^z) = e^z`.
7. Divide: `p = e^z / (1 + e^z)`.
8. Divide top and bottom by e^z: **`p = 1 / (1 + e^(-z))`**.

Line 4 also explains the odds ratio. One more x adds w to z, and so it multiplies e^z by e^w.

### The gradient

1. For one example, the slope of the loss for the score z is `p - y`. This was derived in [Binary cross-entropy](../03-loss-and-cost-functions/05-binary-cross-entropy.md).
2. The slope of z for w is x, and for b it is 1.
3. Chain rule: **`(p - y) * x`** and **`p - y`**.
4. Take the average over all examples.

There is no exact formula for the best weights, as there was in linear regression. The sigmoid prevents it. But the cost is convex, one single valley, so gradient descent finds the best place.

## Walkthrough with numbers

### The first step

Start with w = 0, b = 0, and a rate of 0.1.

1. All scores are 0, and all p are 0.5.
2. The errors p - y: 0.5, 0.5, -0.5, 0.5, -0.5, -0.5.
3. Error times hours: 0.5, 1, -1.5, 2, -2.5, -3. The sum is -3.5. Divided by 6: **-0.583**.
4. The sum of the errors is 0. The gradient for b is **0**.
5. New w: 0 + 0.0583 = **0.0583**. b stays 0.
6. The cost falls from 0.693 to **0.666**.

### The end

After many steps: **w = 1.214, b = -4.249**.

How to read this table: each row is one student. The first row says: 1 hour gives the score -3.04, which is a probability of 0.05, so the model says "fails", and the student did fail.

| hours | score z | p | model says | truth |
|---|---|---|---|---|
| 1 | -3.04 | 0.05 | fails | 0 |
| 2 | -1.82 | 0.14 | fails | 0 |
| 3 | -0.61 | 0.35 | fails | 1 |
| 4 | 0.61 | 0.65 | passes | 0 |
| 5 | 1.82 | 0.86 | passes | 1 |
| 6 | 3.04 | 0.95 | passes | 1 |

Four of six are right. The other two were the surprising students, and for them the model was not very sure either: 0.35 and 0.65.

A new student with 4.5 hours has a probability of **0.77**.

## The code

```python
import math


def sigmoid(z):
    return 1 / (1 + math.exp(-z))


def cost(w, b):
    total = 0
    for x, y in zip(HOURS, PASSED):
        p = sigmoid(w * x + b)
        total -= y * math.log(p) + (1 - y) * math.log(1 - p)
    return total / len(HOURS)


def gradient(w, b):
    errors = [sigmoid(w * x + b) - y for x, y in zip(HOURS, PASSED)]
    n = len(HOURS)
    return sum(e * x for e, x in zip(errors, HOURS)) / n, sum(errors) / n


def fit(rate=0.1, steps=20000):
    w, b = 0.0, 0.0
    for _ in range(steps):
        grad_w, grad_b = gradient(w, b)
        w = w - rate * grad_w
        b = b - rate * grad_b
    return w, b
```

With scikit-learn: `LogisticRegression()`. **Careful:** it has an L2 penalty by default. On our data its w is then 0.77 and not 1.21. To switch the penalty off, use a very large `C`, because C is one divided by the strength.

## What the sighted picture shows

Dots in two rows: those who failed at height 0, and those who passed at height 1. An S curve runs between them, from the lower left to the upper right. An upright line at 3.5 marks the border.

With two inputs, the picture is a map with two kinds of dots and a **straight line** between them, the decision boundary. The probability changes when you cross the line and stays the same when you walk along it.

## When it goes wrong

- **The classes are separated perfectly.** Suppose everyone up to 3 hours fails and everyone above passes. Then a larger w always makes the cost smaller, and w grows without end. Use a penalty.
- **The border is not straight.** Logistic regression can only draw straight borders. Add powers and products of the inputs, or use another model.
- **0.5 is not always the right limit.** If a missed case is very expensive, decide "yes" from 0.2 on. Choose the limit after the training.
- **w read as a probability.** 1.214 is not "121 percent more". It is an amount on the log-odds scale. Use e^w, the odds ratio.

## The most important line

```python
return 1 / (1 + math.exp(-z))
```

The line gives a score, and the sigmoid makes it a probability.

## Mental model to keep

### As a picture

A dimmer switch for a lamp with a long slider. At the far left the lamp is off, and pushing a little changes nothing. In the middle every small push changes the light strongly. At the far right it is fully on, and pushing more does not help. w is how short the middle part is, and b is where it lies.

### As a rule, without a picture

Score = w times x plus b. Probability = sigmoid of the score. Yes if the score is above 0. One more x multiplies the odds by e^w. The gradient is predicted minus true, times the input.

## If you get confused, explore it by touch

Turn a water tap that is worn out. The first quarter turn gives nothing, then the water comes quickly, and the last turn adds nothing more. That is the S shape in your hand.

## Check yourself

1. A probability is 0.75. What are the odds?
2. The score is 0. What is the probability?
3. w is 0.7. What does one more unit of x do to the odds?

### Answers

1. 0.75 divided by 0.25 = 3.
2. 0.5.
3. It multiplies them by e^0.7, about 2.01. It doubles them.

## Try next

- [Multinomial regression](11-multinomial-regression.md)
