# Multinomial regression

- **Category**: Regression models
- **Graphs used**: one, with three curves. x is the weight of a fruit, and y is a probability.
- **Prerequisites**: [Logistic regression](10-logistic-regression.md), [Categorical cross-entropy](../03-loss-and-cost-functions/06-categorical-cross-entropy.md)
- **Code file**: [11-multinomial-regression.py](../code/06-regression-models/11-multinomial-regression.py)

## The idea in plain words

Logistic regression chooses between two classes. With three or more, we give **each class its own line**. Each line produces a score, and softmax turns the scores into probabilities that add up to 1. The class with the highest one wins.

It is also called **softmax regression**. The last layer of almost every classifying network is exactly this.

There is also an older way: build several yes or no models and combine them. You will meet both.

## The example we will use

Nine fruits, sorted by weight alone, in units of 50 grams:

- Limes: 1, 2, 4
- Oranges: 3, 4, 6
- Mangoes: 5, 7, 8

The groups overlap. A fruit of weight 4 can be a lime or an orange.

## The equation, piece by piece

```
s_k = w_k * x + b_k                      a score for each class k
p_k = e^(s_k) / sum of e^(s_j)           softmax
```

**Read aloud:** "the score of class k is w k times x plus b k. The probability of class k is e to its score, divided by the sum over all classes."

- **w_k** and **b_k** belong to class k. With 3 classes and 1 input there are 3 weights and 3 biases.
- With many inputs, each class has a whole list of weights. All of them together form a matrix W with one row per class: `s = W x + b`.

LaTeX: `p_k = \frac{e^{w_k^\top x + b_k}}{\sum_j e^{w_j^\top x + b_j}}`

## The graph, step by step

x is the weight of the fruit. At each place there are three probabilities.

How to read this table: each row is one fruit weight, and the columns give the probabilities of the three classes. The first row says: a fruit of weight 1 is a lime with 0.95, an orange with 0.05, and practically never a mango.

| weight | lime | orange | mango |
|---|---|---|---|
| 1 | 0.95 | 0.05 | 0.00 |
| 3 | 0.59 | 0.39 | 0.02 |
| 4 | 0.27 | 0.63 | 0.10 |
| 5 | 0.07 | 0.60 | 0.32 |
| 8 | 0.00 | 0.04 | 0.96 |

So there are three curves:

- **Lime** begins high on the left and falls in an S shape.
- **Orange** begins near 0, rises to a hill in the middle, and falls again.
- **Mango** begins at 0 and rises in an S shape on the right.

At every weight the three add up to 1. Lime and orange cross at **3.32**, and orange and mango at **5.5**. These are the borders between the classes.

## How it learns

```
gradient for w_k = average of (p_k - y_k) * x
gradient for b_k = average of (p_k - y_k)
```

y_k is 1 if the example belongs to class k, and 0 if not. Predicted minus true, times the input: the same as before, once for every class.

## The derivation

### From softmax back to the sigmoid

With two classes, softmax must give logistic regression. Check it:

1. `p_1 = e^(s1) / (e^(s1) + e^(s2))`.
2. Divide top and bottom by e^(s1): `1 / (1 + e^(s2 - s1))`.
3. That is the sigmoid of `s1 - s2`.

So only the **difference** between the two scores matters, and one weight was enough.

### Where are the borders?

1. Two classes are equally likely when their scores are equal: `w1*x + b1 = w2*x + b2`.
2. Put the x terms together: `x * (w1 - w2) = b2 - b1`.
3. **`x = (b2 - b1) / (w1 - w2)`**.

It is one point for one input. With two inputs it is a straight line, and with more a flat surface. So the borders are always straight.

### The gradient

From [Categorical cross-entropy](../03-loss-and-cost-functions/06-categorical-cross-entropy.md): the slope of the loss for score k is `p_k - y_k`. The slope of the score for w_k is x. Multiply, and take the average.

## Walkthrough with numbers

### The first step

All weights are 0. Each class has the probability 1/3, and the cost is log(3) = **1.099**.

1. Gradient for the weight of lime: a third of all fruit weights together, 40 / 3 = 13.33, minus the weights of the real limes, 1 + 2 + 4 = 7. That is 6.33. Divided by 9: **0.704**.
2. Orange: 13.33 - 13 = 0.33. Divided by 9: **0.037**.
3. Mango: 13.33 - 20 = -6.67. Divided by 9: **-0.741**.
4. The biases have gradient 0, because each class has three fruits.

So the weight of lime goes down, the weight of mango goes up, and orange hardly moves. Heavy fruits should count for mango and against lime. The three gradients add up to 0.

### The end

- Weights: lime -1.25, orange 0.00, mango 1.24
- Biases: lime 5.04, orange 0.89, mango -5.93
- Cost: **0.59**

For a fruit of weight 4:

1. Lime: -1.25 times 4, plus 5.04 = **0.06** (calculated without rounding)
2. Orange: **0.90**
3. Mango: **-0.96**
4. Softmax: 0.27, 0.63, 0.10. The model says **orange**.

If you add the same number to the scores of all classes, nothing changes. So the weights are only fixed up to a common shift. Some programs set one class to 0 and call it the **reference class**. Then every weight means "compared with the reference". statsmodels does this, and scikit-learn does not.

### The older way: several yes or no models

- **One-vs-rest:** one model for each class: "lime or not lime?", "orange or not?", "mango or not?". The surest one wins. 3 classes need 3 models, and 10 classes need 10.
- **One-vs-one:** one model for each **pair**. Each casts a vote. 3 classes need 3 models, but 10 classes need 10 times 9 divided by 2 = **45**.

Our orange shows a weakness of one-vs-rest. Oranges lie in the middle, with limes on one side and mangoes on the other. No single border can separate "orange" from "not orange". Softmax has no problem with it.

## The code

```python
import math


def softmax(scores):
    top = max(scores)
    powers = [math.exp(s - top) for s in scores]
    return [p / sum(powers) for p in powers]


def predict(x, w, b):
    return softmax([w[k] * x + b[k] for k in range(len(w))])


def cost(w, b):
    return -sum(math.log(predict(x, w, b)[y]) for x, y in zip(WEIGHT, KIND)) / len(KIND)


def gradient(w, b):
    n, K = len(WEIGHT), len(w)
    grad_w, grad_b = [0.0] * K, [0.0] * K
    for x, y in zip(WEIGHT, KIND):
        p = predict(x, w, b)
        for k in range(K):
            error = p[k] - (1 if k == y else 0)
            grad_w[k] += error * x / n
            grad_b[k] += error / n
    return grad_w, grad_b


def fit(rate=0.1, steps=60000):
    w, b = [0.0] * 3, [0.0] * 3
    for _ in range(steps):
        gw, gb = gradient(w, b)
        w = [a - rate * g for a, g in zip(w, gw)]
        b = [a - rate * g for a, g in zip(b, gb)]
    return w, b
```

With scikit-learn: `LogisticRegression()` uses softmax when there are more than two classes. As always, it has a penalty by default.

## What the sighted picture shows

With one input: three curves, one falling, one like a hill, and one rising. With two inputs: a map divided into three coloured regions by straight borders that meet in one point, like a letter Y.

## When it goes wrong

- **The classes have an order**, such as low, medium, high. Softmax does not know it. Use [Ordinal regression](12-ordinal-regression.md).
- **An example can belong to several classes.** Use a separate yes or no model for each.
- **A completely new kind of fruit.** Softmax must share out 1 among the known classes. A coconut becomes a mango with great confidence.
- **Reading the weights one by one.** Only differences between classes have a meaning.

## The most important line

```python
return softmax([w[k] * x + b[k] for k in range(len(w))])
```

One line for each class, and then they share.

## Mental model to keep

### As a picture

Three shopkeepers want to buy your fruit. Each has a fixed offer, and changes it by so much for every 50 grams. The lime dealer offers much at first and takes away for weight. The mango dealer begins low and adds for weight. The orange dealer does not care about weight. For each fruit, you go to the highest offer, and where two offers are equal, there is a border.

### As a rule, without a picture

One score for each class, softmax, highest wins. Gradient: predicted minus true, times the input, for each class. Only differences between scores count.

## If you get confused, explore it by touch

Take three cups and 10 beans. For a light fruit, put 9 in the first cup and 1 in the second. For a middle one, 3, 6 and 1. For a heavy one, 0, 0 and 10. The number of beans is always the same. They only move between the cups.

## Check yourself

1. How many one-vs-one models do 5 classes need?
2. With 4 classes and all weights 0, what is the cost?
3. The scores are 2, 5 and 3. Which class wins, and do you need softmax to know it?

### Answers

1. 5 times 4 divided by 2 = 10.
2. log(4) = 1.386.
3. The second. You do not need softmax for the winner, only for the probabilities.

## Try next

- [Ordinal regression](12-ordinal-regression.md)
