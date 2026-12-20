# Count losses

- **Category**: Loss and cost functions
- **Graphs used**: one. x is the predicted mean, and y is the loss.
- **Prerequisites**: [Probability distributions](../00-foundations/17-probability-distributions.md), [Maximum likelihood](../00-foundations/18-maximum-likelihood.md)
- **Code file**: [11-count-losses.py](../code/03-loss-and-cost-functions/11-count-losses.py)

## The idea in plain words

How many calls will come tomorrow? How many accidents happen at a crossing in a year? The answers are counts: 0, 1, 2 and so on. They are never negative, and large counts naturally vary more than small ones.

Squared loss knows nothing of this. Count losses do. They come straight from the two distributions made for counts:

- **Poisson loss**, when the variance is about as large as the mean.
- **Negative binomial loss**, when the counts vary more than that.

## The example we will use

A help desk notes its complaints on five days: **1, 0, 2, 9, 3**.

The mean is 3. The variance is 10. For a Poisson distribution the two should be about equal, so this is already a warning.

## The equation, piece by piece

### Poisson loss

```
loss = m - y * log(m)
```

**Read aloud:** "m minus y times the log of m."

- **m** is the mean count that the model predicts. It must be above 0.
- **y** is the count that really happened.

To keep m positive, the model predicts a score z and uses `m = e^z`.

### Negative binomial

It has one more number, the extra spread, often called alpha:

```
variance = m + alpha * m^2
```

With alpha = 0 it is Poisson. The larger alpha is, the more the counts may jump around. Its loss is minus the log of the negative binomial probability. The formula is long, and the code below shows it.

## The graph, step by step

Let the real count be 3. x is the predicted mean.

- (1, 1)
- (2, -0.079)
- (3, -0.296), the lowest
- (4, -0.159)
- (5, 0.172)

It is a valley with its bottom exactly at m = 3, the real count. Its sides are different: it rises faster on the left than on the right. Predicting too little is punished more.

The loss can be negative. Only differences matter, because a constant part was left out.

## How it learns

The slope for m is `1 - y/m`. For y = 3:

- m = 1: -2
- m = 2: -0.5
- m = 3: 0
- m = 4: 0.25
- m = 5: 0.4

For the score z it becomes very simple: **m - y**. Once again it is predicted minus true, the same as in linear and logistic regression.

## The derivation

1. The Poisson probability: `e^(-m) * m^y / y!`.
2. Take minus the log. The product becomes a sum: `m - y*log(m) + log(y!)`.
3. The last part does not contain m, so it does not change which m is best. Leave it out: **`m - y*log(m)`**.
4. The slope for m: `1 - y/m`. It is 0 when **m = y**.
5. Now use `m = e^z`. The loss is `e^z - y*z`.
6. The slope for z: `e^z - y`, which is **`m - y`**.

## Walkthrough with numbers

### The same error is not the same

- Day A: predicted 2, real 4. Wrong by 2.
- Day B: predicted 102, real 104. Wrong by 2.

Squared loss gives both 4. But on day A we missed half of the calls, and on day B hardly anything.

To compare fairly we use the **deviance**. It is 2 times the loss above, measured from the loss of a perfect prediction.

- Day A: **1.545**
- Day B: **0.039**

The count loss knows that a difference of 2 is large among small counts and nothing among large ones.

### The day with 9 complaints

The model predicts a mean of 3 for every day. How surprising is a day with 9?

**Poisson:**

- probability of exactly 9: 0.0027
- probability of 9 or more: 0.0038, about 1 day in 260
- cost of this day: **5.91**

**Negative binomial** with alpha = 0.5, so the variance is 3 + 0.5 times 9 = 7.5:

- probability of exactly 9: 0.0161
- probability of 9 or more: 0.0464, about 1 day in 22
- cost of this day: **4.13**

Poisson is shocked by this day, and would pull the model strongly towards it. The negative binomial says "this happens". Over the five days, the average cost is 2.76 with Poisson and **2.27** with the negative binomial. It explains this data better.

## The code

```python
import math


def poisson_loss(y, m):
    return m - y * math.log(m)


def poisson_deviance(y, m):
    part = y * math.log(y / m) if y > 0 else 0
    return 2 * (part - (y - m))


def poisson_chance(y, m):
    return math.exp(-m) * m ** y / math.factorial(y)


def negative_binomial_chance(y, m, extra):
    k = 1 / extra
    ways = math.exp(math.lgamma(y + k) - math.lgamma(k) - math.lgamma(y + 1))
    return ways * (k / (k + m)) ** k * (m / (k + m)) ** y
```

In scikit-learn there is `PoissonRegressor`, and the metric `mean_poisson_deviance`. In statsmodels there are `Poisson` and `NegativeBinomial`. PyTorch has `PoissonNLLLoss`, which expects the score z by default and not the mean.

## What the sighted picture shows

A valley that leans: steep on the left, where it rises without end as m comes near 0, and gentle on the right. For the two distributions there are two bar graphs. Poisson is a narrow hill around 3. The negative binomial is lower and wider, with a long tail to the right.

## When it goes wrong

- **The predicted mean is 0 or negative.** There is no log of it. Let the model predict z and use e^z.
- **The variance is much larger than the mean.** Poisson then believes that it is surer than it should be. Use the negative binomial. Always compare mean and variance first.
- **Far too many zeros**, for example the number of fish caught by people who mostly did not fish. Use a zero-inflated model.
- **Different lengths of time.** 10 calls in an hour and 10 calls in a week are not the same. Predict a rate, and give the length of time to the model.

## The most important line

```python
return m - y * math.log(m)
```

The first part says "do not predict too much", and the second says "do not predict too little". They balance at m = y.

## Mental model to keep

### As a picture

A cook prepares plates for an unknown number of guests. Every plate costs money: that is the first part, m. Every guest without a plate is angry, and the fewer plates there are, the angrier each guest is: that is the second part. For a small dinner, 2 missing plates are a disaster. At a wedding with 100 guests, nobody notices.

### As a rule, without a picture

Counts with variance near the mean: Poisson. Variance much larger: negative binomial. Predict the log of the mean. The gradient for it is predicted minus true.

## If you get confused, explore it by touch

Take a handful of beans again and again, and count them. With small handfuls, the counts differ by 1 or 2. With large handfuls they differ by 5 or 10. Spread grows with size, and this is what count losses know.

## Check yourself

1. The mean of your counts is 4 and the variance is 4.3. Which loss do you choose?
2. With m = 4 and alpha = 0.25, what is the variance of the negative binomial?
3. The model predicts a mean of 5, and the real count is 8. What is the gradient for z, and which way does z move?

### Answers

1. Poisson. The two are nearly equal.
2. 4 + 0.25 times 16 = 8.
3. 5 - 8 = -3. It is negative, so z goes up.

## Try next

- [Gradient descent with one knob, then two](../05-gradient-descent-and-optimisers/01-gradient-descent-with-one-knob-then-two.md)
