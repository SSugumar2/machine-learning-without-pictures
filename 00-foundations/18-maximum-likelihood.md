# Maximum likelihood and maximum a posteriori

- **Category**: Foundations
- **Prerequisites**: [Probability distributions](17-probability-distributions.md), [Derivatives by the nudge test](07-derivatives-by-the-nudge-test.md), [Powers, the number e, and logarithms](06-powers-e-and-logarithms.md)
- **Code file**: [18-maximum-likelihood.py](../code/00-foundations/18-maximum-likelihood.py)

## The idea in plain words

You have data, and you have a kind of model with some unknown number in it. Which value of that number should you choose?

Maximum likelihood gives a simple answer: **choose the value that makes the data you really saw as probable as possible.**

This one idea is the source of most loss functions. Squared error and cross-entropy are not inventions. They both come from here.

## The example we will use

You find an old coin and toss it 10 times. You get **7 heads** and 3 tails. The coin may be unfair. What is p, its probability of heads?

## Likelihood

Suppose p were 0.5. How probable is this exact row of results? 0.5 to the power 10 = 0.000977. That is small, but every exact row of 10 tosses is unlikely. What matters is the comparison with other values of p.

```
L(p) = p^7 * (1 - p)^3
```

**Read aloud:** "the likelihood of p is p to the power 7, times 1 minus p to the power 3." One p for every head, and one 1 - p for every tail.

- p = 0.5: 0.000977
- p = 0.6: 0.001792
- p = 0.7: **0.002224**
- p = 0.8: 0.001678
- p = 0.9: 0.000478

The values rise and then fall: a hill, with its top at **0.7**. So the coin that explains these tosses best has p = 0.7.

### Probability or likelihood?

It is the same formula, asked in two directions.

- **Probability:** the coin is known. How likely are these results?
- **Likelihood:** the results are known. How well does each possible coin explain them?

The likelihoods of different coins do not have to add up to 1.

## Use the log

Products of many small numbers are difficult. So take the log. A log keeps the order: the largest likelihood also has the largest log.

```
log L(p) = 7 * log(p) + 3 * log(1 - p)
```

- p = 0.5: -6.93
- p = 0.6: -6.32
- p = 0.7: **-6.11**, the largest
- p = 0.8: -6.39
- p = 0.9: -7.65

In machine learning we like to go **down**, so we put a minus sign in front: the **negative log-likelihood**, NLL. Making the NLL as small as possible is the same as making the likelihood as large as possible.

## The derivation

### The best p for the coin

1. Start: `log L = 7*log(p) + 3*log(1 - p)`.
2. The derivative of log(p) is 1/p. The derivative of log(1 - p) is -1/(1 - p), by the chain rule.
3. So the slope is `7/p - 3/(1 - p)`.
4. At the top of the hill the slope is 0: `7/p = 3/(1 - p)`.
5. Multiply both sides by p and by (1 - p): `7*(1 - p) = 3*p`.
6. Open the bracket: `7 - 7p = 3p`.
7. Add 7p to both sides: `7 = 10p`.
8. **`p = 7/10`**.

With letters: p = heads divided by tosses. This is what anyone would have guessed. The method gives the natural answer here, and it still works where nobody can guess.

Check the slopes: at p = 0.6 it is 4.17, so go up. At 0.8 it is -6.25, so go back. At 0.7 it is 0.

### Where squared error comes from

Now suppose the model predicts m, and the real values scatter around it in a **normal** distribution.

1. The density for one value: `constant * e^( -(x - m)^2 / (2*sigma^2) )`.
2. The log of it: `constant - (x - m)^2 / (2*sigma^2)`. The log removed the e.
3. For all the data, add: `constant - (1 / (2*sigma^2)) * sum of (x_i - m)^2`.
4. To make this as large as possible, make `sum of (x_i - m)^2` as small as possible.

**That is the squared error.** So whoever uses squared error believes, knowingly or not, that the errors are normal.

With data 4, 6, 8, the sum of squares is 11 for m = 5, **8** for m = 6, and 11 for m = 7. With sigma = 1, the log-likelihoods are -8.26, **-6.76** and -8.26. The same winner: the mean, 6.

### Where cross-entropy comes from

Now each example is a yes or no, and the model gives its own probability for each one. Three examples, where the model gave the **right** answer probabilities of 0.9, 0.8 and 0.7.

1. Likelihood: 0.9 times 0.8 times 0.7.
2. The logs: -0.105, -0.223 and -0.357.
3. Minus the average: **0.228**.

**That is the cross-entropy loss.**

- Normal errors lead to squared error.
- Yes or no leads to binary cross-entropy.
- One of many classes leads to categorical cross-entropy.
- Counts lead to the Poisson loss.

## Maximum a posteriori: adding what you already believe

Toss a coin 3 times and get 3 heads. Maximum likelihood says p = 3/3 = **1**: this coin will never show tails. Nobody believes that after 3 tosses.

**MAP**, maximum a posteriori, adds a prior, a belief held before the data. A simple way for a coin is to pretend that you have already seen some tosses. Let us add 2 heads and 2 tails, because most coins are nearly fair.

- 3 heads in 3 tosses: (3 + 2) / (3 + 4) = **0.714**. Much more sensible.
- 7 heads in 10: (7 + 2) / (10 + 4) = **0.643**. Pulled from 0.7 towards 0.5.
- 700 heads in 1000: 702 / 1004 = **0.699**. Hardly changed.

With little data the prior counts a lot. With much data it hardly matters.

In formulas, by Bayes' rule: posterior is proportional to likelihood times prior. With logs: **log posterior = log likelihood + log prior**, plus a constant. So MAP is maximum likelihood with one extra term.

That extra term is what we call **regularisation**:

- Believe that the weights are normal around 0: you get the L2 penalty, ridge.
- Believe in a Laplace distribution, which has a sharp peak at 0: you get the L1 penalty, lasso.

## What the sighted picture shows

A graph with p on the x axis and the likelihood on the y axis. It begins at (0, 0), rises to one smooth top at p = 0.7, and falls to (1, 0). The word "maximum" means the top of this hill. For the negative log-likelihood the picture is turned over and becomes a valley with its bottom at the same p.

## Mental model to keep

### As a picture

You are a detective with fingerprints in front of you, and several suspects. For each suspect you ask: "If you did it, how well would that explain these fingerprints?" You choose the one with the best explanation. MAP is the same detective, who also remembers which suspects have done such things before.

### As a rule, without a picture

1. Write the probability of the data as a formula with the unknown number in it.
2. Take the log, so the product becomes a sum.
3. Put a minus in front. Now it is a loss.
4. Find where its slope is 0, or go down step by step.
5. For MAP, add the log of the prior. It becomes a penalty.

## Check yourself

1. A coin shows 2 heads in 8 tosses. What is the maximum likelihood value of p?
2. The errors of a model are normal. Which loss follows from maximum likelihood?
3. You have two measurements, 10 and 14, with normal errors. What is the best estimate?

### Answers

1. 2/8 = 0.25.
2. Squared error.
3. Their mean, 12.

## Try next

- [Information](19-information.md), which reaches the same loss by another road
