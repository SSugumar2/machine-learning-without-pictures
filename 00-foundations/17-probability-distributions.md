# Probability distributions

- **Category**: Foundations
- **Prerequisites**: [Probability by counting people](16-probability-by-counting.md), [Describing data with numbers](14-describing-data-with-numbers.md)
- **Code file**: [17-probability-distributions.py](../code/00-foundations/17-probability-distributions.py)

## The idea in plain words

A distribution is a complete list of what can happen and how likely each thing is. All the probabilities together always make 1.

A few distributions appear again and again, because the same kinds of situation appear again and again: one yes or no, counting successes, counting arrivals, measuring something. Learn the story of each one, and you will know when to use it.

## Two kinds

**Discrete**: the results can be counted, like 0, 1, 2 heads. Each has its own probability. On a graph these are separate bars.

**Continuous**: the result can be any number, like a height of 165.3 cm. The chance of one exact value is 0, so we ask about **ranges**: between 160 and 170. The graph is a smooth curve called a density.

For a curve, sighted people say "probability is the area under the curve". In counts: let 100 people stand in order of height. The area between 160 and 170 is simply how many of the 100 stand in that part. The height of the curve says how **crowded** it is there.

## Discrete distributions

### Bernoulli: one yes or no

One toss, one click, one message: it happens with probability p, or it does not.

- With p = 0.3: yes 0.3, no 0.7.
- Mean: p = **0.3**. Variance: p times (1 - p) = **0.21**.

It is behind logistic regression and binary cross-entropy.

### Binomial: how many successes in n tries?

Toss a fair coin 4 times. How many heads?

- 0 heads: 1 way, 0.0625
- 1 head: 4 ways, 0.25
- 2 heads: 6 ways, 0.375
- 3 heads: 4 ways, 0.25
- 4 heads: 1 way, 0.0625

There are 16 equally likely orders in all. The shape is a small hill, highest at 2.

```
P(k) = C(n, k) * p^k * (1 - p)^(n - k)
```

**Read aloud:** "the probability of k successes is n choose k, times p to the power k, times 1 minus p to the power n minus k." Here n choose k is the number of ways to pick which k of the n tries succeed.

Mean n times p = **2**. Variance n times p times (1 - p) = **1**.

### Poisson: how many arrivals in a fixed time?

On average 2 autos pass each minute. How many pass in the next minute?

- 0 autos: 0.135
- 1: 0.271
- 2: 0.271
- 3: 0.180
- 4: 0.090
- 5: 0.036

It has no upper limit, but large numbers soon become very unlikely. The shape rises quickly and has a longer tail on the right.

```
P(k) = e^(-m) * m^k / k!
```

m is the average number. k! is read "k factorial", and means k times (k - 1) and so on down to 1. The mean and the variance are **both m**. This is a useful test: if the variance of your counts is much larger than the mean, Poisson does not fit.

It is behind Poisson regression.

## Continuous distributions

### Uniform: everything is equally likely

A bus comes at any moment in the next 10 minutes. The density is a level line from 0 to 10, and 0 outside. The chance that it comes in the first 3 minutes is 3 out of 10 = **0.3**. The mean is 5 and the variance about 8.33.

### Normal: the bell

Many measurements gather around a middle value and become rarer on both sides. It is described by two numbers: the mean, mu, and the standard deviation, sigma.

Take heights with mean 165 cm and standard deviation 10 cm. The height of the curve at five places:

- 145 cm: 0.0054
- 155 cm: 0.0242
- 165 cm: 0.0399, the top
- 175 cm: 0.0242
- 185 cm: 0.0054

The two sides match. The curve is steepest at exactly one standard deviation from the middle, at 155 and 175.

**Three numbers to remember:**

- within 1 standard deviation, 155 to 175: about **68** people in 100
- within 2, 145 to 185: about **95** in 100
- within 3, 135 to 195: about **99.7** in 100

To answer any question about a normal distribution, turn the value into a z-score. 175 cm has z = 1, and about **84** people in 100 are shorter.

```
f(x) = 1 / (sigma * sqrt(2*pi)) * e^( -(x - mu)^2 / (2*sigma^2) )
```

Do not be afraid of it. Take it apart:

- `(x - mu)^2` is the squared distance from the middle.
- The minus sign and e turn a large distance into a small height.
- Dividing by `2*sigma^2` sets how quickly it falls.
- The part in front only makes the whole area equal to 1.

Why is it so common? When many small independent effects are added, the total is close to normal. This is the central limit theorem.

### Exponential: how long until the next arrival?

Autos come on average every 5 minutes. The chance that one has come:

- within 5 minutes: 0.63
- within 10 minutes: 0.86
- within 15 minutes: 0.95

The density is highest at 0 and falls all the way, like a slide. Short waits are the most common.

## Distributions made for testing

You will use these in the statistics part. Here are only their stories.

- **t distribution**: a bell with thicker tails. It is used when the spread itself had to be estimated from a small sample. The chance to be more than 2 away from the middle is 0.046 for the normal curve, but 0.139 for t with 3 degrees of freedom, and 0.055 with 30. As the sample grows, t becomes the normal curve.
- **Chi-square**: add up the squares of k independent standard normal numbers. It is never negative, leans to the right, and its mean is k. It is used for counts in tables.
- **F**: the ratio of two spreads. If both groups really have the same spread, it is usually near 1. It is used in ANOVA.

**Degrees of freedom** means how many values are still free to vary. If three numbers have the mean 5, you can choose two of them freely. The third is then fixed. So there are 2 degrees of freedom.

## The derivation

### The binomial formula

Two heads in 4 tosses, with p = 0.3 for heads.

1. One particular order, such as head, head, tail, tail: 0.3 times 0.3 times 0.7 times 0.7. In letters: `p^k * (1 - p)^(n - k)`.
2. Every other order with two heads has the same probability.
3. How many orders are there? Choose which 2 of the 4 tosses are heads: 6 ways. In letters: C(n, k).
4. Multiply: 6 times 0.0441 = **0.265**.

### Poisson is the binomial with very many tries

Cut the minute into more and more pieces, with a smaller and smaller chance in each, so that the average stays 2. The probability of no arrival:

- 10 pieces with chance 0.2: 0.8^10 = 0.107
- 100 pieces with 0.02: 0.98^100 = 0.133
- 1000 pieces with 0.002: 0.135
- Poisson: e^-2 = **0.135**

It settles at e^-2. This is the same e that we met with the bank interest.

## Mental model to keep

### As a picture

A hundred people walk into a hall and each stands at the place of their own number. Where do they crowd together? For a uniform distribution they are spread evenly. For a normal one, there is a thick crowd in the middle that becomes thinner on both sides. For an exponential, the crowd is at the door.

### As a rule, without a picture

- One yes or no: Bernoulli.
- Number of yes in n tries: binomial.
- Number of arrivals in a fixed time: Poisson.
- Waiting time until the next arrival: exponential.
- A sum of many small effects: normal.

## Check yourself

1. Toss 3 fair coins. What is the probability of exactly 2 heads?
2. Heights have mean 165 and standard deviation 10. What is the z-score of 180?
3. You count the calls that arrive at a help desk each hour. Which distribution would you try first?

### Answers

1. 3 ways, each 0.125: 0.375.
2. 1.5.
3. Poisson.

## Try next

- [Maximum likelihood and maximum a posteriori](18-maximum-likelihood.md)
