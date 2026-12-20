# Describing data with numbers

- **Category**: Foundations
- **Prerequisites**: [Reading equations](04-reading-equations.md), [The graph language](03-the-graph-language.md)
- **Code file**: [14-describing-data-with-numbers.py](../code/00-foundations/14-describing-data-with-numbers.py)

## The idea in plain words

A sighted analyst looks at a histogram and says "most values are low, they are spread out, and a few are very high". A handful of numbers says the same, and says it more exactly. This file builds those numbers one by one.

They answer four questions: where is the middle, how spread out is it, is it leaning to one side, and does it have extreme values?

## The example we will use

Six people waited for a bus. Their waiting times in minutes, from smallest to largest:

```
3, 5, 5, 6, 8, 15
```

## Where is the middle?

### Mean

Add all the values and divide by how many there are. 42 divided by 6 = **7**.

```
mean = (1/n) * sum of x_i
```

**Read aloud:** "the mean equals one over n, times the sum of x i." In books the mean of a sample is "x bar", and the mean of a whole population is the Greek letter mu.

### Median

The middle value of the sorted list. With six values there are two in the middle, 5 and 6, so we take the number between them: **5.5**. Half of the people waited less than this and half waited more.

### Mode

The value that appears most often: **5**.

### Which one should you trust?

Remove the person who waited 15 minutes. The mean falls from 7 to **5.4**. The median only goes from 5.5 to **5**. One extreme value pulls the mean a lot and the median hardly at all.

So for incomes, house prices or waiting times, the median often describes an ordinary person better. If the mean is clearly larger than the median, there are some very large values.

## How spread out is it?

### Range

Largest minus smallest: 15 - 3 = **12**. It depends on only two people.

### Variance

It asks: how far are the values from the mean, on average?

1. The difference from the mean for each value: -4, -2, -2, -1, 1, 8.
2. Add them: **0**. This always happens, because the mean is the balance point. So the plain average of differences is useless.
3. Square them: 16, 4, 4, 1, 1, 64. Now nothing can cancel.
4. Add: 90. Divide by 6: **15**.

```
variance = (1/n) * sum of (x_i - mean)^2
```

**Read aloud:** "the variance is one over n, times the sum of the squared differences from the mean."

Look at step 4 again. The person who waited 15 minutes gives 64 of the 90. Variance is very sensitive to extreme values.

### Standard deviation

The variance is in "square minutes", which means nothing to us. So take the square root: **3.87 minutes**. It is a typical distance from the mean. It is written with the Greek letter sigma.

### Quartiles

Cut the sorted list into quarters.

- First quartile: **5**. A quarter of the values are at or below it.
- Third quartile: **7.5**. Three quarters are at or below it.
- The distance between them, the interquartile range: **2.5**.

The usual limit for outliers is 1.5 times this range above the third quartile: 7.5 + 3.75 = **11.25**. The value 15 is above it, so it is an outlier.

There are several ways to calculate quartiles when the place falls between two values. We use the one that NumPy and pandas use by default.

## How unusual is one value? The z-score

```
z = (x - mean) / standard deviation
```

**Read aloud:** "z equals x minus the mean, divided by the standard deviation."

It says how many standard deviations a value is from the mean.

- 15 minutes: 8 divided by 3.87 = **2.07**. About two spreads above the mean.
- 3 minutes: -4 divided by 3.87 = **-1.03**. One spread below.

z-scores have no unit, so you can compare waiting minutes with rupees. Standard scaling of data, used before many models, replaces every value by its z-score.

## Does it lean to one side? Skewness

Use the third power of the differences in place of the square. The third power keeps the sign, so the two sides fight against each other.

- The cubes: -64, -8, -8, -1, 1, 512. They add up to **432**.
- Divide by 6 and then by the standard deviation to the power 3: **1.24**.

- **Positive**: a long tail on the side of large values. Ours is positive, because of the 15.
- **Negative**: a long tail on the side of small values.
- **Near 0**: both sides are similar.

## Are there extreme values? Kurtosis

Use the fourth power. Extreme values then count enormously.

- The fourth powers: 256, 16, 16, 1, 1, 4096. Total 4386.
- Divide by 6 and then by the standard deviation to the power 4: **3.25**.

The normal bell curve has kurtosis 3, so it is used for comparison. Above 3: heavier tails, more extreme values. Below 3: lighter tails. Many libraries report this number **minus 3** and call it excess kurtosis. Check which one you are reading.

## The derivation

### Why the mean is the best single guess

Which one number a is closest to all values, if we measure closeness by squared differences?

1. The total error of a: `E = sum of (x_i - a)^2`.
2. Nudge a. The derivative is `-2 * sum of (x_i - a)`.
3. At the lowest point it is 0: `sum of (x_i - a) = 0`.
4. So `sum of x_i - n*a = 0`.
5. Therefore `a = (sum of x_i) / n`. **This is the mean.**

Check it with numbers: with a = 6 the total is 96, with a = 7 it is **90**, and with a = 8 it is 96. So the mean is the answer when we use squared error. If we use absolute error, the answer is the median. Remember this when you choose a loss function.

### Why we sometimes divide by n - 1

Usually our data is only a sample. We want the variance of the whole population, but we must use the mean of the sample, and the sample always lies a little closer to its own mean than to the true one. So the result comes out too small.

Test it with a tiny population: 2, 4, 6. Its true variance is **2.667**. There are 9 possible samples of two values, if the same value may be drawn twice.

- Divide by n each time, and average over the 9 samples: **1.333**. Too small.
- Divide by n - 1: **2.667**. Exactly right.

So for a sample we divide by n - 1. For our six people that gives 90 divided by 5 = **18**, and a standard deviation of **4.24**. NumPy divides by n by default. Pandas divides by n - 1. This explains many small differences between the two.

## Mental model to keep

### As a picture

Put the values as equal weights on a long plank, each at its own place. The mean is where the plank balances on one support. The far weight at 15 pulls the balance point towards itself. The median does not care how far the weights are. It only has the same number of weights on each side.

### As a rule, without a picture

- Middle: mean (balance), median (half and half), mode (most common).
- Spread: standard deviation around the mean, interquartile range around the median.
- Mean above median: some very large values.
- z-score: distance from the mean, counted in standard deviations.

## Check yourself

1. For 1, 3 and 5, what are the mean and the variance, dividing by n?
2. In a company the mean salary is twice the median salary. What does this tell you?
3. A value has a z-score of -3. What does it mean?

### Answers

1. The mean is 3. The squares are 4, 0 and 4, so the variance is 8 divided by 3, about 2.67.
2. A few people earn very much more than the rest.
3. It is 3 standard deviations below the mean, which is very unusual.

## Try next

- [Covariance and correlation](15-covariance-and-correlation.md)
