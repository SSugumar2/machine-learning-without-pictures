# Outliers

- **Category**: Data preparation
- **Graphs used**: one box plot, given as numbers.
- **Prerequisites**: [Describing data with numbers](../00-foundations/14-describing-data-with-numbers.md), [The graph language](../00-foundations/03-the-graph-language.md)
- **Code file**: [03-outliers.py](../code/01-data-preparation/03-outliers.py)

## The idea in plain words

An outlier is a value far from the others. It may be a typing mistake, a broken sensor, or a real and important rare case. Before deciding what to do with it, you must find it.

Three rules are common for finding outliers, and three ways for handling them: **keep, cap or remove**. This file also shows a trap: the most popular rule can hide the very outlier it is looking for.

## The example we will use

Eight bus journeys, in minutes:

```
12, 14, 15, 15, 16, 17, 18, 60
```

The 60 was a day with a breakdown.

## The equation, piece by piece

### Interquartile range rule

```
lower limit = Q1 - 1.5 * IQR
upper limit = Q3 + 1.5 * IQR
```

Q1 and Q3 are the first and third quartiles, and IQR = Q3 - Q1. Values outside the limits are outliers. This is the rule of the box plot.

### z-score rule

```
z = (x - mean) / standard deviation
```

Often, a size of z above 3 is called an outlier.

### Robust z-score

```
robust z = 0.6745 * (x - median) / MAD
```

**MAD** is the median absolute deviation: the median of the distances from the median. The number 0.6745 makes the result comparable with an ordinary z-score for normal data. A common limit is 3.5.

## The derivation

Why can the z rule never find an outlier in a small sample?

1. Take n values. Let n - 1 of them be equal, and one be a distance d away from them.
2. The mean moves towards the far one by d / n.
3. The far value is then `d * (n - 1) / n` from the mean. Each of the others is `d / n` from it.
4. The variance: `( d^2 (n - 1)^2 / n^2 + (n - 1) * d^2 / n^2 ) / n = d^2 (n - 1) / n^2`.
5. The standard deviation: `d * sqrt(n - 1) / n`.
6. Divide the distance of step 3 by it: **`z = sqrt(n - 1)`**.

d has disappeared. However far away the value is, its z is never more than the square root of n - 1. With 8 values that is **2.65**. The rule "z above 3" **can never fire**, because the outlier pulls the mean and blows up the standard deviation that should expose it. This is called **masking**. With 101 values the largest possible z is 10, and the rule works again.

The median and the MAD hardly move when one value changes, so the robust z-score does not have this problem.

## Walkthrough with numbers

### Interquartile range

- Q1 = 14.75 and Q3 = 17.25, so IQR = **2.5**.
- Lower limit: 14.75 - 3.75 = **11**. Upper limit: 17.25 + 3.75 = **21**.
- 60 is above 21: **an outlier**. Everything else is inside.

### z-score

- Mean **20.88**, standard deviation **14.89**. The 60 pulled the mean above seven of the eight values.
- The z-scores are -0.60, -0.46, -0.39, -0.39, -0.33, -0.26, -0.19 and **2.63**.
- 2.63 is below 3. **The rule misses it.**

Without the 60, the mean is 15.29 and the standard deviation only 1.83. That is the truth that the outlier was hiding.

### Robust z-score

- Median **15.5**. Distances from it: 3.5, 1.5, 0.5, 0.5, 0.5, 1.5, 2.5, 44.5. Their median, the MAD, is **1.5**.
- The robust z of 60: 0.6745 times 44.5 / 1.5 = **20.01**. Clearly an outlier.
- The others are between -1.57 and 1.12.

### Handling it

- **Keep it**, and use a method that is not easily pulled, such as the median or Huber loss.
- **Cap it** at the limit. The 60 becomes 21. This is also called **Winsorizing**, usually with limits at chosen percentiles. The mean becomes **16**.
- **Remove it**. Removing the largest and the smallest value is called **trimming**. The trimmed mean of the middle six is **15.83**.
- The raw mean was **20.88**.

## The code

```python
import math


def quantile(values, q):
    s = sorted(values)
    place = (len(s) - 1) * q
    low = int(place)
    high = min(low + 1, len(s) - 1)
    return s[low] + (place - low) * (s[high] - s[low])


def iqr_limits(values, factor=1.5):
    q1, q3 = quantile(values, 0.25), quantile(values, 0.75)
    return q1 - factor * (q3 - q1), q3 + factor * (q3 - q1)


def z_scores(values):
    m = sum(values) / len(values)
    sd = math.sqrt(sum((v - m) ** 2 for v in values) / len(values))
    return [(v - m) / sd for v in values]


def robust_z(values):
    med = quantile(values, 0.5)
    mad = quantile([abs(v - med) for v in values], 0.5)
    return [0.6745 * (v - med) / mad for v in values]


def cap(values, low, high):
    return [min(max(v, low), high) for v in values]
```

With scikit-learn there are model-based detectors too, such as `IsolationForest` and `LocalOutlierFactor`. They have their own walkthroughs later.

## What the sighted picture shows

A box plot. The box goes from 14.75 to 17.25, with a line at the median 15.5. The lower whisker reaches 12 and the upper one 18. Far above, alone, is a dot at 60. In a histogram, the 60 is a lonely bar far to the right of a tight group.

## When it goes wrong

- **Removing every outlier by rule.** A fraud, a rare disease or a record day may be exactly what matters. Find out why the value is unusual first.
- **Using the z rule on small samples.** As shown, it cannot fire. Use the IQR or the robust z.
- **Looking at one column at a time.** A person of 150 cm and a person of 90 kg are both normal. A person of 150 cm weighing 150 kg is unusual. Such outliers need methods that look at several columns together.
- **Removing outliers from the test data.** The real world will still send them. Decide on a rule, and apply it the same way everywhere.

## The most important line

```python
return [0.6745 * (v - med) / mad for v in values]
```

Measured with tools that the outlier cannot bend.

## Mental model to keep

### As a picture

A class measures its own height by asking: "who is far from the class average?" A very tall visitor walks in. He raises the average and makes the class look spread out, so he seems only a little tall. The median student does not care who comes in: the middle of the line stays the middle.

### As a rule, without a picture

IQR rule: outside Q1 - 1.5 IQR or Q3 + 1.5 IQR. z rule: fails in small samples, because z can be at most the square root of n - 1. Robust z: median and MAD. Then keep, cap or remove, and say which.

## If you get confused, explore it by touch

Stand seven pens upright in a row, close together, and place one pen far away at the end of the table. Put a ruler across the tops and find its balance point, as the mean. It moves far towards the lonely pen. Then find the middle pen by counting from both ends. It has not moved at all.

## Check yourself

1. For 2, 4, 6, 8, 10, Q1 is 4 and Q3 is 8. What are the IQR limits? Is 30 an outlier?
2. You have 5 values. What is the largest z-score any of them can have?
3. Why does capping keep the number of rows?

### Answers

1. The IQR is 4, so the limits are -2 and 14. 30 is an outlier.
2. The square root of 4, which is 2.
3. It changes the value but does not remove the row.

## Try next

- [Scaling](04-scaling.md)
