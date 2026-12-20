# Autoencoder for anomaly detection

- **Category**: Models that create data
- **Graphs used**: readings given as pairs of numbers.
- **Prerequisites**: [Autoencoder](01-autoencoder.md), [Anomaly detection](../09-clustering-reduction-and-patterns/13-anomaly-detection.md)
- **Code file**: [03-autoencoder-for-anomaly-detection.py](../code/19-models-that-create-data/03-autoencoder-for-anomaly-detection.py)

## The idea in plain words

Train an autoencoder only on **normal** data. It learns to rebuild normal data well. Something unusual does not fit what it learned, so its rebuild is poor: a large **rebuild error** signals an anomaly.

Choose a limit on the error from the training data, and flag anything above it.

## The example we will use

A machine with two sensors that move together: the second reads about twice the first. 500 normal readings with a little noise. The autoencoder here is the linear one from [Autoencoder](01-autoencoder.md), which is the same as keeping the first principal direction.

Five new readings: **(1, 2.05), (-0.5, -1), (1, -2), (3, 6.1) and (0, 1)**.

## The equation, piece by piece

```
error = |x - rebuild(x)|^2
limit = mean of training errors + 3 * their spread,    or the 99th percentile
anomaly if error > limit
```

## The derivation

Why a large error means "unusual": the autoencoder only keeps the directions the normal data uses. A reading that breaks the usual pattern has a large part in the directions that were thrown away, and that part shows up entirely as error.

## Walkthrough with numbers

### Training errors

Mean **0.011**, spread **0.0166**, largest **0.119**.

### Limits

- Mean + 3 spreads: **0.0609**
- 99th percentile: **0.0869**

### New readings

Errors:

- (1, 2.05): **0.0001**. Normal.
- (-0.5, -1): **0**. Normal.
- (1, -2): **3.1809**. Flagged: the sensors disagree in sign.
- (3, 6.1): **0.0001**. Normal, though larger than any training reading: it still follows the pattern.
- (0, 1): **0.1947**. Flagged: the second sensor reads without the first.

### False alarms

On the normal training readings, the mean + 3 spreads limit flags a share of **0.02**, the 99th percentile **0.01**. The limit sets how many false alarms you accept.

## The code

```python
def error(x):
    c = x - mean
    rebuilt = (c @ direction) * direction
    return float(((c - rebuilt) ** 2).sum())
```

In practice, a deep autoencoder in Keras or PyTorch replaces the single direction; the threshold step is the same.

## What the sighted picture shows

A histogram of rebuild errors for normal data, piled up near zero, with a vertical line at the limit. New readings appear as marks, most far left, a few far right beyond the line.

## When it goes wrong

- **Anomalies in the training data** teach the model to rebuild them.
- **New normal behaviour** looks anomalous until the model is retrained.
- **Large but normal values** may not be flagged, as with (3, 6.1): sometimes that is right, sometimes not.
- **The limit** trades missed anomalies against false alarms.

## The most important line

```python
rebuilt = (c @ direction) * direction
```

Rebuild with only what normal data uses; whatever is left over is the warning.

## Mental model to keep

### As a picture

A proofreader who has read thousands of well-written letters. Asked to retype a letter from memory, she does it almost perfectly for normal letters, but stumbles on a letter written in an odd way. How much she stumbles tells you how odd it is.

### As a rule, without a picture

Train on normal data only. Error = squared difference between input and rebuild. Limit from training errors: mean + 3 spreads, or a percentile. Above the limit: anomaly.

## If you get confused, explore it by touch

Lay coins along a ruler at an angle for normal readings. A new coin placed on the ruler line is normal; one placed far off the line, however close to the others, is an anomaly.

## Check yourself

1. Training errors have mean 0.02 and spread 0.01. What is the mean + 3 spreads limit?
2. Why train only on normal data?
3. Why was (3, 6.1) not flagged?

### Answers

1. 0.05.
2. So the model learns to rebuild normal data well and anomalies poorly.
3. It follows the normal pattern, the second sensor about twice the first, so it rebuilds well.

## Try next

- [Variational autoencoder](04-variational-autoencoder.md)
