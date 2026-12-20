# Voting and averaging

- **Category**: Trees and ensembles
- **Graphs used**: none.
- **Prerequisites**: [Bagging](05-bagging.md), [Probability distributions](../00-foundations/17-probability-distributions.md)
- **Code file**: [11-voting-and-averaging.py](../code/08-trees-and-ensembles/11-voting-and-averaging.py)

## The idea in plain words

Train a few different kinds of model on the same data, such as a logistic regression, a naive Bayes and a tree, and combine their answers. Different models make different mistakes, so together they are often better than any one of them.

- **Hard voting:** each model says yes or no, and the majority wins.
- **Soft voting:** average the models' probabilities, then decide.
- **Weighted voting:** trust some models more than others.

For numbers, the same idea is **averaging** the predictions.

## The example we will use

Three models, A, B and C, give the chance that each of four emails is spam:

- Email 1: A 0.9, B 0.6, C 0.7
- Email 2: A 0.4, B 0.45, C 0.9
- Email 3: A 0.6, B 0.2, C 0.4
- Email 4: A 0.3, B 0.45, C 0.8

## The equation, piece by piece

```
hard vote:     yes if more than half the models say yes
soft vote:     yes if the average chance is above 0.5
weighted:      average = sum of (weight * chance) / sum of weights
```

### How often a majority is right

If n models are each right with chance p, independently:

```
chance the majority is right = sum over k above n/2 of (n choose k) p^k (1 - p)^(n - k)
```

## The derivation

For 3 models, each right with chance 0.7:

1. The majority is right if all 3 are right, or exactly 2.
2. All 3: 0.7^3 = 0.343.
3. Exactly 2: there are 3 ways to choose which one is wrong, each with 0.7^2 times 0.3 = 0.147. Total 0.441.
4. Together: **0.784**, better than any single model.

This needs independence. Models trained on the same data make related mistakes, so the real gain is smaller. And if each model is worse than a coin, p below 0.5, the majority is **worse** than one model.

## Walkthrough with numbers

### Hard voting

Each model's yes, for the four emails:

- A: yes, no, yes, no
- B: yes, no, no, no
- C: yes, yes, no, yes

Majority: **yes, no, no, no**.

### Soft voting

Average chances: **0.733, 0.583, 0.4 and 0.517**. Decision: **yes, yes, no, yes**.

Emails 2 and 4 changed. In email 2, A and B said no, but only just, at 0.4 and 0.45, while C was very sure, at 0.9. Hard voting counts only who says yes; soft voting also counts how sure they are.

### Weighted, with A counted twice

Weights 2, 1 and 1. Averages: **0.775, 0.537, 0.45 and 0.463**. Decision: **yes, yes, no, no**.

Email 4 changed back: A's 0.3 now has more weight.

### The value of a crowd

Majority right, models independent, each right with chance 0.7:

- 1 model: **0.7**
- 3 models: **0.784**
- 5 models: **0.837**
- 25 models: **0.983**

Each right with chance 0.4:

- 3 models: **0.352**
- 25 models: **0.154**

A crowd of poor models becomes surely wrong.

### Averaging numbers

Three models predict a price of 10, 12 and 17. The average is **13**.

If each prediction has variance 1, the average of 3 has a variance of **0.333** when they are independent, but **0.933** when their correlation is 0.9. Variety matters more than number.

### A check against scikit-learn

Three models trained on eight customers, with x from 1 to 8: logistic regression, Gaussian naive Bayes and a stump. At x = 4.5, the average of their three chances, by hand, is **0.6**. `VotingClassifier(voting="soft")` gives the same.

## The code

```python
def hard(*models):
    return [int(sum(m[i] > 0.5 for m in models) > len(models) / 2) for i in range(len(models[0]))]


def soft(*models, weights=None):
    weights = weights or [1] * len(models)
    return [sum(w * m[i] for w, m in zip(weights, models)) / sum(weights) for i in range(len(models[0]))]
```

With scikit-learn: `VotingClassifier(estimators, voting="hard")` or `"soft"`, with `weights=[2, 1, 1]`, and `VotingRegressor` for averaging numbers.

## What the sighted picture shows

A table with one row per model and one column per example, holding each model's answer, and a final row for the vote. Sometimes a bar chart of the three chances for one email, with a dashed line at 0.5.

## When it goes wrong

- **Similar models.** Three almost identical models vote almost identically.
- **Soft voting with badly calibrated models.** A model that is always too sure dominates the average. See [Precision-recall curve](../04-measuring-a-model/04-precision-recall-curve.md) for calibration.
- **Weights chosen on test data.** Choose them by cross-validation.
- **One strong model and two weak ones.** The weak ones can outvote it in hard voting.

## The most important line

```python
return [sum(w * m[i] for w, m in zip(weights, models)) / sum(weights) for i in range(len(models[0]))]
```

Average the confidence, not just the verdict.

## Mental model to keep

### As a picture

A panel of three judges. In a show of hands, each judge's opinion counts the same, however unsure. If each judge instead says how sure they are, one confident expert can outweigh two hesitant ones.

### As a rule, without a picture

Hard: majority of yes or no. Soft: average of chances. Weighted: give better models more say. A majority helps only if the models are better than a coin and make different mistakes.

## If you get confused, explore it by touch

Give three people a number of beads from 0 to 10 to show how sure they are. Count raised hands first, then count all beads together. The two counts can lead to different decisions.

## Check yourself

1. Two models say 0.6 and one says 0.1. What do hard and soft voting decide?
2. Why must the models be better than a coin for voting to help?
3. Why can soft voting be fooled by one model?

### Answers

1. Hard: yes, 2 to 1. Soft: the average is 0.433, so no.
2. Otherwise the majority is wrong more often than one model.
3. A badly calibrated model that is always extremely sure pulls the average with it.

## Try next

- [Stacking and blending](12-stacking-and-blending.md)
