# AdaBoost

- **Category**: Trees and ensembles
- **Graphs used**: people standing on one line, given by positions.
- **Prerequisites**: [Bagging](05-bagging.md), [Powers, the number e, and logarithms](../00-foundations/06-powers-e-and-logarithms.md)
- **Code file**: [07-adaboost.py](../code/08-trees-and-ensembles/07-adaboost.py)

## The idea in plain words

Bagging trains many models side by side. **Boosting** trains them one after another, each paying most attention to the mistakes of the ones before.

**AdaBoost**, adaptive boosting, does this with **weights** on the examples:

1. Start with equal weights.
2. Train a weak model, usually a stump, on the weighted data.
3. Give it a **say** that is larger the fewer weighted mistakes it made.
4. Raise the weights of the examples it got wrong, and lower the rest.
5. Repeat. The final answer is a weighted vote of all the models.

## The example we will use

Ten people stand on a line at positions 1 to 10. Each is in team plus or team minus:

- Positions 1, 2, 3: **plus**
- Positions 4, 5, 6: **minus**
- Positions 7, 8, 9: **plus**
- Position 10: **minus**

No single stump, which can only cut the line once, gets them all right.

## The equation, piece by piece

```
error   = sum of the weights of the examples the stump gets wrong
say     = 0.5 * ln( (1 - error) / error )
weight  = weight * e^( -say * y * h(x) )     then divide all weights by their sum
final   = sign of ( sum over rounds of say * h(x) )
```

- **y** is +1 or -1, the true team.
- **h(x)** is the stump's answer, +1 or -1.
- y times h(x) is +1 when the stump is right and -1 when it is wrong. So right examples are multiplied by e^-say, and wrong ones by e^say.

## The derivation

AdaBoost can be read as adding one stump at a time to lower the **exponential loss**, e^(-y F(x)), where F is the weighted sum of the stumps so far.

1. Add a new stump h with say a: the loss becomes the sum of e^(-y F(x)) times e^(-a y h(x)).
2. The first factor is fixed. Call it the weight w of each example.
3. So the loss is e^-a times the weight of the right examples, plus e^a times the weight of the wrong ones. With normalised weights: e^-a (1 - error) + e^a error.
4. The slope with respect to a: -e^-a (1 - error) + e^a error = 0.
5. So e^(2a) = (1 - error) / error, and **a = 0.5 ln((1 - error) / error)**.
6. The weights for the next round are the new values of e^(-y F(x)): the old weight times e^(-a y h(x)). Exactly the update above.

A neat result: after the update, the wrong examples and the right examples each carry **half** of the total weight. So the stump just used is exactly as good as a coin on the new weights, and the next stump must find something else.

## Walkthrough with numbers

### Round 1

All weights are 0.1.

The best stump says plus for positions **at most 3.5**, and minus above. It gets 7, 8 and 9 wrong: error **0.3**.

Say: 0.5 ln(0.7 / 0.3) = **0.424**.

The wrong ones are multiplied by 1.528 and the right ones by 0.655. After dividing by the sum:

- Positions 7, 8 and 9: **0.167** each.
- All the others: **0.071** each.

The three wrong ones now carry 0.5 of the weight, and the seven right ones the other 0.5.

### Round 2

The best stump now says plus for positions **at most 9.5**, and minus for 10. It gets 4, 5 and 6 wrong. Their weights add up to an error of **0.214**. Say: **0.65**.

New weights:

- Positions 4, 5, 6: **0.167** each.
- Positions 7, 8, 9: **0.106** each.
- Positions 1, 2, 3 and 10: **0.045** each.

### Round 3

The best stump says **minus** for positions at most 6.5, and plus above. It gets 1, 2, 3 and 10 wrong, with an error of **0.182**. Say: **0.752**.

### The final vote

Each person's score is 0.424 times stump 1, plus 0.65 times stump 2, plus 0.752 times stump 3:

- Positions 1, 2, 3: **0.321**, plus. Right.
- Positions 4, 5, 6: **-0.526**, minus. Right.
- Positions 7, 8, 9: **0.978**, plus. Right.
- Position 10: **-0.321**, minus. Right.

Correct after round 1: **7** of 10. After round 2: **7**. After round 3: **10**. Three stumps, each of which can only cut the line once, together find four regions.

### The say for different errors

- Error 0.1: say **1.099**
- Error 0.3: **0.424**
- Error 0.5: **0**. A coin gets no say.
- Error 0.7: **-0.424**. Worse than a coin: its answers are used reversed.

## The code

```python
import math


def h(stump, x):
    cut, sign = stump
    return sign if x <= cut else -sign


def boost(rounds):
    w = [1 / len(XS)] * len(XS)
    out = []
    for _ in range(rounds):
        s = best_stump(w)
        err = sum(wi for wi, x, y in zip(w, XS, YS) if h(s, x) != y)
        say = 0.5 * math.log((1 - err) / err)
        w = [wi * math.exp(-say * y * h(s, x)) for wi, x, y in zip(w, XS, YS)]
        z = sum(w)
        w = [wi / z for wi in w]
        out.append((s, err, say, w))
    return out


def final(model, x):
    return sum(say * h(s, x) for s, err, say, w in model)
```

With scikit-learn: `AdaBoostClassifier(DecisionTreeClassifier(max_depth=1), n_estimators=3)`. Its says are **0.847, 1.299 and 1.504**, exactly twice ours, because it uses ln((1 - error) / error) without the half. Doubling every say does not change any vote, and its weights after normalising are the same. Its predictions agree with ours.

## What the sighted picture shows

A row of dots, drawn larger as their weight grows, round after round. The dots a stump gets wrong swell, and the next stump's cut moves to deal with them. A final picture shows the combined decision as coloured stretches of the line.

## When it goes wrong

- **Noisy labels.** A wrongly labelled example keeps getting heavier, and the model bends to fit it.
- **Outliers.** The exponential loss punishes large mistakes very hard.
- **Models that are too strong.** A deep tree may make no weighted mistakes, so the error is 0 and the say is infinite.
- **Too many rounds.** It can overfit, though often slowly.

## The most important line

```python
w = [wi * math.exp(-say * y * h(s, x)) for wi, x, y in zip(w, XS, YS)]
```

The mistakes grow heavier, so the next stump must look at them.

## Mental model to keep

### As a picture

A teacher marking a class test with several helpers in turn. After the first helper marks, the teacher puts a heavy weight on every question that helper got wrong, so the next helper studies those questions most. Each helper's opinion is trusted according to how well they did on the weighted questions.

### As a rule, without a picture

Equal weights. Fit a stump. Error = weight of mistakes. Say = 0.5 ln((1 - error) / error). Multiply wrong weights by e^say and right ones by e^-say, then normalise. Final = sign of the weighted sum.

## If you get confused, explore it by touch

Lay ten coins in a row. After each round, put an extra coin on top of each one the stump got wrong. Feel the stacks grow at the places that are hard, and notice that the next cut moves towards them.

## Check yourself

1. A stump has an error of 0.2. What is its say?
2. After an update, what share of the weight do the wrong examples carry?
3. Why does a stump with error 0.5 get no say?

### Answers

1. 0.5 ln 4 = 0.693.
2. Half.
3. It is no better than tossing a coin, so its answers carry no information.

## Try next

- [Gradient boosting](08-gradient-boosting.md)
