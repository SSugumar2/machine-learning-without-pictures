# Categorical cross-entropy

- **Category**: Loss and cost functions
- **Graphs used**: none. Everything is a short list of numbers.
- **Prerequisites**: [Binary cross-entropy](05-binary-cross-entropy.md), [Information](../00-foundations/19-information.md)
- **Code file**: [06-categorical-cross-entropy.py](../code/03-loss-and-cost-functions/06-categorical-cross-entropy.py)

## The idea in plain words

Now there are more than two possible answers, and exactly one is right: cat, dog or cow. The model gives each class a score. **Softmax** turns the scores into probabilities that add up to 1. The loss is minus the log of the probability given to the **right** class.

It is the same idea as with two classes. Language models use it too. There the classes are all the words that could come next.

## The example we will use

A picture of an animal. The scores are:

- cat: 2
- dog: 1
- cow: 0.1

The picture really shows a cat.

## The equation, piece by piece

### Step 1: softmax

```
p_k = e^(s_k) / sum of e^(s_j), over all classes j
```

**Read aloud:** "p k equals e to the power s k, divided by the sum of e to the power s j over all classes."

- **s_k** is the score of class k. It is also called a logit.
- e to the power of it makes every score positive and keeps the order.
- Dividing by the sum makes the total 1.

### Step 2: the loss

```
loss = - sum of y_k * log(p_k) = -log(p_true)
```

y_k is 1 for the right class and 0 for the others, so only one term remains.

LaTeX: `-\log \frac{e^{s_t}}{\sum_j e^{s_j}}`

## How it learns

The gradient for each score is again predicted minus true: `p_k - y_k`.

- cat, the truth: 0.659 - 1 = **-0.341**. Raise this score.
- dog: 0.242 - 0 = **0.242**. Lower it.
- cow: 0.099 - 0 = **0.099**. Lower it a little.

They add up to 0. What the right class gains is taken from the others, and the most dangerous rival, the dog, is pushed down hardest.

## The derivation

1. Write the loss with a log of a division: `L = -s_true + log( sum of e^(s_j) )`.
2. Take the slope for any score s_k. Begin with the second part. The outer slope of the log is 1 divided by the sum. The inner slope is e^(s_k). Together: `e^(s_k) / sum`, and this is exactly **p_k**.
3. The first part, -s_true, has slope -1 if k is the true class, and 0 if it is not. In both cases that is **-y_k**.
4. Add them: **`p_k - y_k`**.

### Why only differences between scores matter

Add 5 to every score. Each power is multiplied by e^5, above and below the fraction line, and it cancels. With scores 7, 6 and 5.1 the probabilities are still 0.659, 0.242 and 0.099.

This also keeps the computer safe. With scores 1000, 999 and 0, the power e^1000 is too large for an ordinary computer number. So we first subtract the largest score and use 0, -1 and -1000. The result is 0.731, 0.269 and 0.

## Walkthrough with numbers

1. The powers: e^2 = 7.39, e^1 = 2.72, e^0.1 = 1.11. The sum is 11.21.
2. Divide: cat **0.659**, dog **0.242**, cow **0.099**.
3. The truth is cat. The loss: -log(0.659) = **0.417**.

If the truth had been dog, the loss would be 1.417. With cow, 2.317.

**Doubling the scores** to 4, 2 and 0.2 gives 0.864, 0.117 and 0.019. The same order, but more sure. So the size of the scores is the confidence of the model.

### Numbers to compare with

A model that only guesses gives each class the same probability. Its loss is the log of the number of classes:

- 3 classes: 1.099
- 10 classes: 2.303
- 1000 classes: 6.908

A new network should start near this number. If your first loss is much higher, something is wrong.

### Two ways to write the truth

- **One-hot:** a list with a single 1, such as (1, 0, 0).
- **Sparse:** only the position of the right class, such as 0 in Python.

The loss is the same. Only the form of the data differs. Keras has two names for it, `CategoricalCrossentropy` and `SparseCategoricalCrossentropy`.

### Label smoothing

A one-hot truth asks for a probability of exactly 1. A score can come nearer and nearer, but never reach it, so the model becomes more and more sure of itself. Label smoothing asks for a little less. With a smoothing of 0.1 and 3 classes:

- right class: 0.9 + 0.1 divided by 3 = **0.933**
- each other class: 0.1 divided by 3 = **0.033**

The loss for our picture becomes **0.514**. The model is now also pushed back if it becomes too sure.

## The code

```python
import math


def softmax(scores):
    top = max(scores)
    powers = [math.exp(s - top) for s in scores]
    return [p / sum(powers) for p in powers]


def cross_entropy(scores, true_class):
    top = max(scores)
    log_total = top + math.log(sum(math.exp(s - top) for s in scores))
    return log_total - scores[true_class]
```

In PyTorch, `CrossEntropyLoss` takes the raw scores and does both steps. `NLLLoss` takes the output of `log_softmax` and does only the last step. The two roads give the same result.

## What the sighted picture shows

Two bar graphs side by side. The first has the predicted probabilities, with the cat bar highest. The second has the truth: one full bar for cat, and nothing else. The loss looks at only one thing, how high the predicted bar is at the place of the true one.

## When it goes wrong

- **Softmax twice.** PyTorch's `CrossEntropyLoss` already contains it. A softmax at the end of the model as well makes the training weak, and there is no error message.
- **More than one class can be right**, such as a picture with a cat and a dog. Softmax forces them to share. Use a sigmoid and binary cross-entropy for each class.
- **The wrong form of truth:** one-hot data with the sparse loss, or the reverse.

## The most important line

```python
return log_total - scores[true_class]
```

The loss is small when the true score is far above all the others together.

## Mental model to keep

### As a picture

A cake is shared among the classes according to their scores, and the cake never becomes larger. The loss asks only how big the slice of the right class is. To give it more, some must be cut from the others, and most is cut from whoever has the largest wrong slice.

### As a rule, without a picture

Powers of e, divide by the total, minus the log of the true one. The gradient is predicted minus true. A pure guess costs the log of the number of classes.

## If you get confused, explore it by touch

Take 100 beans as the probability. Share them into three cups: 66, 24 and 10. The loss depends only on the cup of the true class. Now move beans from the other cups into it, and notice that the total stays 100.

## Check yourself

1. The right class got a probability of 0.25. What is the loss?
2. There are 10 classes, and the first loss of your new network is 2.3. Is that good?
3. The probabilities are 0.5, 0.3 and 0.2, and the second class is right. What are the three gradients?

### Answers

1. -log(0.25) = 1.386.
2. It is what you should expect before any training: a pure guess.
3. 0.5, -0.7 and 0.2.

## Try next

- [Losses for unequal classes](07-losses-for-unequal-classes.md)
