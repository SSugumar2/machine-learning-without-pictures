# Naive Bayes

- **Category**: Neighbours, probability and margins
- **Graphs used**: none.
- **Prerequisites**: [Probability by counting people](../00-foundations/16-probability-by-counting.md), [Probability distributions](../00-foundations/17-probability-distributions.md)
- **Code file**: [03-naive-bayes.py](../code/07-neighbours-probability-and-margins/03-naive-bayes.py)

## The idea in plain words

Naive Bayes turns Bayes' rule into a classifier. To decide whether a message is spam, it asks: how likely are these words in spam, how likely in normal messages, and how common is each kind of message?

It is called **naive** because it assumes the words are independent of each other once the class is known. This is clearly false, since "free" and "prize" often come together, but the method works surprisingly well, is very fast, and needs little data.

Types in this file: multinomial, Bernoulli, Gaussian and complement naive Bayes; Laplace smoothing; and working in logs.

## The example we will use

Six training messages:

- **Spam:** "win money now", "win win prize", "money prize now"
- **Ham**, meaning normal: "meeting now", "lunch money", "meeting lunch now"

The vocabulary is six words: win, money, now, prize, meeting, lunch.

The new message is **"win money meeting"**.

## The equation, piece by piece

### Bayes' rule

```
P(class | words) = P(words | class) * P(class) / P(words)
```

**Read aloud:** "the chance of the class given the words equals the chance of the words given the class, times the chance of the class, divided by the chance of the words."

P(words) is the same for every class, so to compare classes we only need the top.

### The naive step

```
P(words | class) = P(word 1 | class) * P(word 2 | class) * ...
```

### Multinomial, with Laplace smoothing

```
P(word | class) = (count of word in class + alpha) / (all words in class + alpha * vocabulary size)
```

- **alpha** is usually 1. It pretends every word was seen alpha extra times in every class.

### Bernoulli

It uses whether each word is **present or absent**, for every word in the vocabulary:

```
P(word present | class) = (documents of class with the word + alpha) / (documents of class + 2 * alpha)
```

Absent words contribute 1 minus that.

### Gaussian

For number columns, each class gets a normal curve with its own mean and variance, and the height of that curve at the new value is used as P(value | class).

## The derivation

### Why multiply

1. By the chain rule of probability, P(a and b | c) = P(a | c) times P(b | a and c).
2. The naive assumption says that once c is known, a tells nothing more about b: P(b | a and c) = P(b | c).
3. So P(a and b | c) = P(a | c) times P(b | c). Repeat for every word.

### Why work in logs

1. Each word chance is small, and multiplying hundreds of them gives a number too small for a computer to store.
2. The log of a product is the sum of the logs.
3. The class with the largest product also has the largest sum of logs, because the log always rises.

### Why smoothing is needed

If a word never appeared in a class, its chance is 0, and the whole product becomes 0, whatever the other words say. One unseen word vetoes everything.

## Walkthrough with numbers

### Counting

- **Spam counts:** win 3, money 2, now 2, prize 2, meeting 0, lunch 0. Total 9 words.
- **Ham counts:** win 0, money 1, now 2, prize 0, meeting 2, lunch 2. Total 7 words.
- Priors: 3 of 6 messages each, so 0.5 and 0.5.

### Without smoothing

"win" never appears in ham, and "meeting" never appears in spam. Both products are **0**. The model cannot decide.

### With Laplace smoothing, alpha = 1

Spam: each word is (count + 1) / (9 + 6):

- win: 4 / 15 = **0.267**
- money: 3 / 15 = **0.2**
- meeting: 1 / 15 = **0.067**

Ham: each word is (count + 1) / (7 + 6):

- win: 1 / 13 = **0.077**
- money: 2 / 13 = **0.154**
- meeting: 3 / 13 = **0.231**

Multiply with the prior of 0.5:

- Spam: **0.001778**
- Ham: **0.001365**

Divide by their sum: the chance of spam is **0.566**. Spam, but only just. "win" pointed to spam and "meeting" to ham.

### In logs

The log scores are **-6.332** for spam and **-6.596** for ham. The larger, spam, wins, as before.

The product of 200 chances of 0.01 is **0** on a computer: it is too small to store. The sum of their logs is **-921.03**, an ordinary number.

### Bernoulli

Now each of the six words counts as present or absent. For spam, the chance that a spam message contains "win" is (2 + 1) / (3 + 2) = 0.6, because 2 of the 3 spam messages contain it.

The new message lacks "now", "prize" and "lunch", and Bernoulli counts these absences too. The scores are **0.004608** for spam and **0.003072** for ham. The chance of spam is **0.6**.

### Complement naive Bayes

Instead of asking how well spam explains the message, it asks how badly **everything except spam** explains it. With unequal classes, the complement has more data, so its estimates are steadier.

- Score for spam: minus the sum of log chances of the words in ham: **5.903**
- Score for ham: the same using the spam counts: **5.639**

The larger score wins: **spam**. It is mostly used for text with unequal classes.

### Gaussian

Message lengths, in characters:

- Spam: 20, 30, 40. Mean **30**, variance **66.667**.
- Ham: 50, 60, 70. Mean **60**, variance 66.667.

A new message is 42 characters long. The height of the spam curve at 42 is **0.0166**, the ham curve **0.0043**. The chance of spam is **0.794**.

## The code

```python
import math


def counts(docs):
    c = {w: 0 for w in VOCAB}
    for d in docs:
        for w in d.split():
            c[w] += 1
    return c


def multinomial(docs, message, alpha=1):
    c = counts(docs)
    total = sum(c.values())
    p = 0.5
    for w in message.split():
        p *= (c[w] + alpha) / (total + alpha * len(VOCAB))
    return p


def bernoulli(docs, message, alpha=1):
    words = set(message.split())
    p = 0.5
    for w in VOCAB:
        has = sum(w in d.split() for d in docs)
        q = (has + alpha) / (len(docs) + 2 * alpha)
        p *= q if w in words else 1 - q
    return p


def gaussian(x, values):
    m = sum(values) / len(values)
    var = sum((v - m) ** 2 for v in values) / len(values)
    return math.exp(-(x - m) ** 2 / (2 * var)) / math.sqrt(2 * math.pi * var)
```

With scikit-learn: `MultinomialNB(alpha=1)`, `BernoulliNB`, `GaussianNB` and `ComplementNB`, with `CountVectorizer` to count words. The scikit-learn results match: **0.566**, **0.6** and **0.794**.

## What the sighted picture shows

For Gaussian naive Bayes: two bell curves on one axis, one for each class, with a vertical line at the new value showing which curve is higher there. For text: bar charts of word counts, one per class.

## When it goes wrong

- **Zero counts** without smoothing.
- **Strongly linked features.** The same evidence counted twice makes the model too sure. Its rankings are often fine, but its probabilities are too close to 0 or 1.
- **Gaussian on skewed columns.** Change their shape first.
- **Words never seen in training.** Usually ignored. Know that your library does this.

## The most important line

```python
p *= (c[w] + alpha) / (total + alpha * len(VOCAB))
```

Count, add one, divide, multiply.

## Mental model to keep

### As a picture

A detective with two suspects, spam and ham. Each word in the message is a clue. For each clue, she asks: how typical is this clue of each suspect? She multiplies the answers, clue by clue, and adds a small benefit of the doubt so that no single missing clue clears a suspect entirely.

### As a rule, without a picture

Prior times the product of word chances. Smooth with alpha. Sum logs instead of multiplying. Multinomial: counts. Bernoulli: present or absent. Gaussian: a bell curve per class. Complement: steadier for unequal classes.

## If you get confused, explore it by touch

Put three cups labelled spam and three labelled ham. Drop a bead into a cup for every word of each message. To judge a new word, count its beads in the spam cups and in the ham cups, add one bead to each side, and compare.

## Check yourself

1. A word was seen 0 times in a class with 10 words, and the vocabulary has 5 words. With alpha = 1, what is its chance?
2. Spam scores 0.003 and ham 0.001. What is the chance of spam?
3. Why is the method called naive?

### Answers

1. 1 / 15 = 0.067.
2. 0.75.
3. It assumes the words are independent once the class is known.

## Try next

- [Discriminant analysis](04-discriminant-analysis.md)
