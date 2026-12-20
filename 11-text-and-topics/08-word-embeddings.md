# Word embeddings

- **Category**: Text and topics
- **Graphs used**: none. Word vectors are given as short lists of numbers.
- **Prerequisites**: [Vectors](../00-foundations/10-vectors.md), [Binary cross-entropy](../03-loss-and-cost-functions/05-binary-cross-entropy.md)
- **Code file**: [08-word-embeddings.py](../code/11-text-and-topics/08-word-embeddings.py)

## The idea in plain words

A **word embedding** gives every word a short list of numbers, a vector, so that words used in similar ways get similar vectors. "king" ends up near "queen", "Paris" near "Delhi".

The idea comes from a saying in linguistics: you know a word by the company it keeps. Training looks at which words appear near which.

- **Word2Vec, skip-gram:** from a word, predict the words around it.
- **Word2Vec, CBOW** (continuous bag of words): from the words around, predict the middle word.
- **Negative sampling:** instead of comparing with every word in the vocabulary, compare with the true neighbour and a few random words.
- **GloVe:** fit the vectors to a table of how often words appear together.
- **FastText:** build a word's vector from its character pieces, so new and misspelt words get vectors too.

## The example we will use

The sentence "the cat sat on the mat", and tiny two-number vectors chosen by hand:

- **cat** as a centre word: (0.5, 0.1)
- **sat** as a context word: (0.4, 0.3)
- two random "negative" words: **mat** (0.1, -0.2) and **on** (-0.3, 0.2)

## The equation, piece by piece

### Skip-gram with negative sampling

For a true pair, centre word v and context word u, and negative words n:

```
loss = -ln( sigmoid(v . u) )  -  sum over negatives of ln( sigmoid( -(v . n) ) )
```

- The first part wants v . u large: true neighbours should point the same way.
- The second wants v . n small: random words should not.
- This is [binary cross-entropy](../03-loss-and-cost-functions/05-binary-cross-entropy.md): true pair labelled 1, negatives labelled 0.

### Gradient on the centre vector

```
gradient = (sigmoid(v . u) - 1) * u  +  sum over negatives of sigmoid(v . n) * n
```

### Negative words are drawn by count^0.75

### GloVe's weight

```
f(x) = (x / 100)^0.75 if x < 100, else 1
```

It reduces the influence of rare pairs and caps the most common ones.

## The derivation

Why the gradient has that form:

1. The slope of -ln(sigmoid(s)) with respect to s is sigmoid(s) - 1.
2. The slope of -ln(sigmoid(-s)) with respect to s is sigmoid(s).
3. With s = v . u, the slope of s with respect to v is u. With s = v . n, it is n.
4. Put together by the chain rule: (sigmoid(v . u) - 1) u + sum of sigmoid(v . n) n.

Moving v against the gradient pulls it towards u and away from the negatives.

Why only a few negatives: a full softmax divides by a sum over the whole vocabulary, often 100000 words, for every pair. Negative sampling replaces that with a handful of words.

## Walkthrough with numbers

### Training pairs

With a window of 1, skip-gram makes these pairs, centre then context: the cat, cat the, cat sat, sat cat, sat on, on sat, on the, the on, the mat, mat the. **10** pairs. With a window of 2: **18**.

For CBOW, the context of "sat" with a window of 1 is **cat** and **on**, averaged, to predict "sat".

### One step of negative sampling

- v . u for cat and sat: 0.2 + 0.03 = **0.23**. sigmoid: **0.5572**.
- The loss: **1.9233**.
- The gradient on cat's vector: **(-0.2666, -0.1408)**.
- With a step of 0.5, cat becomes **(0.6333, 0.1704)**: closer to sat's direction.
- The loss after the step: **1.8786**. Lower.

### Choosing negatives

With counts of 100 and 1, plain counts would pick the common word 99 percent of the time. With the power 0.75: **0.969** and **0.031**. Rare words get a little more chance.

### GloVe

The weight for co-occurrence counts 1, 10, 100 and 500: **0.032, 0.178, 1 and 1**.

In the sentence, with a window of 1, the pairs (the, cat), (on, the) and (the, mat) each appear **1** time.

### FastText

"where", with start and end marks, gives the three-letter pieces: **<wh, whe, her, ere, re>**.

"here" gives: **<he, her, ere, re>**.

They share **ere, her and re>**. A misspelt or new word shares pieces with known words, so it still gets a sensible vector: the sum of its pieces' vectors.

### Analogies

With hand-made vectors king (0.9, 0.8), man (0.5, 0.1) and woman (0.5, 0.9): king - man + woman = **(0.9, 1.6)**. Its cosine with queen at (0.9, 1.5) is **1.0**, and with apple at (0.1, 0) only **0.49**. In trained embeddings, such directions often, but not always, carry meanings like "male to female".

## The code

```python
import math


def pairs(words, window):
    out = []
    for i, w in enumerate(words):
        for j in range(max(0, i - window), min(len(words), i + window + 1)):
            if j != i:
                out.append((w, words[j]))
    return out


def sigmoid(x):
    return 1 / (1 + math.exp(-x))


def char_ngrams(word, n=3):
    w = "<" + word + ">"
    return [w[i:i + n] for i in range(len(w) - n + 1)]
```

With the package gensim: `Word2Vec(sentences, vector_size=100, window=5, sg=1, negative=5)` for skip-gram, `sg=0` for CBOW, and `FastText`. GloVe vectors are usually downloaded ready-made. None of these are run in the code file.

## What the sighted picture shows

A scatter plot of words squeezed into two dimensions, with related words in clumps: days of the week together, countries together. Arrows from "man" to "woman" and from "king" to "queen" point in nearly the same direction.

## When it goes wrong

- **One vector per word.** "bank" has one vector for both money and river. Contextual models, such as BERT, give a different vector in each sentence.
- **Bias.** Embeddings learn the stereotypes present in the text they were trained on.
- **Small data.** Vectors need millions of words to become meaningful.
- **Analogies are cherry-picked.** Many fail.

## The most important line

```python
g = [(sigmoid(dot(v_cat, u_sat)) - 1) * a for a in u_sat]
```

Pull a word towards its real neighbours, push it away from random ones.

## Mental model to keep

### As a picture

Guests at a large party. Those who keep ending up in the same conversations drift towards each other across the room. After a long evening, where a person stands tells you who they talk with, and people with similar friends stand close even if they never spoke directly.

### As a rule, without a picture

Words used in similar contexts get similar vectors. Skip-gram: word predicts neighbours. CBOW: neighbours predict word. Negative sampling: true pair up, random pairs down. GloVe: fit co-occurrence counts. FastText: sum of character pieces.

## If you get confused, explore it by touch

Lay out cards for words on a table. Each time two words appear next to each other in a sentence, slide their cards a little closer. Each time you pick a random pair, slide them a little apart. After many sentences, related words lie together.

## Check yourself

1. How many skip-gram pairs, window 1, does "a b c" give?
2. What is sigmoid of 0?
3. Why does FastText give a vector to a word it never saw?

### Answers

1. 4: a b, b a, b c, c b.
2. 0.5.
3. Its vector is built from character pieces that were seen in other words.

## Try next

- The next category: time series and survival
