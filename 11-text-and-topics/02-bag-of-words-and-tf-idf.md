# Bag of words and TF-IDF

- **Category**: Text and topics
- **Graphs used**: none.
- **Prerequisites**: [Preparing text](01-preparing-text.md), [Content-based recommendation](../10-recommendation-and-networks/01-content-based-recommendation.md)
- **Code file**: [02-bag-of-words-and-tf-idf.py](../code/11-text-and-topics/02-bag-of-words-and-tf-idf.py)

## The idea in plain words

The **bag of words** turns a document into a list of numbers: one number per word of the vocabulary, counting how often it appears. Word order is thrown away, as if the words were shaken in a bag.

**TF-IDF** then reweights the counts: words common in this document but rare in the collection count more, and words that appear everywhere count less.

These lists can be compared with cosine similarity, used to search, or fed to a model such as logistic regression or naive Bayes.

## The example we will use

Three short documents:

1. the cat sat on the mat
2. the dog sat on the log
3. cats and dogs

The vocabulary, in order: and, cat, cats, dog, dogs, log, mat, on, sat, the.

## The equation, piece by piece

```
count vector: for each vocabulary word, how many times it appears
idf (smooth) = ln( (1 + n) / (1 + df) ) + 1
idf (plain)  = ln( n / df )
tf-idf       = count * idf, then divided by the length of the whole list
```

- **n** is the number of documents, **df** the number containing the word.
- **Sublinear tf** replaces a count c by 1 + ln(c), so that 10 mentions do not count ten times as much as one.

## The derivation

Why divide by the length:

1. A long document has bigger counts for every word.
2. Without dividing, two documents about the same thing would look different only because one is longer.
3. After dividing, every document's list has length 1, and the cosine similarity is just the dot product.

## Walkthrough with numbers

### Count vectors

- Document 1: and 0, cat 1, cats 0, dog 0, dogs 0, log 0, mat 1, on 1, sat 1, **the 2**.
- Document 2: dog 1, log 1, on 1, sat 1, the 2, and 0 for the rest.

Note that "cat" and "cats" are different words unless the text is stemmed first.

### idf

- "the" and "sat": in 2 of 3 documents. Smooth idf **1.288**, plain idf **0.405**.
- "cat": in 1 document. Smooth **1.693**, plain **1.099**.

### Document 1 as tf-idf

cat **0.428**, mat **0.428**, on 0.325, sat 0.325, the **0.65**, and 0 elsewhere.

"the" is still the largest, because it appears twice. Removing stop words, or the plain idf, would shrink it more.

### Similarities

- Documents 1 and 2 with counts: **0.75**. With tf-idf: **0.634**. TF-IDF lowers the credit for the shared common words.
- Documents 1 and 3: **0** in both. "cats" and "cat" do not match.

### Variants

- Sublinear tf: counts 1, 2 and 10 become **1, 1.693 and 3.303**.
- With single words and pairs of words, the vocabulary has **20** columns.
- The hashing trick maps every word to one of a fixed number of columns, such as 2^20 = **1048576**, without storing a vocabulary.

## The code

```python
import math


def counts(d):
    return [d.split().count(w) for w in VOCAB]


def idf(w, smooth=True):
    df = sum(w in d.split() for d in DOCS)
    n = len(DOCS)
    return math.log((1 + n) / (1 + df)) + 1 if smooth else math.log(n / df)


def tfidf(d):
    v = [c * idf(w) for c, w in zip(counts(d), VOCAB)]
    length = math.sqrt(sum(x * x for x in v))
    return [x / length for x in v]
```

With scikit-learn: `CountVectorizer(ngram_range=(1, 2))`, `TfidfVectorizer(sublinear_tf=True, stop_words="english")` and `HashingVectorizer`. `TfidfVectorizer` gives the same similarities.

## What the sighted picture shows

A table with documents as rows and words as columns, mostly zeros, with a few numbers where each document's words are. Real tables have tens of thousands of columns and are over 99 percent zeros, which is why they are stored as sparse tables.

## When it goes wrong

- **Word order lost.** "dog bites man" and "man bites dog" are the same bag.
- **Synonyms.** "car" and "automobile" do not match. See [Latent semantic analysis](06-latent-semantic-analysis.md) and [Word embeddings](08-word-embeddings.md).
- **Huge vocabularies.** Set `min_df` and `max_features` to drop rare words.
- **Fitting idf on test documents.** Learn the vocabulary and idf on training documents only.

## The most important line

```python
v = [c * idf(w) for c, w in zip(counts(d), VOCAB)]
```

Count, then weigh by rarity.

## Mental model to keep

### As a picture

A tally sheet for each document, with one column per word, and a mark every time the word appears. TF-IDF then turns up the volume on columns that few documents mark, and down on columns that all documents mark.

### As a rule, without a picture

Counts per word. idf = ln((1 + n) / (1 + df)) + 1. Multiply, then divide by length. Compare with cosine. Order is lost; n-grams keep a little of it.

## If you get confused, explore it by touch

For each document, drop one bead in a labelled cup for every word. Line the cups up in alphabetical order. Two documents are similar if their beads sit in the same cups.

## Check yourself

1. With 3 documents, what is the smooth idf of a word in 1 document?
2. And of a word in all 3?
3. Why do "dog bites man" and "man bites dog" get the same bag of words?

### Answers

1. ln(4 / 2) + 1 = 1.693.
2. ln(4 / 4) + 1 = 1.
3. The bag of words keeps counts and throws away order.

## Try next

- [Tagging words](03-tagging-words.md)
