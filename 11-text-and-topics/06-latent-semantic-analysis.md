# Latent semantic analysis

- **Category**: Text and topics
- **Graphs used**: none. Tables are given row by row.
- **Prerequisites**: [Bag of words and TF-IDF](02-bag-of-words-and-tf-idf.md), [Singular value decomposition](../09-clustering-reduction-and-patterns/08-singular-value-decomposition.md)
- **Code file**: [06-latent-semantic-analysis.py](../code/11-text-and-topics/06-latent-semantic-analysis.py)

## The idea in plain words

The bag of words treats "car" and "automobile" as unrelated words. A search for "automobile" misses a document that only says "car".

**Latent semantic analysis**, LSA, applies the [singular value decomposition](../09-clustering-reduction-and-patterns/08-singular-value-decomposition.md) to the table of words and documents, and keeps only the strongest few patterns, called **concepts**. Words that appear in similar documents end up close in concept space, even if they never appear together.

It is also called latent semantic indexing, LSI, when used for search.

## The example we will use

Five documents:

1. car engine road
2. automobile engine road
3. car automobile
4. garden flower rain
5. garden rain soil

The eight words: automobile, car, engine, flower, garden, rain, road, soil.

The table has a row for each word and a column for each document, with counts.

## The equation, piece by piece

```
A = U S V^T
keep the first k concepts:
    document j in concept space = column j of (S_k V_k^T)
    a new query q in concept space = S_k^(-1) U_k^T q
```

- **A** is the word by document table, 8 by 5 here.
- **U** connects words to concepts, **V** documents to concepts.

## The derivation

Why words that never meet can become close:

1. "car" and "automobile" appear only once together, in document 3.
2. But both appear with "engine" and "road", in documents 1 and 2.
3. The first concepts of the SVD capture the strongest patterns of co-occurrence: a "vehicles" pattern that includes car, automobile, engine and road.
4. Keeping only the strongest concepts throws away the small differences, so documents about vehicles land on the same concept, whichever word they use.

## Walkthrough with numbers

### The SVD

Singular values: **2.358, 2.236, 1.199, 1 and 1**. Two concepts keep **0.754** of the sum of squares.

### Documents in two concepts

The size of each document's two parts:

- Document 1: **1.55** and 0
- Document 2: 1.55 and 0
- Document 3: **0.87** and 0
- Document 4: 0 and **1.58**
- Document 5: 0 and 1.58

The first concept is vehicles, the second is gardens.

### Similarities

- Raw counts, documents 1 and 2: **0.667**. Documents 1 and 3: **0.408**. Documents 1 and 4: **0**.
- In concept space: 1 and 2: **1**. 1 and 3: **1**. 1 and 4: **0**.

### A search for "automobile"

- Raw cosine with document 1: **0**. "automobile" is not in it.
- In concept space, with each of the five documents: **1, 1, 1, 0 and 0**.

All three vehicle documents are found, including document 1, which never says "automobile".

## The code

The code file has no functions; the main steps are:

```python
import numpy as np

A = np.array([[d.split().count(t) for d in DOCS] for t in TERMS], float)
U, S, Vt = np.linalg.svd(A, full_matrices=False)
docs2 = (np.diag(S[:k]) @ Vt[:k]).T
q2 = np.diag(1 / S[:k]) @ U[:, :k].T @ q
```

With scikit-learn: `TruncatedSVD(n_components=100)` on a TF-IDF table, which works directly on sparse tables. It gives the same singular values.

## What the sighted picture shows

A scatter plot with the first two concepts as axes. Vehicle documents and words gather along one axis, garden ones along the other, with "car" and "automobile" close together.

## When it goes wrong

- **Choosing k.** Too few concepts blur different topics; too many keep the noise. 100 to 300 is common for large collections.
- **Concepts are hard to name.** They can have negative parts, which have no plain meaning.
- **Words with several meanings** get one position, mixing their senses.
- **Order.** It is still a bag of words.

## The most important line

```python
q2 = np.diag(1 / S[:k]) @ U[:, :k].T @ q
```

A query is moved into concept space the same way as the documents were.

## Mental model to keep

### As a picture

A library that shelves books not by their exact words but by what they are about. A book that says "car" and one that says "automobile" end up on the same shelf, because both talk about engines and roads.

### As a rule, without a picture

Word by document table. SVD. Keep k concepts. Compare documents and queries in concept space. Synonyms that share neighbours become similar.

## If you get confused, explore it by touch

Write each document's words on cards in a pile. Group piles that share words, even if one pile has "car" and the other "automobile": shared "engine" and "road" cards pull them together.

## Check yourself

1. Two singular values are 3 and 1. What share of the sum of squares does the first keep?
2. Why can LSA find a document that does not contain the query word?
3. What does LSA ignore that word embeddings also ignore at first?

### Answers

1. 0.9.
2. The query and the document share a concept, through words they each appear with.
3. Word order.

## Try next

- [Topic modelling with LDA](07-topic-modelling-with-lda.md)
