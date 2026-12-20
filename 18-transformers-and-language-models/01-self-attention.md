# Self-attention

- **Category**: Transformers and language models
- **Graphs used**: none. Tables are given row by row.
- **Prerequisites**: [Attention on RNNs](../17-recurrent-networks-and-sequences/07-attention-on-rnns.md), [Matrices](../00-foundations/11-matrices.md)
- **Code file**: [01-self-attention.py](../code/18-transformers-and-language-models/01-self-attention.py)

## The idea in plain words

In **self-attention**, every word of a sentence looks at every word of the **same** sentence, itself included, and builds a new version of itself from what it finds.

Each word makes three things from its vector:

- a **query**: the question it asks
- a **key**: what it offers to be found by
- a **value**: what it hands over when chosen

Each word asks its question to every word. The match between a query and a key is a score. The scores become a **table of shares that add up to 1**, and each word's new vector is the share-weighted mix of all the values.

No recurrence: all words are processed at once, which is why transformers train so fast.

## The example we will use

Three words, each a vector of 4 numbers:

- **I**: 1, 0, 1, 0
- **love**: 0, 2, 0, 2
- **tea**: 1, 1, 1, 1

Query, key and value tables of size 4 by 2:

- WQ, row by row: 1, 0; 0, 1; 1, 0; 0, 1
- WK: 0, 1; 1, 0; 0, 1; 1, 0
- WV: 0.5, 0; 0, 0.5; 0, 0.5; 0.5, 0

## The equation, piece by piece

```
Q = X WQ,   K = X WK,   V = X WV
scores = Q K^T / square root of d
A = softmax of each row of the scores
output = A V
```

- **d** is the length of a query, 2 here.

## The derivation

Why divide by the square root of d:

1. A dot product of two vectors of length d, with random parts of spread 1, has a spread of about the square root of d.
2. For d = 64, scores spread widely, around plus or minus 8. Softmax of such scores puts almost all weight on one word, and its gradients become tiny.
3. Dividing by the square root of d brings the spread back to about 1.

In the code, 2000 random pairs of length 64: the spread of plain dot products is **7.9**; scaled, **0.99**.

## Walkthrough with numbers

### Queries, keys and values

- Q: I **2, 0**; love **0, 4**; tea **2, 2**
- K: I **0, 2**; love **4, 0**; tea **2, 2**
- V: I **0.5, 0.5**; love **1, 1**; tea **1, 1**

### Scores, Q K^T

Row by row, one row per asking word, one column per answering word:

- I: **0, 8, 4**
- love: **8, 0, 8**
- tea: **4, 8, 8**

Divided by the square root of 2: I: 0, 5.657, 2.828; love: 5.657, 0, 5.657; tea: 2.828, 5.657, 5.657.

### The table of shares

- I: **0.0033, 0.9411, 0.0556**. "I" attends almost entirely to "love".
- love: **0.4991, 0.0017, 0.4991**. Split between "I" and "tea".
- tea: **0.0287, 0.4856, 0.4856**.

Each row adds to **1**.

### Outputs

- I: **0.9984, 0.9984**
- love: **0.7504, 0.7504**
- tea: **0.9856, 0.9856**

By hand, I's first number: 0.0033 times 0.5 + 0.9411 times 1 + 0.0556 times 1 = **0.9984**.

## The code

```python
def softmax(m):
    e = np.exp(m - m.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)
```

```python
Q, K, V = X @ WQ, X @ WK, X @ WV
A = softmax(Q @ K.T / math.sqrt(2))
O = A @ V
```

In PyTorch: `torch.nn.functional.scaled_dot_product_attention(q, k, v)`. In Keras: `layers.MultiHeadAttention(num_heads=1, key_dim=2)`.

## What the sighted picture shows

A square grid with the same words along the top and down the side, each cell shaded by the share: a heat map of who listens to whom. Rows are the askers, columns the answerers.

## When it goes wrong

- **Cost grows with the square** of the sentence length: 1000 words make a million scores.
- **No order.** Self-attention by itself ignores word positions. See [Position information](03-position-information.md).
- **Forgetting the scale** makes softmax too sharp.

## The most important line

```python
A = softmax(Ss)
```

Every word's questions, turned into shares that add up to 1.

## Mental model to keep

### As a picture

A meeting where every person asks a question to the whole room. Each person holds up a card saying what they know about. The asker listens most to those whose cards match the question, and leaves with a blend of their answers.

### As a rule, without a picture

Q, K, V from three tables. Scores = Q K^T / square root of d. Softmax per row. Output = shares times V.

## If you get confused, explore it by touch

Write the three words on cards. For each word, share out 100 beads among all three cards in proportion to how well they match its question. Each word ends with a pile of beads from everyone.

## Check yourself

1. Two scores, 2 and 0. What share goes to the first?
2. Scores of 4 with d = 4: after scaling?
3. Why does self-attention ignore word order by itself?

### Answers

1. 0.881.
2. 2.
3. It compares every word with every word; shuffling the words shuffles the table the same way.

## Try next

- [Multi-head, masked and cross-attention](02-multi-head-masked-and-cross-attention.md)
