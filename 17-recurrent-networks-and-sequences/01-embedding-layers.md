# Embedding layers

- **Category**: Recurrent networks and sequences
- **Graphs used**: none. A table of word vectors, given row by row.
- **Prerequisites**: [Word embeddings](../11-text-and-topics/08-word-embeddings.md), [Building networks in code](../13-neural-network-basics/07-building-networks-in-code.md)
- **Code file**: [01-embedding-layers.py](../code/17-recurrent-networks-and-sequences/01-embedding-layers.py)

## The idea in plain words

A network cannot take words directly. Each word is first given a number, its position in the vocabulary. An **embedding layer** is then a table with one row per word: looking up a word's number returns its row, a short list of numbers.

The rows are **learned**, like any other weights. During training, words used in similar ways drift towards similar rows, as in [Word embeddings](../11-text-and-topics/08-word-embeddings.md), but now learned for the network's own task.

## The example we will use

A vocabulary of five words, numbered from 0: **pad, i, like, tea, coffee**. "pad" fills short sentences up to a fixed length.

A table with 3 numbers per word:

- pad: 0, 0, 0
- i: 0.2, -0.1, 0.5
- like: 0.7, 0.3, -0.2
- tea: 0.1, 0.9, 0.4
- coffee: 0.2, 0.8, 0.5

## The equation, piece by piece

```
embedding(word number n) = row n of the table
```

The same as multiplying a one-hot list, all zeros with a 1 at position n, by the table. The lookup is just much faster.

## The derivation

Why only the used rows change in training: the lookup is a one-hot times the table, so the gradient of the table is the one-hot turned around, times the gradient arriving at the output. Every row whose word was not used gets 0.

## Walkthrough with numbers

### Looking up

"i like tea" becomes the numbers **1, 2, 3**, and then the rows 0.2, -0.1, 0.5; 0.7, 0.3, -0.2; and 0.1, 0.9, 0.4. A one-hot multiplication gives the same rows.

### Similar words

The cosine similarity of tea and coffee is **0.985**; of tea and like, **0.334**. In this hand-made table, the two drinks are close.

### One update

Gradients arrive for the three looked-up rows. After one step with a rate of 0.5:

- Only rows **1, 2 and 3** changed.
- tea's row is now **0.075, 0.875, 0.375**.
- pad and coffee are unchanged.

### Size

50000 words with 300 numbers each: **15000000** parameters. A one-hot input would need 50000 numbers per word; the embedding needs 300.

## The code

```python
ids = [VOCAB.index(w) for w in ["i", "like", "tea"]]
rows = E[ids]
```

In Keras: `layers.Embedding(input_dim=5, output_dim=3, mask_zero=True)`. In PyTorch: `nn.Embedding(5, 3, padding_idx=0)`. Both can start from pretrained vectors such as GloVe.

## What the sighted picture shows

A tall table with one row per word and a few columns, with arrows from a sentence's words to their rows, which are pulled out and stacked in order.

## When it goes wrong

- **Unknown words.** They need a shared "unknown" row, or subword pieces.
- **Rare words** get few updates and stay poor.
- **Padding** should not affect the result; use masking.
- **Huge vocabularies** make the table the biggest part of a model.

## The most important line

```python
rows = E[ids]
```

A word's number picks its row; the row is what the network sees and learns.

## Mental model to keep

### As a picture

A notebook with a page for every word. Each page holds a few numbers describing that word. Reading a sentence means turning to each word's page. Training edits only the pages that were read.

### As a rule, without a picture

Word to number to row. Rows are learned weights. Only used rows get gradients. Size: vocabulary times dimension.

## If you get confused, explore it by touch

Put five numbered envelopes in a row, each holding three cards with numbers. To read "i like tea", open envelopes 1, 2 and 3 and lay their cards in order.

## Check yourself

1. How many parameters does a 10000-word, 64-number embedding have?
2. A one-hot list for word 2 in a 5-word vocabulary has its 1 at which position, counted from 0?
3. Why do only some rows change in one update?

### Answers

1. 640000.
2. Position 2.
3. Only the rows of words in the batch receive a gradient.

## Try next

- [Simple RNN](02-simple-rnn.md)
