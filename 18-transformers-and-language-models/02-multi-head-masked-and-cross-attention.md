# Multi-head, masked and cross-attention

- **Category**: Transformers and language models
- **Graphs used**: none. Tables are given row by row.
- **Prerequisites**: [Self-attention](01-self-attention.md)
- **Code file**: [02-multi-head-masked-and-cross-attention.py](../code/18-transformers-and-language-models/02-multi-head-masked-and-cross-attention.py)

## The idea in plain words

Three variations of self-attention:

- **Multi-head:** run several attentions side by side, each with its own query, key and value tables. Each head can ask a different kind of question, for example one about grammar and one about meaning. Their outputs are joined and mixed by an output table.
- **Masked**, also called causal: a word may only look at itself and earlier words. Used when generating text, so a word cannot peek at the future.
- **Cross-attention:** the queries come from one sequence, the keys and values from another. In translation, each output word asks questions of the input sentence.

## The example we will use

The three words from [Self-attention](01-self-attention.md): I, love, tea. Head 1 uses the same tables as before. Head 2 has its own:

- WQ2: 1, 1; 0, 0; 0, 0; 1, -1
- WK2: 1, 0; 1, 0; 0, 1; 0, 1
- WV2: the last two columns of the identity, times 0.5

For cross-attention, two encoder words: **2, 0, 0, 0** and **0, 0, 0, 2**.

## The equation, piece by piece

```
head_i = attention(X WQ_i, X WK_i, X WV_i)
multi-head = [head_1, head_2, ...] WO
mask: set the score to minus infinity wherever a word would look ahead
cross: attention(decoder WQ, encoder WK, encoder WV)
```

## The derivation

Why minus infinity works as a mask: e to the minus infinity is 0, so softmax gives those words a share of exactly 0, and the remaining shares still add to 1.

Why heads are cheap: with a model size of 512 and 8 heads, each head works in 512 / 8 = 64 dimensions. Together they cost about the same as one big head.

## Walkthrough with numbers

### Two heads, shares of "I"

- Head 1: **0.0033, 0.9411, 0.0556**
- Head 2: **0.1084, 0.4458, 0.4458**

The second head spreads its attention much more. Joined, the outputs form a table of **3 by 4**: 2 numbers from each head. With an identity output table, "I" becomes **0.9984, 0.9984, 0.2771, 0.6687**.

### The causal mask

Which words each word may see, row by row: I: 1, 0, 0; love: 1, 1, 0; tea: 1, 1, 1.

The masked shares:

- I: **1, 0, 0**. Only itself.
- love: **0.9965, 0.0035, 0**
- tea: **0.0287, 0.4856, 0.4856**. Unchanged: tea is last and could see everything anyway.

### Cross-attention

Three decoder words asking two encoder words:

- I: **0.0558, 0.9442**
- love: **0.9965, 0.0035**
- tea: **0.5, 0.5**

### Size

Multi-head attention with model size 512, counting the query, key, value and output tables with biases: **1050624** parameters. With 8 heads, each head has **64** dimensions.

## The code

```python
import math


def attend(Q, K, V, mask=None):
    S = Q @ K.T / math.sqrt(Q.shape[1])
    if mask is not None:
        S = np.where(mask, S, -np.inf)
    A = softmax(S)
    return A, A @ V
```

In PyTorch: `nn.MultiheadAttention(embed_dim=512, num_heads=8)`, with `attn_mask` for causal masking. In Keras: `layers.MultiHeadAttention(num_heads=8, key_dim=64)`, with `use_causal_mask=True` when called.

## What the sighted picture shows

Several heat maps side by side, one per head, each with a different pattern. A causal mask shows as a triangle: the upper right half of the grid is blank.

## When it goes wrong

- **Forgetting the mask** when training a generator: it learns to copy the next word.
- **Padding** also needs a mask, so real words do not attend to filler.
- **Heads that all learn the same thing** waste capacity.

## The most important line

```python
S = np.where(mask, S, -np.inf)
```

A score of minus infinity becomes a share of exactly zero.

## Mental model to keep

### As a picture

A panel of interviewers, each asking the room a different kind of question, then pooling their notes. In a masked interview, each person may only question those who spoke before them. In cross-attention, the interviewers sit in one room and question the people in another.

### As a rule, without a picture

Multi-head: several attentions with smaller tables, joined, then mixed. Mask: minus infinity for forbidden positions. Cross: queries from one sequence, keys and values from the other.

## If you get confused, explore it by touch

Draw a 3 by 3 grid. Cover the cells above the diagonal with paper. The uncovered cells show which earlier words each word may look at.

## Check yourself

1. Model size 768 with 12 heads. Size per head?
2. Parameters of multi-head attention at size 768?
3. Why is the causal mask needed when training a text generator?

### Answers

1. 64.
2. 4 times (768 times 768 + 768) = 2362368.
3. Otherwise each word could see the next word, the one it is meant to predict.

## Try next

- [Position information](03-position-information.md)
