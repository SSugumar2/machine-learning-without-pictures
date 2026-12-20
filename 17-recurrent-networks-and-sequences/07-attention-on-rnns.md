# Attention on RNNs

- **Category**: Recurrent networks and sequences
- **Graphs used**: none. Vectors are given as short lists.
- **Prerequisites**: [Encoder-decoder](06-encoder-decoder.md), [Output activations](../13-neural-network-basics/05-output-activations.md)
- **Code file**: [07-attention-on-rnns.py](../code/17-recurrent-networks-and-sequences/07-attention-on-rnns.py)

## The idea in plain words

The encoder-decoder squeezes the whole input into one final memory. **Attention** removes that bottleneck: at each output step, the decoder looks back at **all** the encoder's memories and takes a weighted mix of them, focusing on the input words that matter now.

Three steps:

1. **Score:** how relevant is each encoder memory to the decoder's current state?
2. **Weights:** turn the scores into shares that add to 1, with softmax.
3. **Context:** the weighted average of the encoder memories.

Two classic scoring rules:

- **Additive**, from Bahdanau: a small network, v times tanh(W1 h + W2 s).
- **Multiplicative**, from Luong: a dot product, h dot s, or a "general" form, h dot W s.

## The example we will use

Encoder memories for three input words:

- h1: **1, 0**
- h2: **0.5, 0.5**
- h3: **0, 1**

The decoder's current state s: **0.8, 0.2**.

## The equation, piece by piece

```
dot:      score_i = h_i . s
general:  score_i = h_i . (W s)
additive: score_i = v . tanh(W1 h_i + W2 s)
weights = softmax(scores)
context = sum of weights_i * h_i
```

## The derivation

Why softmax: the weights should be positive and add to 1, so the context is an average of the memories. Softmax makes larger scores get exponentially more weight, and its gradient flows to every score, so the network can learn where to look.

## Walkthrough with numbers

### Dot scores

h1 dot s = **0.8**, h2 dot s = **0.5**, h3 dot s = **0.2**.

### Weights

softmax: **0.4368, 0.3236 and 0.2397**. They add to **1**.

### Context

0.4368 times (1, 0) + 0.3236 times (0.5, 0.5) + 0.2397 times (0, 1) = **0.5985, 0.4015**. Closest to h1, which the decoder most resembles.

### General scores

With W, rows 1, 0.5 and 0, 2: **0.9, 0.65 and 0.4**.

### Additive scores

With W1 = 0.5 times the identity, W2 = the identity, and v = (1, -1): **0.6643, 0.3599 and 0.0597**. Weights **0.4379, 0.3229 and 0.2392**, and context **0.5993, 0.4007**: nearly the same as the dot version here.

## The code

```python
dot = H @ s
w_dot = softmax(dot)
context = w_dot @ H
```

In Keras: `layers.Attention()` for dot attention and `layers.AdditiveAttention()`. In PyTorch, write the three lines above, or use `nn.MultiheadAttention`, the transformer version.

## What the sighted picture shows

A grid called an attention map: output words down the side, input words along the top, each cell shaded by the weight. In translation, the bright cells form a rough diagonal, bending where the two languages order words differently.

## When it goes wrong

- **Cost.** Every output step looks at every input step: length times length.
- **Attention weights are not explanations.** They show where the model looked, not always why it decided.
- **Still sequential** underneath, because of the RNN. Transformers keep the attention and drop the RNN.

## The most important line

```python
w_dot = softmax(dot)
```

Turn relevance scores into shares of attention that add up to 1.

## Mental model to keep

### As a picture

A translator with the original page open beside her. For each word she writes, she glances back over the original, spending most of her attention on the one or two words that matter right now.

### As a rule, without a picture

Score each encoder memory against the decoder state. Softmax to weights. Context = weighted average. Dot or general: multiplicative. A tiny network with tanh: additive.

## If you get confused, explore it by touch

Put three cups in a row, each with some beads for the scores. Pour the beads into a jug and share them out again in proportion, so the total is one jugful: those are the weights.

## Check yourself

1. Two scores are both 0. What are the weights?
2. Weights 0.5 and 0.5 on memories 2 and 4 (single numbers). Context?
3. What problem did attention solve?

### Answers

1. 0.5 each.
2. 3.
3. The single fixed-size memory between encoder and decoder.

## Try next

- [Self-attention](../18-transformers-and-language-models/01-self-attention.md)
