# The full transformer

- **Category**: Transformers and language models
- **Graphs used**: none.
- **Prerequisites**: [Multi-head, masked and cross-attention](02-multi-head-masked-and-cross-attention.md), [Normalisation layers](../15-training-deep-networks-well/03-normalisation-layers.md), [Skip connections](../15-training-deep-networks-well/06-skip-connections.md)
- **Code file**: [04-the-full-transformer.py](../code/18-transformers-and-language-models/04-the-full-transformer.py)

## The idea in plain words

A transformer is a stack of identical **blocks**. Each encoder block has two parts, each wrapped the same way:

1. **Multi-head self-attention:** words exchange information.
2. **Feed-forward network:** each word, on its own, passes through two dense layers, usually 4 times wider in the middle.

Around each part: a **residual** connection adds the part's input to its output, and **layer normalisation** keeps the values steady.

A **decoder** block adds a third part between them: **cross-attention** to the encoder's output, and its self-attention is masked.

- Encoder only: **BERT**, for understanding text.
- Decoder only: **GPT**, for generating text.
- Encoder and decoder: the original transformer and **T5**, for translation and other text-to-text tasks.

## The example we will use

Three words with vectors of 4 numbers, as in [Self-attention](01-self-attention.md), one encoder block with random weights, a feed-forward hidden size of 8.

Then the real sizes of BERT-base and GPT-2 small.

## The equation, piece by piece

```
h1  = LayerNorm(x + MultiHeadAttention(x))
out = LayerNorm(h1 + FeedForward(h1))
FeedForward(h) = ReLU(h W1 + b1) W2 + b2
```

This is the original "post-norm" order. Many newer models normalise before each part instead, "pre-norm", which trains more stably when deep.

Parameters of one block with model size d and feed-forward size f:

```
attention:    4 (d d + d)
feed-forward: d f + f + f d + d
two norms:    2 * 2d
```

## The derivation

Why both parts are needed: attention mixes information **between** words but is only a weighted average, so it adds little computation per word. The feed-forward network adds per-word computation, with a non-linearity. Stacking both, many times, lets the model build up complex features.

## Walkthrough with numbers

### Shapes through one block

- Input: **3 by 4**
- Attention output: **3 by 4**
- After the first norm: **3 by 4**
- Feed-forward hidden layer: **3 by 8**
- Output: **3 by 4**

Every row after layer norm has mean **0** and spread **1**. The first word's output: **0.402, -0.989, 1.453, -0.866**.

### BERT-base

Model size 768, feed-forward 3072, 12 layers.

One block:

- attention: **2362368**
- feed-forward: **4722432**
- norms: **3072**
- total: **7087872**

The whole model:

- embeddings, for 30522 words, 512 positions, 2 segment types and a norm: **23837184**
- 12 blocks: **85054464**
- pooler: **590592**
- total: **109482240**, the "110 million" usually quoted.

### GPT-2 small

50257 words, 1024 positions, 12 blocks and a final norm, with the output layer sharing the word table: **124439808**, the "124 million".

## The code

```python
def layer_norm(x, eps=1e-5):
    return (x - x.mean(-1, keepdims=True)) / np.sqrt(x.var(-1, keepdims=True) + eps)


def layer_params(d, ff):
    attention = 4 * (d * d + d)
    feed = d * ff + ff + ff * d + d
    norms = 2 * 2 * d
    return attention, feed, norms, attention + feed + norms
```

In PyTorch: `nn.TransformerEncoderLayer(d_model=512, nhead=8, dim_feedforward=2048)` and `nn.TransformerEncoder`. In Keras, the KerasNLP library offers `TransformerEncoder` and `TransformerDecoder` layers. The package transformers from Hugging Face provides complete pretrained models.

## What the sighted picture shows

The famous diagram: a tall box on the left for the encoder and one on the right for the decoder, each a stack labelled "N times". Inside each, coloured blocks for attention, "add and norm", and feed-forward, with arrows curving around each block for the residuals, and an arrow from the encoder's top into the middle of each decoder block.

## When it goes wrong

- **Long inputs.** Attention grows with the square of the length.
- **Post-norm in very deep stacks** can be unstable; pre-norm helps.
- **Small data.** Transformers need a lot of data, or pretraining.

## The most important line

```python
h1 = layer_norm(X + att)
```

Add what the part found to what came in, then steady the scale.

## Mental model to keep

### As a picture

A conference repeated in many rounds. In each round, everyone first talks with everyone (attention), then each person goes off alone to think it over (feed-forward). Each round, they add their new ideas to what they already had, rather than replacing it.

### As a rule, without a picture

Block = attention + add and norm + feed-forward + add and norm. Decoder adds masked self-attention and cross-attention. Per block: 4(d^2 + d) + 2df + f + d + 4d parameters.

## If you get confused, explore it by touch

Stack identical boxes, each containing two smaller boxes: "talk" and "think". Run a string up the side of every small box to show the residual path that skips around it.

## Check yourself

1. A layer norm over 512 numbers has how many parameters?
2. A feed-forward part with d = 512 and f = 2048, weights and biases?
3. Why add the input back after each part?

### Answers

1. 1024: a scale and a shift for each number.
2. 2 times 512 times 2048 + 2048 + 512 = 2099712.
3. It keeps a direct path for information and gradients, as in skip connections.

## Try next

- [Subword tokenization](05-subword-tokenization.md)
