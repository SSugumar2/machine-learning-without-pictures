# Encoder-decoder

- **Category**: Recurrent networks and sequences
- **Graphs used**: none. Next-word chances are given as small tables.
- **Prerequisites**: [LSTM](03-lstm.md), [Categorical cross-entropy](../03-loss-and-cost-functions/06-categorical-cross-entropy.md)
- **Code file**: [06-encoder-decoder.py](../code/17-recurrent-networks-and-sequences/06-encoder-decoder.py)

## The idea in plain words

Translation turns a sentence of one length into a sentence of another length. An **encoder-decoder**, also called sequence to sequence, does this in two parts:

- The **encoder** reads the whole input and summarises it in its final memory.
- The **decoder** starts from that memory and writes the output one word at a time, each word fed back in to help choose the next, until it writes an end mark.

Training uses **teacher forcing**: the decoder is given the **true** previous word, not its own guess. At use time, it must use its own guesses.

To choose the output words, **greedy search** takes the most likely word at each step. **Beam search** keeps several of the best partial sentences at once.

## The example we will use

A decoder's next-word chances, written as tables:

- First word: **the 0.5, a 0.4, end 0.1**
- After "the": **cat 0.4, dog 0.3, end 0.3**
- After "a": **cat 0.9, dog 0.05, end 0.05**

## The equation, piece by piece

```
chance of a sentence = product of each word's chance given the words before
score = sum of the log chances
```

Beam search with width B:

```
keep the B best partial sentences
extend each by every word, score them, and keep the best B again
```

## The derivation

Why greedy can miss the best sentence: the best first word is not always the start of the best whole sentence. A first word with a slightly lower chance may lead to a much more likely next word. Beam search keeps such options alive.

## Walkthrough with numbers

### Greedy

Pick "the", 0.5, then "cat", 0.4: "the cat", with chance **0.2**.

### Beam, width 2

Keep "the" and "a". Extend both:

- "a cat": 0.4 times 0.9 = **0.36**
- "the cat": **0.2**
- the others are lower.

Beam search finds **"a cat"**, almost twice as likely as greedy's answer.

### Log chances

ln 0.4 + ln 0.9 = **-1.0217** = ln 0.36. Adding logs avoids tiny products.

### Longer is penalised

Every extra word multiplies by a chance below 1, so short outputs are favoured. Dividing the log score by the length helps: "a cat" averages **-0.5108**; stopping at once with "end" scores **-2.3026**.

### Teacher forcing

The true answer is "a cat". The training loss is -ln P(a) - ln P(cat | a) = **1.0217**, computed with the true "a" given to the decoder at step 2, whatever it would have guessed.

## The code

```python
def score(seq):
    p = STEP1[seq[0]]
    if len(seq) > 1:
        p *= STEP2[seq[0]][seq[1]]
    return p
```

In Keras, an encoder-decoder is built with the Functional style, passing the encoder's final states as the decoder's `initial_state`. In PyTorch, two `nn.LSTM` modules, with the encoder's `(h, c)` passed to the decoder. Not run here.

## What the sighted picture shows

Two rows of boxes: the encoder reading the source words left to right, and its last box connected by an arrow to the first box of the decoder row, which writes the target words, each fed up into the next box.

## When it goes wrong

- **The bottleneck.** One fixed-size memory must hold the whole input; long sentences lose detail. Attention fixes this.
- **Exposure bias.** Teacher forcing never lets the decoder practise recovering from its own mistakes.
- **Beam width.** Too wide is slow and can favour dull, short outputs.

## The most important line

```python
best2 = sorted(cands, key=lambda s: -score(s))[:2]
```

Keep the two best partial sentences, not just the one best word.

## Mental model to keep

### As a picture

A listener hears a whole sentence in one language, then turns around and speaks it in another, word by word. Greedy speaks the first word that comes to mind; beam search quietly tries a couple of openings and keeps the one that leads to the most natural sentence.

### As a rule, without a picture

Encoder reads, decoder writes. Training: teacher forcing with the true previous word. Decoding: greedy, or beam search keeping the B best; add log chances; normalise by length.

## If you get confused, explore it by touch

Draw a small tree of paths on paper with chances on each branch. Multiply along each path from the root to a leaf and compare the totals with the path you get by always taking the biggest branch.

## Check yourself

1. First word chance 0.6, second 0.5. Sentence chance?
2. First 0.3, second 0.9?
3. Why does beam search help?

### Answers

1. 0.3.
2. 0.27.
3. It keeps several partial sentences, so a weaker first word that leads to a strong continuation is not lost.

## Try next

- [Attention on RNNs](07-attention-on-rnns.md)
