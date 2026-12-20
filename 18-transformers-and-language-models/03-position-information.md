# Position information

- **Category**: Transformers and language models
- **Graphs used**: waves, given by their values at a few positions.
- **Prerequisites**: [Self-attention](01-self-attention.md), [Functions and their shapes](../00-foundations/05-functions-and-their-shapes.md)
- **Code file**: [03-position-information.py](../code/18-transformers-and-language-models/03-position-information.py)

## The idea in plain words

Self-attention treats a sentence as a bag of words: "dog bites man" and "man bites dog" look the same. Transformers add **position information** to each word:

- **Sine and cosine:** add a fixed pattern of waves of different lengths, one pattern per position.
- **Learned:** a table with one learned vector per position, like an embedding.
- **Relative:** add a bias to each attention score depending only on how far apart the two words are.
- **Rotary**, RoPE: rotate each query and key by an angle proportional to its position. Their dot product then depends only on the distance between them.

## The example we will use

A position code of 4 numbers, positions 0 to 3. For rotary, a query **1, 0.5** and a key **0.3, -0.8**, with an angle of 0.5 per position.

## The equation, piece by piece

```
PE(pos, 2i)     = sin(pos / 10000^(2i / d))
PE(pos, 2i + 1) = cos(pos / 10000^(2i / d))
```

Rotary, for a pair of numbers (a, b) at position p with angle theta:

```
(a, b) becomes (a cos(p theta) - b sin(p theta),  a sin(p theta) + b cos(p theta))
```

## The derivation

Why rotary depends only on the distance:

1. Rotating a vector by angle alpha and another by angle beta, then taking their dot product, gives the same as rotating only the second by beta - alpha.
2. So rotating the query by p times theta and the key by q times theta gives a dot product that depends on (q - p) times theta.
3. Only the distance between the words matters.

The same idea shows in sine-cosine codes: moving k positions ahead is a rotation of each sine-cosine pair.

## Walkthrough with numbers

### Sine-cosine codes, d = 4

- Position 0: **0, 1, 0, 1**
- Position 1: **0.8415, 0.5403, 0.01, 1**
- Position 2: **0.9093, -0.4161, 0.02, 0.9998**
- Position 3: **0.1411, -0.99, 0.03, 0.9996**

The first pair changes quickly, with a wavelength of **6.283** positions; the second pair slowly, with **628.3**. Together they give each position a unique pattern, like the hands of a clock.

### Shifting is rotating

Take position 1's first pair, 0.8415 and 0.5403, and turn it by the angle of 2 steps, using a rotation table that is the same for every position. The result is **0.1411, -0.99**: exactly position 3's first pair. Moving forward by k positions is a rotation that depends only on k.

### Rotary

Dot products of the rotated query and key:

- query at 5, key at 2: **-0.9547**
- query at 8, key at 5: **-0.9547**. Same distance, same value.
- query at 2, key at 5: **0.9405**. Different direction, different value.

### Learned and relative

- A learned table for 512 positions with 768 numbers: **393216** parameters.
- A relative bias for distances -2 to 2: **-1, -0.5, 0, -0.5, -1**, so nearby words get slightly more attention.

## The code

```python
import math


def sinusoid(pos):
    out = []
    for i in range(D // 2):
        w = 1 / 10000 ** (2 * i / D)
        out += [math.sin(pos * w), math.cos(pos * w)]
    return out


def rope(v, pos, theta=0.5):
    a = pos * theta
    return np.array([v[0] * math.cos(a) - v[1] * math.sin(a), v[0] * math.sin(a) + v[1] * math.cos(a)])
```

In Keras, add `layers.Embedding(max_len, d)` of positions to the word embeddings. In PyTorch, a learned `nn.Embedding(512, 768)` or a sine-cosine table registered as a buffer. Rotary is built into many language model libraries.

## What the sighted picture shows

A heat map with positions down the side and code numbers across. The left columns flicker quickly between light and dark down the rows; columns further right change more and more slowly, like a row of clocks with ever slower hands.

## When it goes wrong

- **Learned positions** cannot handle sentences longer than the table.
- **Adding** position codes to word vectors mixes them; models learn to cope.
- **Long contexts** can need adjustments to rotary angles.

## The most important line

```python
return np.array([v[0] * math.cos(a) - v[1] * math.sin(a), v[0] * math.sin(a) + v[1] * math.cos(a)])
```

Turn the arrow by an angle set by its position.

## Mental model to keep

### As a picture

Each word wears a badge showing the time on several clocks: a fast clock, a slower clock, a very slow clock. Together the clocks give a unique time to every position. Rotary turns each word's arrow by its position, so two arrows' angle depends only on how far apart they stand.

### As a rule, without a picture

Without positions, attention ignores order. Sine-cosine: fixed waves. Learned: a table. Relative: a bias by distance. Rotary: rotate q and k by position; the dot product depends on distance.

## If you get confused, explore it by touch

Hold two clock hands, both starting at twelve. Turn one by two hours and the other by five hours: the angle between them is three hours. Turn them by five and eight hours instead: still three hours apart.

## Check yourself

1. What is the first code number at position 0?
2. And the second?
3. Why does a transformer need position information?

### Answers

1. sin(0) = 0.
2. cos(0) = 1.
3. Self-attention alone treats the words as an unordered set.

## Try next

- [The full transformer](04-the-full-transformer.md)
