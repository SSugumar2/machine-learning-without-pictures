# Subword tokenization

- **Category**: Transformers and language models
- **Graphs used**: none. Words are given as lists of pieces.
- **Prerequisites**: [Preparing text](../11-text-and-topics/01-preparing-text.md)
- **Code file**: [05-subword-tokenization.py](../code/18-transformers-and-language-models/05-subword-tokenization.py)

## The idea in plain words

Language models do not read whole words or single letters. They read **subwords**: common words stay whole, rare words are split into common pieces. Every word can be written, and the vocabulary stays a manageable size.

Three common methods:

- **Byte-pair encoding**, BPE: start from characters and repeatedly merge the most frequent neighbouring pair. Used by GPT-2. Covered step by step in [Preparing text](../11-text-and-topics/01-preparing-text.md).
- **WordPiece:** similar, but splits a word into the longest pieces found in the vocabulary, marking pieces inside a word with **##**. Used by BERT.
- **SentencePiece:** works on raw text including spaces, marking a word start with a special symbol, written here as an underscore. Its **unigram** mode chooses the split with the highest total chance. Used by T5.

## The example we will use

A small WordPiece vocabulary: **un, ##aff, ##able, play, ##ing, ##ed, a, ##b, ##l, ##e, f, ##f, u, ##n**.

Unigram chances for pieces of "playing": **_play 0.05, ing 0.04, _pl 0.01, ay 0.02, _playing 0.001**.

## The equation, piece by piece

WordPiece, greedy longest match:

```
start at the beginning of the word
take the longest piece in the vocabulary that matches here (with ## if not at the start)
move past it and repeat; if nothing matches, the word is [UNK]
```

Unigram:

```
score of a split = product of its pieces' chances
choose the split with the highest score
```

## The derivation

Why the unigram method prefers fewer, common pieces: every piece multiplies the score by a chance below 1, so a split into many pieces needs each of them to be very common to win. Splits that match frequent pieces win.

## Walkthrough with numbers

### WordPiece

- unaffable: **un, ##aff, ##able**
- playing: **play, ##ing**
- played: **play, ##ed**
- xyz: **[UNK]**: no piece in this small vocabulary matches "x".
- unable: **un, ##able**

### SentencePiece

"I like tea" becomes **_I, _like, _tea**: the underscore marks where a space was, so the original text can be rebuilt exactly.

### Unigram scores for "playing"

- _play ing: 0.05 times 0.04 = **0.002**
- _pl ay ing: **0.000008**
- _playing: **0.001**

Best: **_play ing**. Even the whole word loses, because it is rare in this made-up table.

### Vocabulary sizes

BERT uses about 30522 pieces, GPT-2 50257 and T5 32000.

## The code

```python
def wordpiece(word):
    out, start = [], 0
    while start < len(word):
        end = len(word)
        piece = None
        while end > start:
            cand = word[start:end] if start == 0 else "##" + word[start:end]
            if cand in VOCAB:
                piece = cand
                break
            end -= 1
        if piece is None:
            return ["[UNK]"]
        out.append(piece)
        start = end
    return out
```

The package tokenizers from Hugging Face trains and runs BPE, WordPiece and unigram tokenizers; `transformers.AutoTokenizer.from_pretrained("bert-base-uncased")` loads BERT's. The package sentencepiece is Google's own. Not run here.

## What the sighted picture shows

A sentence with coloured boxes around each piece: most words in one box, rare words split into two or three boxes, with "##" on the inner pieces.

## When it goes wrong

- **Counting length.** Models limit tokens, not words. One word can be several tokens.
- **Different tokenizers are not interchangeable.** A model only works with its own.
- **Languages with few training examples** are split into many tiny pieces, which is costly and less accurate.
- **Numbers** are often split oddly, which makes arithmetic hard for models.

## The most important line

```python
cand = word[start:end] if start == 0 else "##" + word[start:end]
```

Look for the longest known piece; mark inner pieces with ##.

## Mental model to keep

### As a picture

A box of building bricks where common shapes come ready-made and rare shapes must be built from smaller bricks. Every shape can be built, but common ones take one brick.

### As a rule, without a picture

Subwords: common words whole, rare words in pieces. BPE merges frequent pairs. WordPiece takes the longest match, ## for inner pieces. SentencePiece marks spaces, unigram picks the most likely split.

## If you get confused, explore it by touch

Write "unaffable" on a strip of paper. With scissors, cut off the longest piece from the start that is on your list, then the longest from what is left, and so on.

## Check yourself

1. How does this WordPiece vocabulary split "unable"?
2. Which is better in the unigram table: _play ing, or _playing?
3. Why do models use subwords instead of whole words?

### Answers

1. un, ##able.
2. _play ing, with 0.002 against 0.001.
3. Any word can be written from pieces, while the vocabulary stays small.

## Try next

- [BERT](06-bert.md)
