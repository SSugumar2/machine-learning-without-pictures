# BERT

- **Category**: Transformers and language models
- **Graphs used**: none.
- **Prerequisites**: [The full transformer](04-the-full-transformer.md), [Subword tokenization](05-subword-tokenization.md)
- **Code file**: [06-bert.py](../code/18-transformers-and-language-models/06-bert.py)

## The idea in plain words

**BERT**, bidirectional encoder representations from transformers, is a stack of transformer encoder blocks, pretrained on huge amounts of text, then **fine-tuned** for a specific task with little data.

It is pretrained with two games:

- **Masked language model:** hide 15 percent of the tokens and predict them from the words on **both** sides.
- **Next sentence prediction:** given two sentences, is the second the real next one, or a random one? Later models found this game less useful and dropped it.

Every input starts with a special **[CLS]** token. Its final vector summarises the input and is fed to a small classifier when fine-tuning for tasks such as sentiment.

## The example we will use

A text of 1000 tokens to mask, and a masked word whose possible answers have chances **tea 0.6, coffee 0.3, milk 0.1**.

## The equation, piece by piece

The masking recipe, for the 15 percent of tokens chosen:

```
80 percent: replace with [MASK]
10 percent: replace with a random word
10 percent: leave unchanged
```

The loss is the cross-entropy over the chosen tokens only.

## The derivation

Why not always use [MASK]: at fine-tuning and use time, the input never contains [MASK]. If the model only learned to fill in [MASK] tokens, it would not learn good vectors for ordinary words. The random and unchanged cases force it to keep a good representation of every token, since any one might be tested.

## Walkthrough with numbers

### Masking 1000 tokens

With a fixed random seed: **160** tokens chosen, of which **124** became [MASK], **14** random words and **22** unchanged. The expected numbers are 150, 120, 15 and 15.

### The masked word loss

- If the answer is tea: -ln 0.6 = **0.5108**
- If it is milk: -ln 0.1 = **2.3026**

### Fine-tuning

A classifier from the 768-number [CLS] vector to 2 classes has **1538** parameters: a share of **0.000014** of BERT-base's 109482240. Fine-tuning trains these and, usually, all of BERT's weights too, with a small learning rate.

## The code

```python
chosen = [i for i in range(N) if rng.random() < 0.15]
kinds = [rng.random() for _ in chosen]
mask = sum(k < 0.8 for k in kinds)
```

 With Hugging Face transformers: `AutoModelForMaskedLM.from_pretrained("bert-base-uncased")` for masked words, and `AutoModelForSequenceClassification.from_pretrained("bert-base-uncased", num_labels=2)` for fine-tuning. Not run here.

## What the sighted picture shows

A sentence with some words replaced by [MASK] boxes, feeding into a tall stack of encoder blocks, with arrows from the top of each [MASK] position to a list of guessed words.

## When it goes wrong

- **Generation.** BERT reads both directions, so it cannot generate text left to right.
- **Long documents.** Limited to 512 tokens.
- **Fine-tuning with a large rate** destroys the pretrained knowledge.

## The most important line

```python
chosen = [i for i in range(N) if rng.random() < 0.15]
```

Fifteen percent chosen; of those, most hidden, some swapped, some left as they were.

## Mental model to keep

### As a picture

A fill-in-the-blanks exercise done millions of times. To fill a blank, you must understand the whole sentence around it, on both sides. After enough practice, you understand language well enough to learn a new task from a few examples.

### As a rule, without a picture

Encoder stack. Pretrain: mask 15 percent (80 mask, 10 random, 10 same), predict them; next sentence prediction. Fine-tune: [CLS] vector into a small classifier, small learning rate.

## If you get confused, explore it by touch

Write a sentence on cards, one word each. Turn one card face down and guess it by feeling the cards on both sides of it.

## Check yourself

1. How many tokens are chosen for masking in a 200-token text?
2. The right word had a chance of 0.5. What is the loss?
3. Why can BERT not write text left to right?

### Answers

1. 30.
2. 0.693.
3. It was trained to use words on both sides, so it has no way to predict only from the left.

## Try next

- [GPT-2 and text generation](07-gpt-2-and-text-generation.md)
