# Tagging words

- **Category**: Text and topics
- **Graphs used**: none. Tables of chances are given row by row.
- **Prerequisites**: [Probability by counting people](../00-foundations/16-probability-by-counting.md), [Preparing text](01-preparing-text.md)
- **Code file**: [03-tagging-words.py](../code/11-text-and-topics/03-tagging-words.py)

## The idea in plain words

Tagging gives every word a label.

- **Part of speech:** noun, verb, adjective. "fish" can be a noun or a verb, depending on the sentence.
- **Named entities:** people, places, organisations, written with **BIO** tags: B for the beginning of a name, I for inside it, O for outside any name.
- **Word sense:** which meaning of a word is meant. "bank" as money or as a river side.

A classic tagger is the **hidden Markov model**, HMM. The tags are hidden; the words are seen. It knows two kinds of chances:

- **transition:** the chance of one tag following another
- **emission:** the chance of a tag producing a word

The **Viterbi algorithm** finds the most likely sequence of tags without trying them all.

For word sense, the **Lesk** method picks the sense whose dictionary definition shares the most words with the sentence.

## The example we will use

The sentence: "they can fish". Two tags: N for noun, and V for verb.

- Start chances: N **0.7**, V **0.3**.
- Transitions: after N, N 0.3 and V 0.7. After V, N 0.8 and V 0.2.
- Emissions:
  - N produces they 0.4, fish 0.4, can 0.2.
  - V produces they 0, fish 0.5, can 0.5.

## The equation, piece by piece

```
chance of a tag sequence = start(t1) * emit(t1, w1) * product over i of trans(t_(i-1), t_i) * emit(t_i, w_i)
```

### Viterbi

```
best(1, t) = start(t) * emit(t, w1)
best(i, t) = max over previous tags p of best(i - 1, p) * trans(p, t)  *  emit(t, w_i)
```

Keep a note of which p gave the max. At the end, take the best last tag and follow the notes back.

## The derivation

Why Viterbi is right, and fast:

1. The best sequence that ends in tag t at word i must reach i - 1 through some tag p.
2. Its first i - 1 tags must themselves be the best sequence ending in p. If a better one existed, swapping it in would improve the whole.
3. So at each word, for each tag, only one candidate needs to be kept.
4. With W words and T tags, that is W times T times T steps, instead of T^W sequences.

For 10 words and 40 tags: **16000** steps against **10^16** sequences.

## Walkthrough with numbers

### Word 1, "they"

- N: 0.7 times 0.4 = **0.28**
- V: 0.3 times 0 = **0**

### Word 2, "can"

- N: best previous is N: 0.28 times 0.3 times 0.2 = **0.0168**
- V: best previous is N: 0.28 times 0.7 times 0.5 = **0.098**

### Word 3, "fish"

- N: best previous is V: 0.098 times 0.8 times 0.4 = **0.0314**
- V: from N, 0.0168 times 0.7 times 0.5 = **0.0059**; from V, 0.098 times 0.2 times 0.5 = **0.0098**. Best: **0.0098**.

### Reading back

The best last tag is **N**, with 0.0314. Its note says V came before; V's note says N. The tags: **N, V, N**: "they" noun, "can" verb, "fish" noun. Trying all 8 sequences by brute force finds the same, with 0.0314.

### Named entities

"Asha works in New Delhi for Mango Labs", with the tags B-PER, O, O, B-LOC, I-LOC, O, B-ORG, I-ORG.

Reading them: **Asha** is a person, **New Delhi** a location, **Mango Labs** an organisation. The I tag joins a word to the name before it.

### Lesk for "bank"

"we sat on the bank of the river and watched the water"

- Money sense: "an institution where people keep money and take loans". Shared words, ignoring stop words: **0**.
- River sense: "the sloping land beside a river or lake". Shared: "river", **1**.

Lesk chooses the river sense.

## The code

```python
def viterbi(words):
    best = [{t: (START[t] * EMIT[t][words[0]], None) for t in TAGS}]
    for w in words[1:]:
        row = {}
        for t in TAGS:
            prev = max(TAGS, key=lambda p: best[-1][p][0] * TRANS[p][t])
            row[t] = (best[-1][prev][0] * TRANS[prev][t] * EMIT[t][w], prev)
        best.append(row)
    last = max(TAGS, key=lambda t: best[-1][t][0])
    path = [last]
    for row in reversed(best[1:]):
        path.append(row[path[-1]][1])
    return list(reversed(path)), best
```

Real taggers today are mostly neural networks, such as those in the packages spaCy and NLTK. HMM taggers can be built with the package hmmlearn. None are used here.

## What the sighted picture shows

A grid called a trellis: words along the top, tags down the side, a circle for each word and tag, and arrows between columns. The best path is drawn as a thick line through one circle per column.

## When it goes wrong

- **Unknown words.** Their emission chance is 0 for every tag. Real taggers use word endings and capital letters as clues.
- **Long-range clues.** An HMM only looks one tag back.
- **Lesk with short definitions** often finds no overlap at all.
- **Nested entities**, such as a place inside an organisation's name, do not fit BIO tags.

## The most important line

```python
prev = max(TAGS, key=lambda p: best[-1][p][0] * TRANS[p][t])
```

Keep only the best way into each tag, and the search stays small.

## Mental model to keep

### As a picture

A traveller crossing a chain of rivers, with several bridges over each. At every river, for every bridge, she only remembers the cheapest route that reached it. At the last river she picks the best bridge and retraces her notes back to the start.

### As a rule, without a picture

HMM: start, transition and emission chances. Viterbi: best score into each tag at each word, with a note of where it came from; trace back at the end. BIO: B starts a name, I continues it. Lesk: most shared words with the definition.

## If you get confused, explore it by touch

Lay out a grid of cards: three columns for the words and two rows for N and V. On each card, write the best score and an arrow to the card it came from. At the end, follow the arrows back with your finger.

## Check yourself

1. Start chance 0.7 and emission 0.4. What is the score of the first word?
2. That score, times a transition of 0.7 and an emission of 0.5?
3. Why does Viterbi keep only one path into each tag?

### Answers

1. 0.28.
2. 0.098.
3. Any longer best path must contain the best path into that tag, so the others can never win.

## Try next

- [Sentiment and emotion scoring](04-sentiment-and-emotion-scoring.md)
