# Preparing text

- **Category**: Text and topics
- **Graphs used**: none. Sentences are given as numbered lists of words.
- **Prerequisites**: [How to read these walkthroughs](../00-foundations/01-how-to-read-these-walkthroughs.md)
- **Code file**: [01-preparing-text.py](../code/11-text-and-topics/01-preparing-text.py)

## The idea in plain words

A model cannot read a sentence. Text must first be cut into pieces, called **tokens**, and often cleaned. The usual steps:

- **Tokenising:** cut the text into words or word pieces.
- **Lower-casing and removing punctuation.**
- **Stop words:** drop very common words such as "the" and "to", which carry little meaning on their own.
- **Stemming:** chop words to a rough root by rules: "running" becomes "run", "studies" becomes "studi".
- **Lemmatising:** turn words into their dictionary form, using a dictionary: "ran" becomes "run", "children" becomes "child".
- **n-grams:** groups of n words in a row, which keep some word order: "not good".

Modern language models use **subword tokenisers** such as byte pair encoding, BPE, which split rare words into common pieces.

## The example we will use

One sentence: "The children were running to the U.S. office, and they didn't stop!"

## The equation, piece by piece

There are no formulas, only rules. In code, a common word tokeniser is a pattern:

```
words = all runs of letters and digits, optionally followed by an apostrophe and letters
```

For BPE:

```
start with every word split into single characters, plus an end-of-word mark
repeat:
    count every pair of neighbouring pieces, weighted by how often each word appears
    merge the most common pair into one new piece
```

## The derivation

Why subwords:

1. A word-level vocabulary can never hold every word. New words, names and typing mistakes become "unknown".
2. Single characters cover everything, but make sequences very long and carry little meaning each.
3. BPE sits between: frequent words become single tokens, rare words are built from frequent pieces. "lowest" can be "low" plus "est" even if "lowest" was never seen.

## Walkthrough with numbers

### Splitting

Split on spaces, the sentence gives 12 pieces, some with punctuation stuck to them: "U.S.", "office,", "stop!".

With the word pattern and lower-casing: the, children, were, running, to, the, **u, s**, office, and, they, **didn't**, stop.

"U.S." fell apart into "u" and "s". Each tokeniser has its own blind spots.

### Stop words

With the stop words the, to, and, they, were, a and of: children, running, u, s, office, didn't, stop.

### Stemming with the Porter stemmer

- running, runs: **run**
- ran: **ran**. Stemming does not know irregular forms.
- studies, studying: **studi**. Not a real word, but the same for both.
- connection, connected: **connect**
- children: **children**
- university, universe: **univers**. Two different meanings now look the same.

### Lemmatising with a dictionary

running and ran become **run**, children becomes **child**, were becomes **be**, better becomes **good**, studies becomes **study**.

Lemmatising is more accurate but needs a dictionary and often the word's part of speech.

### n-grams

For "i do not like it":

- Bigrams: i do, **do not**, **not like**, like it
- Trigrams: i do not, do not like, not like it

"not like" as a bigram keeps the negation, which single words lose. 100 words have 100 single words, 99 bigrams and 98 trigrams.

### Byte pair encoding

A tiny corpus, each word with how often it appears: low 5 times, lower 2, newest 6, widest 3.

The first four merges, with their pair counts:

1. **e + s** into "es": 9 times, in newest and widest
2. **es + t** into "est": 9
3. **est + end mark** into "est" at the end of a word: 9
4. **l + o** into "lo": 7

After four merges, the words are: lo w end, lo w e r end, n e w est-end, w i d est-end. "est" at the end of a word is now one piece, which it will also be in a new word like "lowest".

## The code

```python
def words(text):
    return re.findall(r"[a-z0-9]+(?:'[a-z]+)?", text.lower())


def pair_counts(c):
    counts = {}
    for word, n in c.items():
        s = word.split()
        for a, b in zip(s, s[1:]):
            counts[(a, b)] = counts.get((a, b), 0) + n
    return counts


def merge(c, pair):
    out = {}
    for word, n in c.items():
        s = word.split()
        i, new = 0, []
        while i < len(s):
            if i < len(s) - 1 and (s[i], s[i + 1]) == pair:
                new.append(s[i] + s[i + 1])
                i += 2
            else:
                new.append(s[i])
                i += 1
        out[" ".join(new)] = n
    return out
```

The Porter stemmer comes from the package NLTK: `PorterStemmer().stem("running")`. scikit-learn's `CountVectorizer` has its own tokeniser and an English stop word list. Subword tokenisers come with each language model, for example in the package tokenizers.

## What the sighted picture shows

A sentence with lines drawn between its tokens, or coloured boxes around each token. For subword tokenisers, a long word shown as two or three differently coloured boxes.

## When it goes wrong

- **Removing words that matter.** "not" is on many stop word lists, but removing it flips the meaning for sentiment.
- **Over-stemming.** university and universe become one.
- **Language.** Rules for English break on other languages, especially those without spaces between words.
- **Mismatch.** Text at prediction time must be prepared exactly as it was in training.

## The most important line

```python
return re.findall(r"[a-z0-9]+(?:'[a-z]+)?", text.lower())
```

Every later step depends on how the text was cut.

## Mental model to keep

### As a picture

Preparing vegetables before cooking: washing off dirt (punctuation), throwing away the stalks nobody eats (stop words), and chopping everything into pieces of a useful size (tokens). Chop too finely and you lose the shape; too coarsely and it will not cook.

### As a rule, without a picture

Tokenise, lower-case, maybe drop stop words, stem or lemmatise, add n-grams if word order matters. BPE merges the most frequent neighbouring pieces, again and again.

## If you get confused, explore it by touch

Write a sentence on a strip of paper and cut it into words with scissors. Then cut one long word into two pieces that also appear in other words, such as "play" and "ing".

## Check yourself

1. What does the Porter stemmer make of "playing"?
2. What is the first bigram of "new york city"?
3. Why might "not" be kept, even though it is a common word?

### Answers

1. play.
2. new york.
3. It reverses meaning, which matters for sentiment and many other tasks.

## Try next

- [Bag of words and TF-IDF](02-bag-of-words-and-tf-idf.md)
