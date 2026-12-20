# Text summarisation

- **Category**: Text and topics
- **Graphs used**: a network of sentences, given as a list of similarities.
- **Prerequisites**: [Bag of words and TF-IDF](02-bag-of-words-and-tf-idf.md), [PageRank, clustering coefficient and communities](../10-recommendation-and-networks/05-pagerank-clustering-coefficient-and-communities.md)
- **Code file**: [05-text-summarisation.py](../code/11-text-and-topics/05-text-summarisation.py)

## The idea in plain words

A summary keeps the most important part of a text. There are two kinds:

- **Extractive:** choose the most important sentences and copy them.
- **Abstractive:** write new sentences, as a person would. This needs a language model.

This file covers two extractive methods:

- **Frequency-based:** words that appear often are important, so sentences full of them are important.
- **TextRank:** sentences that are similar to many other sentences are central. Build a network of sentences and rank them with PageRank.

## The example we will use

A short news item of five sentences:

1. The monsoon brought heavy rain to the city.
2. Heavy rain flooded many roads in the city.
3. Schools stayed closed because roads were flooded.
4. The cricket match was also cancelled.
5. Officials expect the rain to stop by Friday.

## The equation, piece by piece

### Frequency-based

```
weight of a word = its count / the largest count
score of a sentence = average weight of its words, stop words removed
```

### TextRank

```
similarity(a, b) = shared words / ( ln(words in a) + ln(words in b) )
```

Link every pair of sentences with that weight, then run PageRank with damping 0.85.

## The derivation

Why the logarithms in the similarity: a long sentence shares more words with others just by being long. Dividing by the logs of the lengths reduces that advantage without removing it entirely.

Why PageRank: a sentence is central if it is similar to other central sentences, the same idea as a page linked from important pages.

## Walkthrough with numbers

### Word counts

After removing stop words, the words seen more than once: city **2**, flooded **2**, heavy **2**, rain **3**, roads **2**. The largest count is 3, so rain has weight 1 and the others 0.667. Words seen once have 0.333.

### Frequency scores

Sentences 1 to 5: **0.6, 0.733, 0.467, 0.333 and 0.467**.

The two best, in the order of the text: **sentences 1 and 2**.

### TextRank

Sentences 1 and 2 share three words: city, heavy and rain. Their similarity is **0.932**. Sentences 2 and 3: **0.621**. Sentences 1 and 4 share nothing: **0**.

TextRank scores: **0.268, 0.397, 0.149, 0.036 and 0.149**.

Sentence 2 is the most central: it shares words with 1, 3 and 5. Sentence 4, about cricket, links to nothing and gets almost nothing.

The two best: again **sentences 1 and 2**.

The summary: "The monsoon brought heavy rain to the city. Heavy rain flooded many roads in the city."

## The code

```python
import math


def words(s):
    return [w for w in re.findall(r"[a-z]+", s.lower()) if w not in STOP]


def sim(a, b):
    wa, wb = set(words(a)), set(words(b))
    if len(wa) < 2 or len(wb) < 2:
        return 0.0
    return len(wa & wb) / (math.log(len(wa)) + math.log(len(wb)))
```

The scores use networkx's `pagerank`. Packages such as sumy offer TextRank and other extractive methods. Abstractive summaries use transformer models, see the transformers walkthroughs.

## What the sighted picture shows

Sentences drawn as dots in a network, with thicker lines between more similar sentences. The central sentences sit in the middle with many thick lines; a sentence like the cricket one sits alone at the edge.

## When it goes wrong

- **Repetition.** Two very similar sentences both score high, and the summary says the same thing twice. Methods like maximal marginal relevance skip sentences too close to ones already chosen.
- **Important but unique sentences.** "The cricket match was cancelled" might matter, but shares no words.
- **Pronouns.** A copied sentence starting with "It" or "They" may lose its meaning without the sentence before.
- **Long documents.** The similarity table grows with the square of the number of sentences.

## The most important line

```python
return len(wa & wb) / (math.log(len(wa)) + math.log(len(wb)))
```

Sentences that share words vote for each other.

## Mental model to keep

### As a picture

A room of people each holding one sentence. They walk around and shake hands with everyone who shares words with them. The people with the most firm handshakes, especially from other popular people, are invited to give the summary.

### As a rule, without a picture

Frequency: average word weight per sentence. TextRank: sentence similarity network, PageRank, top sentences in their original order.

## If you get confused, explore it by touch

Write each sentence on a card. Tie a string between two cards for every word they share. Lift the cards: the ones with the most strings are the centre of the text.

## Check yourself

1. A sentence has two words with weights 1 and 0.5. What is its frequency score?
2. Why are summary sentences put back in their original order?
3. Why does sentence 4 get almost no TextRank score?

### Answers

1. 0.75.
2. So the summary reads in the same order as the story.
3. It shares no words with the other sentences, so only the random jump reaches it.

## Try next

- [Latent semantic analysis](06-latent-semantic-analysis.md)
