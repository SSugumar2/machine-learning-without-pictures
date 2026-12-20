# Topic modelling with LDA

- **Category**: Text and topics
- **Graphs used**: none.
- **Prerequisites**: [Bag of words and TF-IDF](02-bag-of-words-and-tf-idf.md), [Probability distributions](../00-foundations/17-probability-distributions.md)
- **Code file**: [07-topic-modelling-with-lda.py](../code/11-text-and-topics/07-topic-modelling-with-lda.py)

## The idea in plain words

**Latent Dirichlet allocation**, LDA, finds **topics** in a collection of documents. A topic is a list of words with chances, such as "ball, goal, team, match". Each document is a **mixture** of topics: 80 percent sport, 20 percent weather.

LDA imagines that documents were written this way:

1. For the document, choose a mix of topics.
2. For each word: choose a topic from that mix, then choose a word from that topic.

Given only the words, LDA works backwards to find the topics and each document's mix. A common method is **Gibbs sampling**: give every word a topic at random, then repeatedly re-choose each word's topic given all the others.

## The example we will use

Six tiny documents:

1. ball goal team ball goal
2. team match goal ball team
3. rain cloud wind rain
4. cloud rain storm wind cloud
5. goal team rain match
6. wind storm cloud ball

Two topics. The settings alpha and beta are both 0.1.

## The equation, piece by piece

For one word w in document d, with its own current topic removed from the counts:

```
chance of topic k is proportional to (n_dk + alpha) * (n_kw + beta) / (n_k + V * beta)
```

- **n_dk:** words in document d with topic k. Topics already common in this document are preferred.
- **n_kw:** times word w has topic k anywhere. Topics that already use this word are preferred.
- **n_k:** all words with topic k. **V:** the vocabulary size, 8 here.
- **alpha** and **beta** are small additions so no chance is ever 0. Small alpha means documents prefer few topics.

### Coherence

The UMass coherence of two top words a and b of a topic:

```
ln( (documents with both a and b + 1) / documents with b )
```

Higher means the topic's words really do appear together.

## The derivation

Why the formula is a product of two parts:

1. The topic of one word affects two things: the topic mix of its document, and the word list of the topic.
2. With Dirichlet priors, the chance of a topic in a document, given the other words, is (n_dk + alpha) over a total that is the same for every k.
3. The chance of the word given the topic is (n_kw + beta) / (n_k + V beta).
4. The topic choice needs both, so they multiply.

Repeating this over all words, many times, the topic labels settle into a pattern where documents use few topics and topics use few words.

## Walkthrough with numbers

### One chance by hand

At the random start, take the first word of document 1, "ball". With it removed from the counts:

- Document 1's words: **2** in each topic.
- "ball" elsewhere: **2** times in topic 1, **1** time in topic 2.
- Topic sizes: **13** and **13**.

The chances: topic 1 **0.656**, topic 2 **0.344**. Topic 1 is preferred, because "ball" is already more common there.

### After 300 sweeps

Top four words of each topic:

- **Sport:** ball, goal, team, match
- **Weather:** cloud, rain, wind, storm

Nobody named the topics; the names are ours, from reading the top words.

Each document's share of the sport topic:

1. **0.98**
2. **0.98**
3. **0.02**
4. **0.02**
5. **0.98**
6. **0.26**

Document 5, "goal team rain match", is mostly sport, with one weather word. Document 6, "wind storm cloud ball", is mostly weather, with one sport word.

### Coherence

- goal with team: **0.288**. They appear together often.
- rain with goal: **-0.405**. They rarely do.

## The code

```python
import math


def weights(di, w):
    return [(ndk[di][k] + ALPHA) * (nkw[k][w] + BETA) / (nk[k] + V * BETA) for k in range(K)]


def umass(a, b):
    both = sum(a in d and b in d for d in D)
    only_b = sum(b in d for d in D)
    return math.log((both + 1) / only_b)
```

With scikit-learn: `LatentDirichletAllocation(n_components=2)`, which uses a different fitting method, variational inference, and so gives slightly different numbers. The package gensim also has `LdaModel` and coherence measures.

## What the sighted picture shows

A bar chart for each topic, with its top words as bars of different lengths. For each document, a single bar split into coloured parts showing its topic mix.

## When it goes wrong

- **Choosing the number of topics.** Try several and compare coherence, and read the top words.
- **Short texts.** A tweet has too few words to show a mix.
- **Stop words.** Without removing them, every topic is "the, and, of".
- **Different runs give different topics.** Fix the seed and check stability.

## The most important line

```python
return [(ndk[di][k] + ALPHA) * (nkw[k][w] + BETA) / (nk[k] + V * BETA) for k in range(K)]
```

A word's topic follows both its document and its own habits.

## Mental model to keep

### As a picture

A party where guests sit at tables, and each table has a theme. A new guest prefers tables where their friends from the same group already sit, and tables whose theme they like. After many reshuffles, sports fans and weather watchers end up at their own tables.

### As a rule, without a picture

Document = mix of topics. Topic = mix of words. Gibbs: re-choose each word's topic in proportion to (doc's use of the topic + alpha) times (topic's use of the word + beta) / (topic size + V beta). Name topics by their top words. Check coherence.

## If you get confused, explore it by touch

Put the words of all six documents on tokens in two colours at random. One at a time, recolour a token to match the colour that its document and its word mostly use. After a few rounds, feel that sport words and weather words have each taken one colour.

## Check yourself

1. n_dk = 2, n_kw = 3, n_k = 10, V = 10, alpha = beta = 0.1. What is the unnormalised weight?
2. And with n_dk = 0, n_kw = 1, n_k = 8?
3. Why must we name the topics ourselves?

### Answers

1. 2.1 times 3.1 / 11 = 0.592.
2. 0.1 times 1.1 / 9 = 0.012.
3. LDA only finds word lists; a person decides what the list is about.

## Try next

- [Word embeddings](08-word-embeddings.md)
