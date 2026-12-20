# Content-based recommendation

- **Category**: Recommendation and networks
- **Graphs used**: none. Items are described as lists of words.
- **Prerequisites**: [Distance measures](../07-neighbours-probability-and-margins/01-distance-measures.md), [Information](../00-foundations/19-information.md)
- **Code file**: [01-content-based-recommendation.py](../code/10-recommendation-and-networks/01-content-based-recommendation.py)

## The idea in plain words

A content-based recommender suggests items that are **like the items you already liked**, judged by what the items contain: the words of a film's description, the ingredients of a recipe, the topics of an article.

It needs no other users. Two steps:

1. Turn each item into a list of numbers. For text, the usual choice is **TF-IDF**: words that are frequent in this item but rare across all items get high numbers.
2. Compare items with **cosine similarity**, and recommend the most similar ones that the person has not seen.

## The example we will use

Four films, each with a short list of words:

- **Monsoon Chase:** car, chase, rain, city
- **Desert Race:** car, race, desert
- **Rain Song:** rain, song, love, city
- **Love in Spring:** love, song, spring

The nine different words, in order: car, chase, city, desert, love, race, rain, song, spring.

Neha liked Monsoon Chase and Desert Race.

## The equation, piece by piece

```
tf(word, item) = how many times the word appears in the item
idf(word)      = ln( (1 + number of items) / (1 + items containing the word) ) + 1
tf-idf         = tf * idf, then the whole list is divided by its length
cosine(a, b)   = (a . b) / (length of a * length of b)
```

- This idf is scikit-learn's default form. The 1s keep it from dividing by zero and from reaching zero.
- Dividing by the length makes long descriptions no stronger than short ones.

## The derivation

Why idf uses a logarithm of a ratio:

1. A word in every item, such as "the", tells nothing about which item it is.
2. A word in one item out of a thousand is a strong clue.
3. Information, as in [Information](../00-foundations/19-information.md), is the log of 1 over the chance. The chance that an item contains the word is about (items with the word) / (all items).
4. So the information is about log(all items / items with the word): the idf.

## Walkthrough with numbers

### idf

- car, city, love, rain, song: each in 2 of 4 films: ln(5 / 3) + 1 = **1.511**
- chase, desert, race, spring: each in 1 film: ln(5 / 2) + 1 = **1.916**

### One film as numbers

Desert Race has car, desert and race once each. Their tf-idf values are 1.511, 1.916 and 1.916. Divided by the length of the list: **car 0.487, desert 0.618, race 0.618**, and 0 for every other word.

The rare words, desert and race, count more than car.

### Similarities

Monsoon Chase compared with:

- Desert Race: **0.227**. They share "car".
- Rain Song: **0.466**. They share "rain" and "city".
- Love in Spring: **0**. No shared words.

Rain Song and Love in Spring: **0.526**.

### Recommending for Neha

Her profile is the average of the two films she liked. Its similarity with the films she has not seen:

- Rain Song: **0.297**
- Love in Spring: **0**

Recommend **Rain Song**.

### A brand new film

A new film, "rain love song", has no ratings yet, but can still be compared: with Monsoon Chase **0.269**, Desert Race **0**, Rain Song **0.866**, Love in Spring **0.608**. This is the main strength of content-based methods: new items can be recommended at once.

## The code

```python
import math


def idf(word):
    df = sum(word in d.split() for d in FILMS.values())
    return math.log((1 + N) / (1 + df)) + 1


def vector(text):
    counts = [text.split().count(w) for w in WORDS]
    v = [c * idf(w) for c, w in zip(counts, WORDS)]
    length = math.sqrt(sum(x * x for x in v))
    return [x / length for x in v]


def cosine(a, b):
    return sum(x * y for x, y in zip(a, b)) / (math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b)))
```

With scikit-learn: `TfidfVectorizer()` and `cosine_similarity`. They give the same similarities.

## What the sighted picture shows

A square table of similarities, a heat map, with films as rows and columns, darker where they are more alike. The diagonal is darkest: every film is fully like itself.

## When it goes wrong

- **Always more of the same.** Someone who watched two car films is shown only car films. Nothing surprising, nothing new.
- **Poor descriptions.** The method only knows what the words say.
- **Synonyms.** "Car" and "automobile" count as different words. Word embeddings help, see the text walkthroughs.
- **New users.** A person who has liked nothing has no profile.

## The most important line

```python
return math.log((1 + N) / (1 + df)) + 1
```

Rare words are the strongest clues.

## Mental model to keep

### As a picture

A librarian who has read the back cover of every book. You tell her the two books you enjoyed. She looks for other books whose back covers use the same unusual words, and ignores the words every cover uses.

### As a rule, without a picture

Describe items with TF-IDF. Average the items a person liked into a profile. Recommend the unseen items with the highest cosine similarity to the profile.

## If you get confused, explore it by touch

Write each film's words on separate cards, one card per word, and put each film's cards in its own envelope. For two envelopes, count the cards that appear in both. Rare words, which appear on few cards overall, count for more.

## Check yourself

1. With 4 items, what is the idf of a word in all 4?
2. And of a word in only 1?
3. Why are new items easy for content-based methods?

### Answers

1. ln(5 / 5) + 1 = 1.
2. ln(5 / 2) + 1 = 1.916.
3. They are compared by their content, which they have from the start.

## Try next

- [Collaborative filtering](02-collaborative-filtering.md)
